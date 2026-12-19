"""Shared BO utilities with REFORGE Llama relative defaults."""

from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any


PEER_PATTERNS_REFORGE_FREE = ["main_reforge_free", "reforge_free"]
PEER_PATTERNS_REFORGE_ASSISTED = ["main_reforge_assisted", "reforge_assisted"]


def append_jsonl_locked(path: Path, row: dict[str, Any]) -> None:
    """Append one JSON object per line under an advisory file lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


@contextmanager
def file_lock(lock_path: Path | None):
    """Serialize expensive startup cache construction across workers."""
    if lock_path is None:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as f:
        print(f"[bo] waiting for startup lock: {lock_path}", flush=True)
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        print(f"[bo] acquired startup lock: {lock_path}", flush=True)
        try:
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            print(f"[bo] released startup lock: {lock_path}", flush=True)


def get_host_mem_available_gb() -> float:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return 0.0
    content = meminfo.read_text(encoding="utf-8", errors="ignore")
    match = re.search(r"^MemAvailable:\s+(\d+)\s+kB$", content, flags=re.MULTILINE)
    if match is None:
        return 0.0
    return float(match.group(1)) / (1024.0 * 1024.0)


def wait_for_host_mem(min_gb: float, check_interval_sec: float = 30.0) -> None:
    while True:
        avail = get_host_mem_available_gb()
        if avail >= min_gb:
            print(f"[bo][mem] admission passed: available={avail:.1f}GB >= required={min_gb:.1f}GB", flush=True)
            return
        print(
            f"[bo][mem] waiting: available={avail:.1f}GB < required={min_gb:.1f}GB | "
            f"sleep {check_interval_sec:.1f}s",
            flush=True,
        )
        time.sleep(check_interval_sec)


def count_completed_trials(study: Any) -> int:
    import optuna

    return len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,), deepcopy=False))


def run_cmd(
    cmd: list[str],
    env: dict[str, str],
    cwd: Path,
    *,
    stream_output: bool = False,
    stream_prefix: str = "",
) -> tuple[int, str, str]:
    if not stream_output:
        proc = subprocess.run(cmd, cwd=str(cwd), env=env, text=True, capture_output=True)
        return proc.returncode, proc.stdout or "", proc.stderr or ""

    out_lines: list[str] = []
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        out_lines.append(line)
        print(f"{stream_prefix}{line.rstrip()}", flush=True)
    rc = proc.wait()
    return rc, "".join(out_lines), ""


def safe_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._\-]", "_", str(value))


def create_bo_sampler(optuna_module: Any, *, seed: int, n_startup_trials: int = 10) -> Any:
    """Keep GP proposals; use seeded exploration when GP repeats an existing point."""
    base = getattr(optuna_module.samplers, "GPSampler", None)
    if base is None:
        base = optuna_module.samplers.TPESampler

    class NonRepeatingSampler(base):
        def __init__(self):
            super().__init__(seed=seed, n_startup_trials=n_startup_trials)
            self.exploration = optuna_module.samplers.RandomSampler(seed=seed + 104729)

        def sample_relative(self, study, trial, search_space):
            candidate = super().sample_relative(study, trial, search_space)
            if not candidate:
                return candidate
            states = (optuna_module.trial.TrialState.COMPLETE, optuna_module.trial.TrialState.RUNNING)
            previous = study.get_trials(deepcopy=False, states=states)

            def duplicate(params):
                for old in previous:
                    if old.number == trial.number or not all(k in old.params for k in params):
                        continue
                    if all(abs(float(old.params[k])-float(v)) <= max(1e-14, 1e-12*max(abs(float(old.params[k])),abs(float(v)),1.0)) for k,v in params.items()):
                        return True
                return False

            if not duplicate(candidate):
                return candidate
            for attempt in range(64):
                alternative = {k:self.exploration.sample_independent(study, trial, k, search_space[k]) for k in candidate}
                if not duplicate(alternative):
                    study._storage.set_trial_user_attr(trial._trial_id, "sampler_duplicate_fallback", {"policy":"seeded_random_same_bounds_v1", "gp_candidate":candidate, "attempt":attempt+1})
                    return alternative
            raise RuntimeError("Unable to sample a new point after 64 attempts; refusing infinite duplicate loop")

    return NonRepeatingSampler()


def apply_gp_acquisition_trace_patch(optuna_module: Any) -> None:
    """Best-effort GPSampler patch to store acquisition traces on Optuna trials."""
    gp_sampler_cls = getattr(optuna_module.samplers, "GPSampler", None)
    if gp_sampler_cls is None or getattr(gp_sampler_cls, "_reforge_gp_acq_trace_applied", False):
        return
    original_sample_relative = gp_sampler_cls.sample_relative
    original_optimize_acqf = getattr(gp_sampler_cls, "_optimize_acqf", None)

    if callable(original_optimize_acqf):

        def _optimize_acqf_with_trace(self, acqf, best_params):
            normalized_param = original_optimize_acqf(self, acqf, best_params)
            try:
                acq_vals = acqf.eval_acqf_no_grad(normalized_param[None, :])
                self._reforge_last_acq_value = float(acq_vals[0])
                self._reforge_last_acq_name = acqf.__class__.__name__
            except Exception:
                self._reforge_last_acq_value = None
                self._reforge_last_acq_name = None
            return normalized_param

        gp_sampler_cls._optimize_acqf = _optimize_acqf_with_trace

    def _sample_relative_with_trace(self, study, trial, search_space):
        params = original_sample_relative(self, study, trial, search_space)
        try:
            trial_id = getattr(trial, "_trial_id", None)
            acq_value = getattr(self, "_reforge_last_acq_value", None)
            acq_name = getattr(self, "_reforge_last_acq_name", None)
            if trial_id is not None and acq_value is not None:
                study._storage.set_trial_system_attr(trial_id, "bo_acq_value", acq_value)
                if acq_name is not None:
                    study._storage.set_trial_system_attr(trial_id, "bo_acq_name", acq_name)
        except Exception:
            pass
        return params

    gp_sampler_cls.sample_relative = _sample_relative_with_trace
    gp_sampler_cls._reforge_gp_acq_trace_applied = True
    print("[bo] GPSampler acquisition trace patch applied", flush=True)


def _sqlite_db_path_from_url(storage_url: str) -> Path | None:
    prefix = "sqlite:///"
    if not storage_url.startswith(prefix):
        return None
    raw = storage_url[len(prefix) :]
    return Path(raw) if raw else None


def _has_live_study_peer(study_name: str, peer_patterns: list[str]) -> bool:
    me = os.getpid()
    proc_root = Path("/proc")
    for p in proc_root.iterdir():
        if not p.name.isdigit():
            continue
        pid = int(p.name)
        if pid == me:
            continue
        try:
            cmdline = (p / "cmdline").read_bytes().decode("utf-8", errors="ignore")
        except Exception:
            continue
        if cmdline and study_name in cmdline and any(pat in cmdline for pat in peer_patterns):
            return True
    return False


def _cleanup_sqlite_study_files(storage_url: str, study_name: str, peer_patterns: list[str]) -> None:
    db_path = _sqlite_db_path_from_url(storage_url)
    if db_path is None:
        return
    if _has_live_study_peer(study_name, peer_patterns):
        print(f"[bo] reset skipped: found live peer process for study={study_name!r}", flush=True)
        return
    for target in (db_path, Path(str(db_path) + "-wal"), Path(str(db_path) + "-shm"), Path(str(db_path) + "-journal")):
        try:
            if target.exists():
                target.unlink()
                print(f"[bo] removed sqlite artifact: {target}", flush=True)
        except Exception as exc:
            print(f"[bo] warning: failed removing {target}: {exc}", flush=True)


def _build_optuna_storage(optuna_module: Any, storage_url: str) -> Any:
    if storage_url.startswith("sqlite"):
        return optuna_module.storages.RDBStorage(
            url=storage_url,
            engine_kwargs={"connect_args": {"timeout": 120}},
        )
    return storage_url


def _is_retryable_sqlite_lock_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "database is locked" in msg or ("sqlite" in msg and "locked" in msg)


def create_optuna_study(
    *,
    study_name: str,
    sampler: Any,
    storage_url: str = "",
    load_if_exists: bool = False,
    reset_study_if_exists: bool = True,
    peer_patterns: list[str] | None = None,
) -> Any:
    import optuna

    if storage_url and reset_study_if_exists and peer_patterns:
        _cleanup_sqlite_study_files(storage_url, study_name, peer_patterns)

    if not storage_url:
        return optuna.create_study(direction="maximize", sampler=sampler, study_name=study_name)

    storage = _build_optuna_storage(optuna, storage_url)
    max_attempts = int(os.environ.get("REFORGE_BO_STUDY_CREATE_MAX_RETRIES", "12"))
    retry_sleep_sec = float(os.environ.get("REFORGE_BO_STUDY_CREATE_RETRY_SLEEP_SEC", "5"))
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            study = optuna.create_study(
                direction="maximize",
                sampler=sampler,
                study_name=study_name,
                storage=storage,
                load_if_exists=load_if_exists,
            )
            print(
                f"[bo] connected study={study_name!r} storage={storage_url!r} "
                f"(load_if_exists={load_if_exists})",
                flush=True,
            )
            return study
        except Exception as exc:
            last_exc = exc
            if not _is_retryable_sqlite_lock_error(exc) or attempt == max_attempts:
                raise
            sleep_s = min(retry_sleep_sec * attempt, 30.0)
            print(
                f"[bo] study connect retry {attempt}/{max_attempts} after sqlite lock: {exc} | "
                f"sleep={sleep_s:.1f}s",
                flush=True,
            )
            time.sleep(sleep_s)
    assert last_exc is not None
    raise last_exc
