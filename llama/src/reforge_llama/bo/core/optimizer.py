"""Optuna wiring, cache bootstrap, and result persistence for REFORGE Llama BO."""

from __future__ import annotations

import fcntl
import gc
import json
import os
import pickle
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from reforge_llama.bo import paths
from reforge_llama.bo.common import (
    PEER_PATTERNS_REFORGE_ASSISTED,
    PEER_PATTERNS_REFORGE_FREE,
    append_jsonl_locked,
    apply_gp_acquisition_trace_patch,
    count_completed_trials,
    create_bo_sampler,
    create_optuna_study,
    file_lock,
    get_host_mem_available_gb,
    safe_name,
    wait_for_host_mem,
)
from reforge_llama.bo.core.worker import MergeDeps
from reforge_llama.bo.eval.shell_runner import EvalShellRunner
from reforge_llama.bo.utils.state_dict import (
    cast_state_dict_dtype,
    concat_qkv_in_merge_module,
    get_module_group,
)


SETTING_FREE = "reforge_free"
SETTING_ASSISTED = "reforge_assisted"
SETTINGS = {SETTING_FREE, SETTING_ASSISTED}


def _setting_prefix(setting: str) -> str:
    return f"[bo][setting={setting}]"


def _setting_print(setting: str, msg: str) -> None:
    print(f"{_setting_prefix(setting)} {msg}", flush=True)


@dataclass
class BaseREFORGEConfig:
    setting: str
    model_key: str = ""
    suite: str = "5tasks"
    gpu_id: str = "0"
    cuda_init_retries: int = 3
    cuda_init_retry_sleep: float = 5.0
    n_trials: int = 20
    max_global_trials: int = 0
    seed: int = 42
    study_name: str = ""
    storage_url: str = ""
    load_if_exists: bool = False
    reset_study_if_exists: bool = True
    stream_valid_output: bool = False
    base_model: str = "meta-llama/Llama-3.2-3B"
    task_names: str = "coding-safety-multilingual"
    anchor_model_path: str = ""
    cache_dtype: str = "fp32"
    cache_disk_path: Path | None = None
    startup_min_host_mem_gb: float = 200.0
    startup_mem_check_interval_sec: float = 30.0
    startup_lock_file: Path | None = None
    disable_startup_lock: bool = False
    coarse_scaling_min: float = 0.8
    coarse_scaling_max: float = 1.5
    coarse_lamda_attn_in_min: float = 1e-5
    coarse_lamda_attn_in_max: float = 10.0
    coarse_lamda_attn_out_min: float = 1e-5
    coarse_lamda_attn_out_max: float = 10.0
    coarse_lamda_mlp_fc_min: float = 1e-5
    coarse_lamda_mlp_fc_max: float = 10.0
    coarse_lamda_mlp_proj_min: float = 1e-5
    coarse_lamda_mlp_proj_max: float = 10.0
    coarse_scaling_mid_min: float | None = None
    coarse_scaling_mid_max: float | None = None
    coarse_lamda_attn_in_mid_min: float | None = None
    coarse_lamda_attn_in_mid_max: float | None = None
    coarse_lamda_attn_out_mid_min: float | None = None
    coarse_lamda_attn_out_mid_max: float | None = None
    coarse_lamda_mlp_fc_mid_min: float | None = None
    coarse_lamda_mlp_fc_mid_max: float | None = None
    coarse_lamda_mlp_proj_mid_min: float | None = None
    coarse_lamda_mlp_proj_mid_max: float | None = None
    coarse_scaling_back_min: float | None = None
    coarse_scaling_back_max: float | None = None
    coarse_lamda_attn_in_back_min: float | None = None
    coarse_lamda_attn_in_back_max: float | None = None
    coarse_lamda_attn_out_back_min: float | None = None
    coarse_lamda_attn_out_back_max: float | None = None
    coarse_lamda_mlp_fc_back_min: float | None = None
    coarse_lamda_mlp_fc_back_max: float | None = None
    coarse_lamda_mlp_proj_back_min: float | None = None
    coarse_lamda_mlp_proj_back_max: float | None = None
    lambda_structure: str = "layerwise"
    split_layer_index: int | None = None
    split_layer_index_mid: int | None = None
    enable_soft_penalty: bool = False
    penalty_mmlu_floor: float = 0.460
    penalty_code_floor: float = 0.450
    penalty_weight: float = 1.0
    trial_save_path: Path | None = None
    final_save_path: Path | None = None
    keep_all_trial_models: bool = False
    output_json: Path | None = None
    trials_log_jsonl: Path | None = None
    trial_metrics_jsonl: Path | None = None
    run_test_after_complete: bool = False
    final_test_output_json: Path | None = None
    final_test_metrics_jsonl: Path | None = None
    verbose_every_n_keys: int = 20
    optuna_n_jobs: int = 1
    allow_unsafe_parallel_optuna: bool = False
    final_test_gpu_list: str = ""
    final_test_wait_running_poll_sec: float = 15.0
    final_test_wait_running_timeout_sec: float = 86400.0
    final_test_post_quiet_sleep_sec: float = 30.0
    final_test_skip_wait_for_running: bool = False

    def __post_init__(self) -> None:
        if self.setting not in SETTINGS:
            raise ValueError(f"setting must be one of {sorted(SETTINGS)}, got {self.setting!r}")
        if not (self.anchor_model_path or "").strip():
            raise ValueError("anchor_model_path is required")
        if not self.study_name:
            self.study_name = f"bo_{self.setting}_shared"
        out_root = paths.output_root(self.setting)
        cache_root = paths.cache_root(self.setting)
        safe_study = safe_name(self.study_name)
        if self.startup_lock_file is None:
            self.startup_lock_file = cache_root / f"{self.setting}_startup.lock"
        else:
            self.startup_lock_file = paths.resolve_under_root(
                self.startup_lock_file,
                cache_root / f"{self.setting}_startup.lock",
            )
        if self.output_json is None:
            self.output_json = out_root / "result.json"
        if self.trials_log_jsonl is None:
            self.trials_log_jsonl = out_root / "trials.jsonl"
        if self.trial_metrics_jsonl is None:
            self.trial_metrics_jsonl = out_root / "trial_metrics.jsonl"
        if self.final_test_output_json is None:
            self.final_test_output_json = out_root / "best_test_summary.json"
        if self.final_test_metrics_jsonl is None:
            self.final_test_metrics_jsonl = out_root / "best_test_metrics.jsonl"
        if self.trial_save_path is None:
            self.trial_save_path = out_root / "trial_models"
        else:
            self.trial_save_path = paths.resolve_under_root(self.trial_save_path, out_root / "trial_models")
        if self.final_save_path is None:
            self.final_save_path = out_root / "best_models"
        else:
            self.final_save_path = paths.resolve_under_root(self.final_save_path, out_root / "best_models")
        if self.cache_disk_path is None:
            self.cache_disk_path = cache_root / f"tensor_cache_{safe_study}.pt"
        else:
            self.cache_disk_path = paths.resolve_under_root(self.cache_disk_path, cache_root / f"tensor_cache_{safe_study}.pt")
        self.output_json = paths.resolve_under_root(self.output_json, out_root / "result.json")
        self.trials_log_jsonl = paths.resolve_under_root(self.trials_log_jsonl, out_root / "trials.jsonl")
        self.trial_metrics_jsonl = paths.resolve_under_root(self.trial_metrics_jsonl, out_root / "trial_metrics.jsonl")
        self.final_test_output_json = paths.resolve_under_root(
            self.final_test_output_json,
            out_root / "best_test_summary.json",
        )
        self.final_test_metrics_jsonl = paths.resolve_under_root(
            self.final_test_metrics_jsonl,
            out_root / "best_test_metrics.jsonl",
        )
        self._fill_split_defaults()

    def _fill_split_defaults(self) -> None:
        if self.coarse_scaling_mid_min is None:
            self.coarse_scaling_mid_min = self.coarse_scaling_min
        if self.coarse_scaling_mid_max is None:
            self.coarse_scaling_mid_max = self.coarse_scaling_max
        if self.coarse_lamda_attn_in_mid_min is None:
            self.coarse_lamda_attn_in_mid_min = self.coarse_lamda_attn_in_min
        if self.coarse_lamda_attn_in_mid_max is None:
            self.coarse_lamda_attn_in_mid_max = self.coarse_lamda_attn_in_max
        if self.coarse_lamda_attn_out_mid_min is None:
            self.coarse_lamda_attn_out_mid_min = self.coarse_lamda_attn_out_min
        if self.coarse_lamda_attn_out_mid_max is None:
            self.coarse_lamda_attn_out_mid_max = self.coarse_lamda_attn_out_max
        if self.coarse_lamda_mlp_fc_mid_min is None:
            self.coarse_lamda_mlp_fc_mid_min = self.coarse_lamda_mlp_fc_min
        if self.coarse_lamda_mlp_fc_mid_max is None:
            self.coarse_lamda_mlp_fc_mid_max = self.coarse_lamda_mlp_fc_max
        if self.coarse_lamda_mlp_proj_mid_min is None:
            self.coarse_lamda_mlp_proj_mid_min = self.coarse_lamda_mlp_proj_min
        if self.coarse_lamda_mlp_proj_mid_max is None:
            self.coarse_lamda_mlp_proj_mid_max = self.coarse_lamda_mlp_proj_max
        if self.coarse_scaling_back_min is None:
            self.coarse_scaling_back_min = self.coarse_scaling_min
        if self.coarse_scaling_back_max is None:
            self.coarse_scaling_back_max = self.coarse_scaling_max
        if self.coarse_lamda_attn_in_back_min is None:
            self.coarse_lamda_attn_in_back_min = self.coarse_lamda_attn_in_min
        if self.coarse_lamda_attn_in_back_max is None:
            self.coarse_lamda_attn_in_back_max = self.coarse_lamda_attn_in_max
        if self.coarse_lamda_attn_out_back_min is None:
            self.coarse_lamda_attn_out_back_min = self.coarse_lamda_attn_out_min
        if self.coarse_lamda_attn_out_back_max is None:
            self.coarse_lamda_attn_out_back_max = self.coarse_lamda_attn_out_max
        if self.coarse_lamda_mlp_fc_back_min is None:
            self.coarse_lamda_mlp_fc_back_min = self.coarse_lamda_mlp_fc_min
        if self.coarse_lamda_mlp_fc_back_max is None:
            self.coarse_lamda_mlp_fc_back_max = self.coarse_lamda_mlp_fc_max
        if self.coarse_lamda_mlp_proj_back_min is None:
            self.coarse_lamda_mlp_proj_back_min = self.coarse_lamda_mlp_proj_min
        if self.coarse_lamda_mlp_proj_back_max is None:
            self.coarse_lamda_mlp_proj_back_max = self.coarse_lamda_mlp_proj_max


@dataclass
class REFORGEFreeConfig(BaseREFORGEConfig):
    setting: str = SETTING_FREE


@dataclass
class REFORGEAssistedConfig(BaseREFORGEConfig):
    setting: str = SETTING_ASSISTED
    gram_dir: Path | None = None
    gram_shot: int = 128
    auto_prepare_grams: bool = True
    force_prepare_grams: bool = False
    gram_prepare_device: str = "auto"
    gram_prepare_num_threads: int = 0
    gram_prepare_max_seq_length: int = 0
    gram_prepare_dataset_num_proc: int = 0
    gram_prepare_batch_size: int = 0
    gamma: float = 0.0
    optimize_gamma: bool = False
    gamma_min: float = 0.0
    gamma_max: float = 1.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.gram_dir is None:
            if self.model_key and self.suite:
                self.gram_dir = paths.default_gram_dir() / self.model_key / self.suite / f"seed{self.seed}"
            else:
                self.gram_dir = paths.default_gram_dir()
        else:
            self.gram_dir = paths.resolve_under_root(self.gram_dir, paths.default_gram_dir())
        safe_study = safe_name(self.study_name)
        if self.cache_disk_path is not None and self.cache_disk_path.name == f"tensor_cache_{safe_study}.pt":
            self.cache_disk_path = self.cache_disk_path.with_name(
                f"tensor_cache_{safe_study}_shot{self.gram_shot}.pt"
            )


@dataclass
class REFORGERuntime:
    repo_root: Path
    device: str
    cache: "DiskTensorCacheHandle"
    shell: EvalShellRunner
    merge_deps: MergeDeps
    env_base: dict[str, str]
    trial_save_root: Path
    cfg: BaseREFORGEConfig
    split_layer_index: int | None = None
    split_layer_index_mid: int | None = None


class DiskTensorCacheHandle:
    def __init__(
        self,
        cache: dict[str, Any],
        disk_path: Path,
        *,
        mode_label: str,
        tensor_keys: tuple[str, ...],
        meta_keys: tuple[str, ...] = ("merge_keys",),
    ) -> None:
        self.cache = cache
        self.disk_path = disk_path
        self.mode_label = mode_label
        self.tensor_keys = tensor_keys
        self.meta_keys = meta_keys
        self._in_ram = False

    @property
    def in_ram(self) -> bool:
        return self._in_ram

    @property
    def disk_mode(self) -> bool:
        return True

    def ensure_ram(self) -> None:
        if self._in_ram:
            return
        import torch

        try:
            payload = torch.load(str(self.disk_path), map_location="cpu", mmap=True)
        except TypeError:
            payload = torch.load(str(self.disk_path), map_location="cpu")
        for key in self.tensor_keys:
            self.cache[key] = payload[key]
        for key in self.meta_keys:
            if key in payload:
                self.cache[key] = payload[key]
        self._in_ram = True
        _setting_print(self.mode_label, f"[cache] tensor cache loaded from disk: {self.disk_path}")

    def drop_ram(self) -> None:
        import torch

        for key in self.tensor_keys:
            self.cache[key] = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._in_ram = False
        _setting_print(self.mode_label, "[cache] tensor cache dropped from RAM")

    def save_to_disk_atomic(self) -> None:
        import torch

        payload = {key: self.cache[key] for key in (self.tensor_keys + self.meta_keys)}
        tmp = self.disk_path.with_suffix(self.disk_path.suffix + ".tmp")
        try:
            torch.save(payload, tmp)
            os.replace(tmp, self.disk_path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        _setting_print(self.mode_label, f"[cache] tensor cache saved to disk: {self.disk_path}")


def validate_common_config(cfg: BaseREFORGEConfig) -> None:
    try:
        import optuna  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("optuna is required for BO.") from exc
    if cfg.cache_dtype not in {"fp32", "bf16"}:
        raise ValueError("cache_dtype must be fp32 or bf16")
    if cfg.startup_min_host_mem_gb <= 0:
        raise ValueError("startup_min_host_mem_gb must be > 0")
    if cfg.startup_mem_check_interval_sec <= 0:
        raise ValueError("startup_mem_check_interval_sec must be > 0")
    if cfg.optuna_n_jobs < 1:
        raise ValueError("optuna_n_jobs must be >= 1")
    if cfg.optuna_n_jobs > 1:
        if cfg.max_global_trials > 0 and (cfg.storage_url or "").strip():
            raise ValueError("optuna_n_jobs > 1 is incompatible with shared sqlite stop mode.")
        if not cfg.allow_unsafe_parallel_optuna:
            raise ValueError("optuna_n_jobs > 1 shares one tensor cache; pass --allow-unsafe-parallel-optuna to override.")
    if cfg.lambda_structure not in {"layerwise", "shared", "split10", "split15"}:
        raise ValueError("lambda_structure must be one of: layerwise, shared, split10, split15")
    if cfg.penalty_weight < 0:
        raise ValueError("penalty_weight must be >= 0")
    if cfg.split_layer_index is not None and cfg.split_layer_index < 0:
        raise ValueError("split_layer_index must be >= 0")
    if cfg.split_layer_index_mid is not None and cfg.split_layer_index_mid < 0:
        raise ValueError("split_layer_index_mid must be >= 0")
    if cfg.split_layer_index is not None and cfg.split_layer_index_mid is not None:
        if cfg.split_layer_index >= cfg.split_layer_index_mid:
            raise ValueError("split_layer_index must be < split_layer_index_mid for split15")

    def _rng(name: str, lo: float, hi: float, *, positive: bool = False) -> None:
        if lo > hi:
            raise ValueError(f"{name}: min <= max required")
        if positive and (lo <= 0 or hi <= 0):
            raise ValueError(f"{name}: positive bounds required for log search")

    _rng("coarse_scaling", cfg.coarse_scaling_min, cfg.coarse_scaling_max)
    _rng("coarse_lamda_attn_in", cfg.coarse_lamda_attn_in_min, cfg.coarse_lamda_attn_in_max, positive=True)
    _rng("coarse_lamda_attn_out", cfg.coarse_lamda_attn_out_min, cfg.coarse_lamda_attn_out_max, positive=True)
    _rng("coarse_lamda_mlp_fc", cfg.coarse_lamda_mlp_fc_min, cfg.coarse_lamda_mlp_fc_max, positive=True)
    _rng("coarse_lamda_mlp_proj", cfg.coarse_lamda_mlp_proj_min, cfg.coarse_lamda_mlp_proj_max, positive=True)
    if cfg.lambda_structure in {"split10", "split15"}:
        _rng("coarse_scaling_back", cfg.coarse_scaling_back_min, cfg.coarse_scaling_back_max)
        _rng("coarse_lamda_attn_in_back", cfg.coarse_lamda_attn_in_back_min, cfg.coarse_lamda_attn_in_back_max, positive=True)
        _rng("coarse_lamda_attn_out_back", cfg.coarse_lamda_attn_out_back_min, cfg.coarse_lamda_attn_out_back_max, positive=True)
        _rng("coarse_lamda_mlp_fc_back", cfg.coarse_lamda_mlp_fc_back_min, cfg.coarse_lamda_mlp_fc_back_max, positive=True)
        _rng("coarse_lamda_mlp_proj_back", cfg.coarse_lamda_mlp_proj_back_min, cfg.coarse_lamda_mlp_proj_back_max, positive=True)
    if cfg.lambda_structure == "split15":
        _rng("coarse_scaling_mid", cfg.coarse_scaling_mid_min, cfg.coarse_scaling_mid_max)
        _rng("coarse_lamda_attn_in_mid", cfg.coarse_lamda_attn_in_mid_min, cfg.coarse_lamda_attn_in_mid_max, positive=True)
        _rng("coarse_lamda_attn_out_mid", cfg.coarse_lamda_attn_out_mid_min, cfg.coarse_lamda_attn_out_mid_max, positive=True)
        _rng("coarse_lamda_mlp_fc_mid", cfg.coarse_lamda_mlp_fc_mid_min, cfg.coarse_lamda_mlp_fc_mid_max, positive=True)
        _rng("coarse_lamda_mlp_proj_mid", cfg.coarse_lamda_mlp_proj_mid_min, cfg.coarse_lamda_mlp_proj_mid_max, positive=True)


def validate_assisted_config(cfg: REFORGEAssistedConfig) -> None:
    validate_common_config(cfg)
    if cfg.optimize_gamma or cfg.gamma != 0.0:
        raise ValueError("This assisted implementation uses pure activation Grams: gamma must be 0 with search disabled")
    if not (0.0 <= cfg.gamma <= 1.0):
        raise ValueError("gamma must be in [0, 1]")
    if not (0.0 <= cfg.gamma_min <= 1.0 and 0.0 <= cfg.gamma_max <= 1.0):
        raise ValueError("gamma_min/max must be in [0, 1]")
    if cfg.gamma_min > cfg.gamma_max:
        raise ValueError("gamma_min must be <= gamma_max")


def init_cuda_with_retry(retries: int = 3, retry_sleep_seconds: float = 5.0, device: str = "cuda:0") -> str:
    import torch

    attempts = max(1, int(retries))
    for attempt in range(1, attempts + 1):
        try:
            if not torch.cuda.is_available():
                raise RuntimeError("torch.cuda.is_available() is False")
            torch.cuda.init()
            torch.cuda.set_device(device)
            _ = torch.zeros(1, device=device)
            gpu_name = torch.cuda.get_device_name(torch.cuda.current_device())
            print(f"[bo] CUDA init success on attempt {attempt}/{attempts}: {device} ({gpu_name})", flush=True)
            return device
        except Exception as exc:
            if attempt >= attempts:
                raise RuntimeError(f"CUDA initialization failed after {attempts} attempts. Last error: {exc}") from exc
            print(
                f"[bo] CUDA init attempt {attempt}/{attempts} failed: {exc} | "
                f"sleep {retry_sleep_seconds}s then retry...",
                flush=True,
            )
            time.sleep(retry_sleep_seconds)
    return device


def _parse_task_list(task_names: str | None) -> list[str]:
    aliases = {
        "code": "coding",
        "coda": "coding",
        "coding": "coding",
        "safe": "safety",
        "safety": "safety",
        "multi": "multilingual",
        "multilingual": "multilingual",
        "instruction": "instruction",
        "math": "math",
    }
    if task_names:
        raw = re.split(r"[,\-]", task_names)
        normalized = []
        for task in raw:
            key = task.strip().lower()
            if not key:
                continue
            if key not in aliases:
                raise ValueError(f"Unsupported task name: {task}")
            normalized.append(aliases[key])
        seen: set[str] = set()
        final_tasks = []
        for task in normalized:
            if task not in seen:
                seen.add(task)
                final_tasks.append(task)
        if final_tasks:
            return final_tasks
    return ["instruction", "math", "coding", "safety", "multilingual"]


def _load_grams_as_stacked_dict(tasks: list[str], gram_dir: Path, shot: int, device: str = "cpu") -> dict[str, Any]:
    import torch

    if not tasks:
        raise ValueError("tasks must not be empty")

    def _load_gram(path: Path) -> dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(f"Gram file not found: {path}")
        try:
            with path.open("rb") as f:
                return pickle.load(f)
        except RuntimeError as exc:
            if "Attempting to deserialize object on a CUDA device" not in str(exc):
                raise
            return torch.load(str(path), map_location="cpu")

    first_path = gram_dir / f"{tasks[0]}_{shot}_shot_gram.pkl"
    first_gram = _load_gram(first_path)
    ref_keys = set(first_gram.keys())
    grams_by_param: dict[str, Any] = {}
    for key in ref_keys:
        t0 = first_gram[key].to(device)
        stacked = torch.empty((len(tasks), *t0.shape), dtype=t0.dtype, device=t0.device)
        stacked[0].copy_(t0)
        grams_by_param[key + ".weight"] = stacked
    del first_gram
    gc.collect()

    for task_idx, task in enumerate(tasks[1:], start=1):
        gram = _load_gram(gram_dir / f"{task}_{shot}_shot_gram.pkl")
        if set(gram.keys()) != ref_keys:
            missing = sorted(ref_keys - set(gram.keys()))[:8]
            extra = sorted(set(gram.keys()) - ref_keys)[:8]
            raise ValueError(f"Gram key mismatch for task {task}: missing={missing}, extra={extra}")
        for key in ref_keys:
            t = gram[key].to(device)
            dst = grams_by_param[key + ".weight"]
            if t.shape != dst.shape[1:]:
                raise ValueError(
                    f"Gram tensor shape mismatch at task={task}, key={key}: "
                    f"expected={tuple(dst.shape[1:])}, got={tuple(t.shape)}"
                )
            dst[task_idx].copy_(t)
        del gram
        gc.collect()
    return grams_by_param


def _get_merging_helpers() -> tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any]]:
    paths.ensure_src_on_path()
    from reforge_llama.merging.main import get_ft_ckpts
    from reforge_llama.merging.merging_methods import utils as merge_utils

    return get_ft_ckpts, merge_utils.state_dict_diff, merge_utils.stack_state_dicts


def build_precomputed_free_cache(base_model: str, anchor_model_path: str, task_names: str | None) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    get_ft_ckpts, state_dict_diff, stack_state_dicts = _get_merging_helpers()
    print("[cache] loading base, anchor, and task models...", flush=True)
    safe_model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype="auto")
    anchor_model = AutoModelForCausalLM.from_pretrained(anchor_model_path, torch_dtype="auto")
    ft_ckpts = get_ft_ckpts(base_model, task_names)
    ft_models = [AutoModelForCausalLM.from_pretrained(path, torch_dtype="auto") for path in ft_ckpts]
    tokenizer = AutoTokenizer.from_pretrained(base_model)

    print("[cache] building task-vector tensors...", flush=True)
    anchor_tv_sd = state_dict_diff(anchor_model, safe_model)
    ft_sds = [state_dict_diff(ft_model, safe_model) for ft_model in ft_models]
    tv_sd = stack_state_dicts(ft_sds)
    ft_sds_concat = [concat_qkv_in_merge_module(sd) for sd in ft_sds]
    tv_sd_concat = stack_state_dicts(ft_sds_concat)
    merge_keys = [
        key
        for key, value in anchor_tv_sd.items()
        if len(value.shape) != 1 and "embed" not in key.lower() and "lm_head" not in key
    ]
    print(f"[cache] ready. merge_keys={len(merge_keys)}", flush=True)
    del anchor_model, ft_models, safe_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "tokenizer": tokenizer,
        "anchor_tv_sd": anchor_tv_sd,
        "tv_sd": tv_sd,
        "tv_sd_concat": tv_sd_concat,
        "merge_keys": merge_keys,
    }


def build_precomputed_assisted_cache(
    base_model: str,
    anchor_model_path: str,
    task_names: str | None,
    gram_dir: Path,
    gram_shot: int,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    get_ft_ckpts, state_dict_diff, stack_state_dicts = _get_merging_helpers()
    print("[cache] loading base, anchor, and task models...", flush=True)
    safe_model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype="auto")
    anchor_model = AutoModelForCausalLM.from_pretrained(anchor_model_path, torch_dtype="auto")
    ft_ckpts = get_ft_ckpts(base_model, task_names)
    tokenizer = AutoTokenizer.from_pretrained(base_model)

    print("[cache] building task-vector tensors...", flush=True)
    anchor_tv_sd = state_dict_diff(anchor_model, safe_model)
    ft_sds = []
    for idx, ckpt in enumerate(ft_ckpts, start=1):
        print(f"[cache] loading task model {idx}/{len(ft_ckpts)}: {ckpt}", flush=True)
        ft_model = AutoModelForCausalLM.from_pretrained(ckpt, torch_dtype="auto")
        ft_sds.append(state_dict_diff(ft_model, safe_model))
        del ft_model
        gc.collect()
    tv_sd = stack_state_dicts(ft_sds)
    del ft_sds
    gc.collect()

    tasks = _parse_task_list(task_names)
    print(f"[cache] loading activation Grams for tasks={tasks}, shot={gram_shot}", flush=True)
    grams_by_param = _load_grams_as_stacked_dict(tasks, gram_dir, gram_shot, device="cpu")
    merge_keys = [
        key
        for key, value in anchor_tv_sd.items()
        if len(value.shape) != 1 and "embed" not in key.lower() and "lm_head" not in key
    ]
    missing = [key for key in merge_keys if key not in grams_by_param]
    if missing:
        raise RuntimeError(f"[cache] missing activation Grams for {len(missing)} merge keys; sample={missing[:5]}")
    print(f"[cache] ready. merge_keys={len(merge_keys)}", flush=True)
    del safe_model, anchor_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "tokenizer": tokenizer,
        "anchor_tv_sd": anchor_tv_sd,
        "tv_sd": tv_sd,
        "grams_by_param": grams_by_param,
        "merge_keys": merge_keys,
    }


_LAYER_INDEX_RE = re.compile(r"(?:^|\.)(?:model\.)?layers\.(\d+)\.")


def extract_layer_index_from_key(key: str) -> int | None:
    match = _LAYER_INDEX_RE.search(key)
    return int(match.group(1)) if match else None


def infer_split_layer_indices(merge_keys: list[str], *, num_segments: int) -> tuple[int, ...] | None:
    if num_segments < 2:
        raise ValueError("num_segments must be >= 2")
    layer_ids = sorted({idx for idx in (extract_layer_index_from_key(key) for key in merge_keys) if idx is not None})
    if len(layer_ids) < num_segments:
        return None
    boundaries = tuple(int(layer_ids[(seg * len(layer_ids)) // num_segments]) for seg in range(1, num_segments))
    if len(set(boundaries)) != len(boundaries):
        return None
    return boundaries


def infer_split_layer_index(merge_keys: list[str]) -> int | None:
    split = infer_split_layer_indices(merge_keys, num_segments=2)
    return split[0] if split else None


def build_segment_group_resolver(
    *,
    base_get_module_group: Callable[[str], str],
    split_layer_indices: tuple[int, ...],
    segment_names: tuple[str, ...],
) -> Callable[[str], str]:
    if len(segment_names) != len(split_layer_indices) + 1:
        raise ValueError("segment_names must be one longer than split_layer_indices")
    if tuple(split_layer_indices) != tuple(sorted(split_layer_indices)):
        raise ValueError("split_layer_indices must be sorted")

    def resolve(key: str) -> str:
        base_group = str(base_get_module_group(key))
        layer_idx = extract_layer_index_from_key(key)
        segment_idx = 0
        if layer_idx is not None:
            while segment_idx < len(split_layer_indices) and layer_idx >= split_layer_indices[segment_idx]:
                segment_idx += 1
        return f"{segment_names[segment_idx]}_{base_group}"

    return resolve


def make_trial_model_path_from_params(trial_save_root: Path, trial_number: int, params: dict[str, Any]) -> Path:
    ordered_keys = [
        "scaling_coef",
        "lamda_attn_in",
        "lamda_attn_out",
        "lamda_mlp_fc",
        "lamda_mlp_proj",
        "scaling_coef_front",
        "lamda_attn_in_front",
        "lamda_attn_out_front",
        "lamda_mlp_fc_front",
        "lamda_mlp_proj_front",
        "scaling_coef_back",
        "lamda_attn_in_back",
        "lamda_attn_out_back",
        "lamda_mlp_fc_back",
        "lamda_mlp_proj_back",
        "scaling_coef_mid",
        "lamda_attn_in_mid",
        "lamda_attn_out_mid",
        "lamda_mlp_fc_mid",
        "lamda_mlp_proj_mid",
        "gamma",
    ]
    abbrev = {
        "scaling_coef": "s",
        "lamda_attn_in": "ai",
        "lamda_attn_out": "ao",
        "lamda_mlp_fc": "mf",
        "lamda_mlp_proj": "mp",
        "scaling_coef_front": "sf",
        "lamda_attn_in_front": "aif",
        "lamda_attn_out_front": "aof",
        "lamda_mlp_fc_front": "mff",
        "lamda_mlp_proj_front": "mpf",
        "scaling_coef_back": "sb",
        "lamda_attn_in_back": "aib",
        "lamda_attn_out_back": "aob",
        "lamda_mlp_fc_back": "mfb",
        "lamda_mlp_proj_back": "mpb",
        "scaling_coef_mid": "sm",
        "lamda_attn_in_mid": "aim",
        "lamda_attn_out_mid": "aom",
        "lamda_mlp_fc_mid": "mfm",
        "lamda_mlp_proj_mid": "mpm",
        "gamma": "g",
    }
    parts: list[str] = []
    for key in ordered_keys:
        if key in params:
            parts.append(f"{abbrev[key]}{float(params[key]):.6g}")
    skip = {"stage", "split_layer_index", "split_layer_index_mid"}
    for key in sorted(k for k in params if k not in ordered_keys and k not in skip):
        value = params[key]
        if isinstance(value, (int, float)):
            parts.append(f"{re.sub(r'[^a-zA-Z0-9]+', '', key)[:8]}{float(value):.6g}")
    tag = "_".join(parts) if parts else "default"
    return trial_save_root / f"reforge_bo_trial_{trial_number:04d}_{safe_name(tag)}"


def _bootstrap_cache(cfg: BaseREFORGEConfig, tensor_keys: tuple[str, ...], build_fn: Callable[[], dict[str, Any]]) -> DiskTensorCacheHandle:
    from transformers import AutoTokenizer
    from reforge_llama.bo.utils.cache_identity import cache_identity, file_identity, write_json_atomic

    assert cfg.cache_disk_path is not None
    cache: dict[str, Any] = {"tokenizer": AutoTokenizer.from_pretrained(cfg.base_model), "merge_keys": []}
    for key in tensor_keys:
        cache[key] = None
    cfg.cache_disk_path.parent.mkdir(parents=True, exist_ok=True)
    handle = DiskTensorCacheHandle(cache, cfg.cache_disk_path, mode_label=cfg.setting, tensor_keys=tensor_keys)
    lock_path = None if cfg.disable_startup_lock else cfg.startup_lock_file
    with file_lock(lock_path):
        identity = cache_identity(cfg)
        manifest_path = cfg.cache_disk_path.with_suffix(".manifest.json")
        if cfg.cache_disk_path.exists():
            if not manifest_path.exists():
                raise ValueError("Existing tensor cache has no identity manifest; choose a new cache directory")
            manifest = json.loads(manifest_path.read_text())
            if manifest.get("inputs") != identity or manifest.get("payload") != file_identity(cfg.cache_disk_path):
                raise ValueError("Tensor cache identity mismatch; refusing stale model/Gram tensors")
            _setting_print(cfg.setting, f"[cache] reuse existing cache file: {cfg.cache_disk_path}")
            handle.ensure_ram()
            handle.drop_ram()
        else:
            wait_for_host_mem(cfg.startup_min_host_mem_gb, cfg.startup_mem_check_interval_sec)
            built = build_fn()
            cache.clear()
            cache.update(built)
            cache["tokenizer"] = AutoTokenizer.from_pretrained(cfg.base_model)
            if cfg.cache_dtype == "bf16":
                import torch

                _setting_print(cfg.setting, "[cache] casting cached tensors to bfloat16")
                for tensor_key in tensor_keys:
                    cache[tensor_key] = cast_state_dict_dtype(cache[tensor_key], torch.bfloat16)
            handle.save_to_disk_atomic()
            write_json_atomic(manifest_path, {"inputs": identity, "payload": file_identity(cfg.cache_disk_path)})
            handle.drop_ram()
    return handle


def _configure_merge_deps(cfg: BaseREFORGEConfig, merge_keys: list[str]) -> tuple[MergeDeps, int | None, int | None]:
    get_group: Callable[[str], str] = get_module_group
    split_layer_index = cfg.split_layer_index
    split_layer_index_mid = cfg.split_layer_index_mid
    if cfg.lambda_structure == "split10":
        if split_layer_index is None:
            split_layer_index = infer_split_layer_index(merge_keys)
        if split_layer_index is None:
            raise RuntimeError("split10 requires at least two identifiable transformer layers.")
        cfg.split_layer_index = split_layer_index
        _setting_print(cfg.setting, f"[split10] using split_layer_index={split_layer_index}")
        get_group = build_segment_group_resolver(
            base_get_module_group=get_module_group,
            split_layer_indices=(split_layer_index,),
            segment_names=("front", "back"),
        )
    elif cfg.lambda_structure == "split15":
        inferred = infer_split_layer_indices(merge_keys, num_segments=3)
        if split_layer_index is None:
            split_layer_index = inferred[0] if inferred else None
        if split_layer_index_mid is None:
            split_layer_index_mid = inferred[1] if inferred else None
        if split_layer_index is None or split_layer_index_mid is None:
            raise RuntimeError("split15 requires at least three identifiable transformer layers.")
        if split_layer_index >= split_layer_index_mid:
            raise RuntimeError("split15 requires split_layer_index < split_layer_index_mid.")
        cfg.split_layer_index = split_layer_index
        cfg.split_layer_index_mid = split_layer_index_mid
        _setting_print(
            cfg.setting,
            f"[split15] using split_layer_index={split_layer_index} split_layer_index_mid={split_layer_index_mid}",
        )
        get_group = build_segment_group_resolver(
            base_get_module_group=get_module_group,
            split_layer_indices=(split_layer_index, split_layer_index_mid),
            segment_names=("front", "mid", "back"),
        )
    return (
        MergeDeps(get_module_group=get_group, make_trial_model_path=make_trial_model_path_from_params),
        split_layer_index,
        split_layer_index_mid,
    )


def _base_runtime(cfg: BaseREFORGEConfig, handle: DiskTensorCacheHandle) -> REFORGERuntime:
    repo_root = paths.ensure_src_on_path()
    trial_save_root = Path(cfg.trial_save_path)
    trial_save_root.mkdir(parents=True, exist_ok=True)
    env_base = paths.prepend_pythonpath(os.environ.copy())
    env_base["CUDA_VISIBLE_DEVICES"] = cfg.gpu_id
    env_base["PYTHONUNBUFFERED"] = "1"
    env_base["REFORGE_BO_SETTING"] = cfg.setting
    shell = EvalShellRunner(repo_root)
    merge_deps, split_layer_index, split_layer_index_mid = _configure_merge_deps(cfg, list(handle.cache.get("merge_keys", [])))
    return REFORGERuntime(
        repo_root=repo_root,
        device="cuda:0",
        cache=handle,
        shell=shell,
        merge_deps=merge_deps,
        env_base=env_base,
        trial_save_root=trial_save_root,
        cfg=cfg,
        split_layer_index=split_layer_index,
        split_layer_index_mid=split_layer_index_mid,
    )


def bootstrap_runtime_free(cfg: REFORGEFreeConfig) -> REFORGERuntime:
    gid = (cfg.gpu_id or "0").strip().replace(" ", "")
    os.environ["CUDA_VISIBLE_DEVICES"] = gid
    _setting_print(cfg.setting, f"bootstrap runtime on gpu_id={gid}")
    device = init_cuda_with_retry(cfg.cuda_init_retries, cfg.cuda_init_retry_sleep, "cuda:0")
    handle = _bootstrap_cache(
        cfg,
        ("anchor_tv_sd", "tv_sd", "tv_sd_concat"),
        lambda: build_precomputed_free_cache(cfg.base_model, cfg.anchor_model_path, cfg.task_names),
    )
    rt = _base_runtime(cfg, handle)
    rt.device = device
    return rt


def bootstrap_runtime_assisted(cfg: REFORGEAssistedConfig) -> REFORGERuntime:
    gid = (cfg.gpu_id or "0").strip().replace(" ", "")
    os.environ["CUDA_VISIBLE_DEVICES"] = gid
    _setting_print(cfg.setting, f"bootstrap runtime on gpu_id={gid}")
    device = init_cuda_with_retry(cfg.cuda_init_retries, cfg.cuda_init_retry_sleep, "cuda:0")
    assert cfg.gram_dir is not None
    handle = _bootstrap_cache(
        cfg,
        ("anchor_tv_sd", "tv_sd", "grams_by_param"),
        lambda: build_precomputed_assisted_cache(
            cfg.base_model,
            cfg.anchor_model_path,
            cfg.task_names,
            cfg.gram_dir,
            cfg.gram_shot,
        ),
    )
    rt = _base_runtime(cfg, handle)
    rt.device = device
    return rt


def create_study(cfg: BaseREFORGEConfig) -> Any:
    import optuna

    apply_gp_acquisition_trace_patch(optuna)
    sampler = create_bo_sampler(optuna, seed=cfg.seed)
    peer_patterns = PEER_PATTERNS_REFORGE_FREE if cfg.setting == SETTING_FREE else PEER_PATTERNS_REFORGE_ASSISTED
    study = create_optuna_study(
        study_name=cfg.study_name,
        sampler=sampler,
        storage_url=cfg.storage_url,
        load_if_exists=cfg.load_if_exists,
        reset_study_if_exists=cfg.reset_study_if_exists,
        peer_patterns=peer_patterns if cfg.storage_url else None,
    )

    require_validation_protocol(study)
    return study


VALIDATION_PROTOCOL = "mbpp_ce_v1"


def require_validation_protocol(study: Any) -> None:
    """Refuse to mix trials scored with a different validation objective."""
    previous = study.user_attrs.get("validation_protocol")
    if previous not in (None, VALIDATION_PROTOCOL) or (previous is None and study.get_trials(deepcopy=False)):
        raise ValueError("Study was created with a different validation protocol; use a fresh study")
    study.set_user_attr("validation_protocol", VALIDATION_PROTOCOL)


def run_optimization_loop(study: Any, objective: Callable, cfg: BaseREFORGEConfig) -> None:
    if cfg.max_global_trials > 0 and cfg.storage_url:
        _setting_print(cfg.setting, f"shared-stop mode enabled: target COMPLETE={cfg.max_global_trials}")
        while True:
            done = count_completed_trials(study)
            if done >= cfg.max_global_trials:
                _setting_print(cfg.setting, f"target reached: COMPLETE={done}")
                break
            study.optimize(objective, n_trials=1, n_jobs=1)
    else:
        if cfg.optuna_n_jobs > 1:
            _setting_print(cfg.setting, f"WARN: optuna_n_jobs={cfg.optuna_n_jobs}; workers share one tensor cache.")
        study.optimize(objective, n_trials=cfg.n_trials, n_jobs=cfg.optuna_n_jobs)


def study_has_complete_trials(study: Any) -> bool:
    from optuna.trial import TrialState

    return any(trial.state == TrialState.COMPLETE for trial in study.trials)


def is_shared_sqlite_stop_mode(cfg: BaseREFORGEConfig) -> bool:
    return cfg.max_global_trials > 0 and bool((cfg.storage_url or "").strip())


def load_persistent_study_for_final_test(*, setting: str, study_name: str, storage_url: str, seed: int = 42) -> Any:
    cfg_cls = REFORGEFreeConfig if setting == SETTING_FREE else REFORGEAssistedConfig
    cfg = cfg_cls(
        study_name=study_name,
        storage_url=storage_url,
        seed=seed,
        load_if_exists=True,
        reset_study_if_exists=False,
        anchor_model_path=".",
    )
    return create_study(cfg)


def resolve_best_merged_model_dir(study: Any, *, final_save_path: Path | str) -> Path:
    if not study_has_complete_trials(study):
        raise RuntimeError("Study has no COMPLETE trials; cannot locate best merged model.")
    best_trial = study.best_trial
    raw = best_trial.user_attrs.get("merged_model_path")
    if not raw:
        raise RuntimeError("best trial is missing merged_model_path.")
    raw_path = Path(str(raw))
    final_root = paths.resolve_under_root(final_save_path, paths.output_root("final") / "best_models")
    final_candidate = final_root / raw_path.name
    if final_candidate.is_dir():
        return final_candidate.resolve()
    if raw_path.is_dir():
        return raw_path.resolve()
    raise FileNotFoundError(f"Best merged model not found at {final_candidate} or {raw_path}")


def best_trial_payload_from_study(study: Any) -> dict[str, Any]:
    if not study_has_complete_trials(study):
        return {
            "number": None,
            "value": None,
            "params": None,
            "merged_model_path": None,
            "code_source": None,
            "note": "No COMPLETE trials.",
        }
    best_trial = study.best_trial
    return {
        "number": best_trial.number,
        "value": study.best_value,
        "params": study.best_params,
        "merged_model_path": best_trial.user_attrs.get("merged_model_path"),
        "aggregate_scores": best_trial.user_attrs.get("val_aggregate_scores"),
        "task_scores": best_trial.user_attrs.get("val_task_scores"),
        "source_files": best_trial.user_attrs.get("val_source_files"),
        "code_source": best_trial.user_attrs.get("code_source"),
    }


def wait_until_no_running_trials(study: Any, *, poll_sec: float, timeout_sec: float, setting: str) -> None:
    from optuna.trial import TrialState

    t0 = time.monotonic()
    while True:
        running = [trial for trial in study.get_trials(deepcopy=False) if trial.state == TrialState.RUNNING]
        if not running:
            _setting_print(setting, "final test: no Optuna RUNNING trials.")
            return
        elapsed = time.monotonic() - t0
        if elapsed >= timeout_sec:
            sample = [(trial.number, str(trial.state)) for trial in running[:8]]
            raise RuntimeError(f"Timeout waiting for RUNNING trials to finish; sample={sample!r}")
        _setting_print(
            setting,
            f"final test: waiting for {len(running)} RUNNING trial(s) "
            f"({elapsed:.0f}s / timeout {timeout_sec:.0f}s)...",
        )
        time.sleep(poll_sec)


def execute_final_test(
    *,
    study: Any,
    best_model_path: str,
    best_trial_payload: dict[str, Any],
    completed_trials: int,
    study_name: str,
    final_test_output_json: Path,
    gpu_id: str,
    final_test_gpu_list: str,
    env_base: dict[str, str],
    shell: EvalShellRunner,
    need_quiet_before_test: bool,
    final_test_wait_running_poll_sec: float,
    final_test_wait_running_timeout_sec: float,
    final_test_post_quiet_sleep_sec: float,
    final_test_skip_wait_for_running: bool,
    setting: str,
    final_test_metrics_jsonl: Path | None = None,
) -> None:
    gpus_for_test = (final_test_gpu_list or "").strip().replace(" ", "")
    lock_path = final_test_output_json.with_suffix(final_test_output_json.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lockf:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
        try:
            if not best_model_path:
                _setting_print(setting, "WARN: no best model path; skip final test.")
                return
            if not Path(best_model_path).is_dir():
                _setting_print(setting, f"WARN: best model path missing: {best_model_path}; skip final test.")
                return
            if need_quiet_before_test and not final_test_skip_wait_for_running:
                wait_until_no_running_trials(
                    study,
                    poll_sec=final_test_wait_running_poll_sec,
                    timeout_sec=final_test_wait_running_timeout_sec,
                    setting=setting,
                )
                if final_test_post_quiet_sleep_sec > 0:
                    _setting_print(setting, f"final test: post-quiet sleep {final_test_post_quiet_sleep_sec}s")
                    time.sleep(final_test_post_quiet_sleep_sec)
            cuda_for_test = gpus_for_test if gpus_for_test else str(gpu_id)
            test_env = dict(env_base)
            test_env["MODEL_PATH"] = str(best_model_path)
            test_env["CUDA_VISIBLE_DEVICES"] = cuda_for_test
            test_env["TEST_PARALLEL_GPU_LIST"] = cuda_for_test
            _setting_print(setting, f"running final test on {best_model_path} (CUDA_VISIBLE_DEVICES={cuda_for_test})")
            res = shell.run_test_all(
                test_env,
                stream_output=True,
                stream_prefix=f"{_setting_prefix(setting)}[final-test] ",
            )
            if res.returncode != 0:
                raise RuntimeError(f"final test failed rc={res.returncode}")
            test_summary = shell.load_test_final_score(best_model_path)
            out_best = dict(best_trial_payload)
            out_best["merged_model_path"] = str(Path(best_model_path).resolve())
            payload = {
                "setting": setting,
                "study_name": study_name,
                "completed_trials": completed_trials,
                "best_trial": out_best,
                "test_summary": test_summary,
            }
            final_test_output_json.parent.mkdir(parents=True, exist_ok=True)
            final_test_output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            if final_test_metrics_jsonl is not None:
                append_jsonl_locked(
                    final_test_metrics_jsonl,
                    {
                        "setting": setting,
                        "study_name": study_name,
                        "completed_trials": completed_trials,
                        "best_trial_number": out_best.get("number"),
                        "best_trial_value": out_best.get("value"),
                        "best_trial_params": out_best.get("params"),
                        "merged_model_path": out_best.get("merged_model_path"),
                        "val_aggregate_scores": out_best.get("aggregate_scores"),
                        "val_task_scores": out_best.get("task_scores"),
                        "val_source_files": out_best.get("source_files"),
                        "code_source": out_best.get("code_source"),
                        "test_aggregate_scores": test_summary.get("aggregate_scores"),
                        "test_task_scores": test_summary.get("task_scores"),
                        "test_source_files": test_summary.get("source_files"),
                    },
                )
            _setting_print(setting, f"saved final test summary: {final_test_output_json}")
        finally:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)


def build_result_dict(
    study: Any,
    cfg: BaseREFORGEConfig,
    trial_logs: list[dict[str, Any]],
    *,
    host_mem_start_gb: float,
    cache_disk: Path,
) -> dict[str, Any]:
    if study_has_complete_trials(study):
        best_trial = study.best_trial
        best_payload = {
            "number": best_trial.number,
            "value": study.best_value,
            "params": study.best_params,
            "merged_model_path": best_trial.user_attrs.get("merged_model_path"),
            "aggregate_scores": best_trial.user_attrs.get("val_aggregate_scores"),
            "task_scores": best_trial.user_attrs.get("val_task_scores"),
            "source_files": best_trial.user_attrs.get("val_source_files"),
            "code_source": best_trial.user_attrs.get("code_source"),
        }
    else:
        best_payload = {
            "number": None,
            "value": None,
            "params": None,
            "merged_model_path": None,
            "code_source": None,
            "note": "No COMPLETE trials.",
        }
    return {
        "setting": cfg.setting,
        "study_name": cfg.study_name,
        "n_trials": cfg.n_trials,
        "gpu_id": cfg.gpu_id,
        "cache_dtype": cfg.cache_dtype,
        "cache_mode_active": "disk",
        "host_mem_available_gb_at_start": host_mem_start_gb,
        "cache_disk_path": str(cache_disk),
        "base_model": cfg.base_model,
        "task_names": cfg.task_names,
        "anchor_model_path": cfg.anchor_model_path,
        "gram_dir": str(getattr(cfg, "gram_dir", None)),
        "gram_shot": getattr(cfg, "gram_shot", None),
        "gamma": getattr(cfg, "gamma", None),
        "optimize_gamma": getattr(cfg, "optimize_gamma", None),
        "gamma_min": getattr(cfg, "gamma_min", None),
        "gamma_max": getattr(cfg, "gamma_max", None),
        "lambda_structure": cfg.lambda_structure,
        "split_layer_index": cfg.split_layer_index,
        "split_layer_index_mid": cfg.split_layer_index_mid,
        "trial_save_path": str(cfg.trial_save_path),
        "final_save_path": str(cfg.final_save_path),
        "keep_all_trial_models": cfg.keep_all_trial_models,
        "max_global_trials": cfg.max_global_trials,
        "best_trial": best_payload,
        "trial_logs": trial_logs,
        "trial_metrics_jsonl": str(cfg.trial_metrics_jsonl) if cfg.trial_metrics_jsonl else None,
        "final_test_metrics_jsonl": str(cfg.final_test_metrics_jsonl) if cfg.final_test_metrics_jsonl else None,
    }


def persist_outputs(
    study: Any,
    cfg: BaseREFORGEConfig,
    trial_logs: list[dict[str, Any]],
    rt: REFORGERuntime,
    *,
    host_mem_start_gb: float,
) -> dict[str, Any]:
    assert cfg.output_json is not None
    result = build_result_dict(
        study,
        cfg,
        trial_logs,
        host_mem_start_gb=host_mem_start_gb,
        cache_disk=rt.cache.disk_path,
    )
    best_mp = result["best_trial"].get("merged_model_path")
    best_path = Path(best_mp) if best_mp else Path()
    # Shared-study workers must leave trial directories at their immutable paths.
    # The launcher waits for every worker, then evaluates the global best once.
    # Moving here races with other workers and leaves stale paths in the study.
    if best_mp and is_shared_sqlite_stop_mode(cfg):
        result["best_model_storage"] = "trial_directory"
    elif best_mp and best_path.exists():
        final_root = Path(cfg.final_save_path)
        final_root.mkdir(parents=True, exist_ok=True)
        final_target = final_root / best_path.name
        if best_path.resolve() != final_target.resolve():
            if final_target.exists():
                shutil.rmtree(final_target)
            shutil.move(str(best_path), str(final_target))
            result["best_trial"]["merged_model_path_before_move"] = str(best_path)
            result["best_trial"]["merged_model_path"] = str(final_target)
        else:
            result["best_trial"]["merged_model_path"] = str(best_path)
    elif best_mp:
        _setting_print(cfg.setting, f"WARN: best model path missing: {best_mp}")

    cfg.output_json.parent.mkdir(parents=True, exist_ok=True)
    cfg.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    _setting_print(cfg.setting, "best_trial payload:")
    print(json.dumps(result["best_trial"], ensure_ascii=False, indent=2), flush=True)
    _setting_print(cfg.setting, f"saved BO result to: {cfg.output_json}")

    if cfg.run_test_after_complete and study_has_complete_trials(study):
        done = count_completed_trials(study)
        shared_stop = is_shared_sqlite_stop_mode(cfg)
        if shared_stop and done < cfg.max_global_trials:
            _setting_print(cfg.setting, f"skip final test: needs COMPLETE>={cfg.max_global_trials}, got {done}")
        elif shared_stop and done >= cfg.max_global_trials:
            _setting_print(
                cfg.setting,
                "shared sqlite target reached; run final test once after all workers exit:\n"
                "  python -m reforge_llama.bo.run_final_test "
                f"--setting {cfg.setting} --storage-url {cfg.storage_url!r} "
                f"--study-name {cfg.study_name!r} --max-global-trials {cfg.max_global_trials} "
                f"--final-save-path {str(cfg.final_save_path)!r}",
            )
        else:
            gpus_for_test = (cfg.final_test_gpu_list or "").strip().replace(" ", "")
            execute_final_test(
                study=study,
                best_model_path=str(result["best_trial"].get("merged_model_path") or ""),
                best_trial_payload=result["best_trial"],
                completed_trials=done,
                study_name=cfg.study_name,
                final_test_output_json=cfg.final_test_output_json,
                gpu_id=cfg.gpu_id,
                final_test_gpu_list=cfg.final_test_gpu_list,
                env_base=rt.env_base,
                shell=rt.shell,
                need_quiet_before_test=bool(gpus_for_test) and not cfg.final_test_skip_wait_for_running,
                final_test_wait_running_poll_sec=cfg.final_test_wait_running_poll_sec,
                final_test_wait_running_timeout_sec=cfg.final_test_wait_running_timeout_sec,
                final_test_post_quiet_sleep_sec=cfg.final_test_post_quiet_sleep_sec,
                final_test_skip_wait_for_running=cfg.final_test_skip_wait_for_running,
                setting=cfg.setting,
                final_test_metrics_jsonl=cfg.final_test_metrics_jsonl,
            )
    return result


__all__ = [
    "REFORGEAssistedConfig",
    "REFORGEFreeConfig",
    "REFORGERuntime",
    "SETTING_ASSISTED",
    "SETTING_FREE",
    "SETTINGS",
    "best_trial_payload_from_study",
    "bootstrap_runtime_assisted",
    "bootstrap_runtime_free",
    "create_study",
    "execute_final_test",
    "get_host_mem_available_gb",
    "load_persistent_study_for_final_test",
    "persist_outputs",
    "resolve_best_merged_model_dir",
    "run_optimization_loop",
    "study_has_complete_trials",
    "validate_assisted_config",
    "validate_common_config",
]
