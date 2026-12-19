"""Shell and optional Worker-5 adapter for REFORGE Llama evaluation."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from reforge_llama.bo.common import run_cmd


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


def _coerce_result(value: Any) -> CommandResult:
    if isinstance(value, CommandResult):
        return value
    if isinstance(value, tuple) and len(value) >= 3:
        return CommandResult(int(value[0]), str(value[1] or ""), str(value[2] or ""))
    rc = int(getattr(value, "returncode", 0))
    return CommandResult(rc, str(getattr(value, "stdout", "") or ""), str(getattr(value, "stderr", "") or ""))


def _maybe_worker5_runner(repo_root: Path) -> Any | None:
    """Best-effort adapter for the eval package owned by the eval worker."""
    candidates = ("reforge_llama.eval.runner", "reforge_llama.eval.shell_runner")
    class_names = ("REFORGELlamaEvalRunner", "LlamaEvalRunner", "EvalRunner", "EvalShellRunner")
    for module_name in candidates:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        for class_name in class_names:
            cls = getattr(module, class_name, None)
            if cls is None:
                continue
            for args in ((repo_root,), ()):
                try:
                    return cls(*args)
                except TypeError:
                    continue
    return None


class EvalShellRunner:
    """Run validation/test through Worker-5 runner when available, otherwise shell scripts."""

    VALID_SCRIPT_CANDIDATES = (
        ("scripts", "eval", "valid.sh"),
        ("scripts", "valid.sh"),
    )
    TEST_SCRIPT_CANDIDATES = (
        ("scripts", "eval", "test.sh"),
        ("scripts", "test.sh"),
    )

    def __init__(self, repo_root: Path) -> None:
        self._repo_root = repo_root.resolve()
        self._delegate = _maybe_worker5_runner(self._repo_root)

    @property
    def repo_root(self) -> Path:
        return self._repo_root

    def _find_script(self, candidates: tuple[tuple[str, ...], ...], label: str) -> Path:
        for parts in candidates:
            path = self._repo_root.joinpath(*parts)
            if path.exists():
                return path
        formatted = ", ".join(str(self._repo_root.joinpath(*parts)) for parts in candidates)
        raise FileNotFoundError(f"No REFORGE Llama {label} script found. Checked: {formatted}")

    def _delegate_call(self, method_names: tuple[str, ...], env: Mapping[str, str], **kwargs: Any) -> CommandResult | None:
        if self._delegate is None:
            return None
        for method_name in method_names:
            method = getattr(self._delegate, method_name, None)
            if callable(method):
                for call in (
                    lambda: method(env=env, **kwargs),
                    lambda: method(dict(env), **kwargs),
                    lambda: method(**kwargs),
                ):
                    try:
                        return _coerce_result(call())
                    except TypeError:
                        continue
        return None

    def run_valid_all(
        self,
        env: Mapping[str, str],
        *,
        stream_output: bool = False,
        stream_prefix: str = "",
    ) -> CommandResult:
        delegated = self._delegate_call(
            ("run_valid_all", "run_validation_all", "run_valid", "run_validation"),
            env,
            stream_output=stream_output,
            stream_prefix=stream_prefix,
        )
        if delegated is not None:
            return delegated
        script = self._find_script(self.VALID_SCRIPT_CANDIDATES, "validation")
        print(f"[eval][val] start | model_path={env.get('MODEL_PATH', '')} | script={script}", flush=True)
        rc, stdout, stderr = run_cmd(
            ["bash", str(script), "all"],
            env=dict(env),
            cwd=self._repo_root,
            stream_output=stream_output,
            stream_prefix=stream_prefix,
        )
        print(f"[eval][val] done | rc={rc} | model_path={env.get('MODEL_PATH', '')}", flush=True)
        return CommandResult(rc, stdout, stderr)

    def run_test_all(
        self,
        env: Mapping[str, str],
        *,
        stream_output: bool = False,
        stream_prefix: str = "",
    ) -> CommandResult:
        delegated = self._delegate_call(
            ("run_test_all", "run_final_test_all", "run_test", "run_final_test"),
            env,
            stream_output=stream_output,
            stream_prefix=stream_prefix,
        )
        if delegated is not None:
            return delegated
        script = self._find_script(self.TEST_SCRIPT_CANDIDATES, "test")
        print(f"[eval][test] start | model_path={env.get('MODEL_PATH', '')} | script={script}", flush=True)
        rc, stdout, stderr = run_cmd(
            ["bash", str(script), "all"],
            env=dict(env),
            cwd=self._repo_root,
            stream_output=stream_output,
            stream_prefix=stream_prefix,
        )
        print(f"[eval][test] done | rc={rc} | model_path={env.get('MODEL_PATH', '')}", flush=True)
        return CommandResult(rc, stdout, stderr)

    def load_val_final_score(self, model_path: Path | str) -> dict[str, Any]:
        mp = Path(model_path)
        print(f"[parser] val start | model_path={mp}", flush=True)
        from reforge_llama.bo.eval.artifact_index import format_index, index_val_artifacts
        from reforge_llama.bo.eval.score_parser import parse_val_score

        print(f"[parser] val artifacts | {format_index(index_val_artifacts(mp))}", flush=True)
        out = parse_val_score(mp)
        agg = out.get("aggregate_scores", {})
        print(f"[parser] val done | final_score={agg.get('final_score')}", flush=True)
        return out

    def load_test_final_score(self, model_path: Path | str) -> dict[str, Any]:
        mp = Path(model_path)
        print(f"[parser] test start | model_path={mp}", flush=True)
        from reforge_llama.bo.eval.artifact_index import format_index, index_test_artifacts
        from reforge_llama.bo.eval.score_parser import parse_test_score

        print(f"[parser] test artifacts | {format_index(index_test_artifacts(mp))}", flush=True)
        out = parse_test_score(mp)
        agg = out.get("aggregate_scores", {})
        print(f"[parser] test done | final_score={agg.get('final_score')}", flush=True)
        return out
