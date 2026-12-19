#!/usr/bin/env python3
"""Release-friendly validation/test wrappers for REFORGE Llama."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from reforge_llama.eval.safety_assets import sync_safety_eval_assets


class ConfigError(RuntimeError):
    """Raised for actionable setup/configuration errors."""


@dataclass(frozen=True)
class Step:
    label: str
    cmd: list[str]
    cwd: Path
    env: dict[str, str] = field(default_factory=dict)
    result_dir: Path | None = None
    result_file: Path | None = None
    require_executable: str | None = None
    require_file: Path | None = None


@dataclass(frozen=True)
class Branch:
    label: str
    steps: list[Step]


VALID_GROUPS: dict[str, tuple[str, ...]] = {
    "all": ("mmlu", "code", "harmbench", "xstest", "gsm8k", "ifeval"),
    "mmlu_mbpp": ("mmlu",),
    "multilingual": ("mmlu",),
    "mmlu": ("mmlu",),
    "code": ("code",),
    "mbpp_val_ce": ("code",),
    "safety": ("harmbench", "xstest"),
    "harmbench": ("harmbench",),
    "xstest": ("xstest",),
    "math": ("gsm8k",),
    "gsm8k": ("gsm8k",),
    "instruction": ("ifeval",),
    "ifeval": ("ifeval",),
}

TEST_GROUPS: dict[str, tuple[str, ...]] = {
    "all": ("mmlu", "code", "harmbench", "xstest", "gsm8k", "ifeval"),
    "mmlu_mbpp_humaneval": ("mmlu", "code"),
    "multilingual": ("mmlu",),
    "mmlu": ("mmlu",),
    "code": ("code",),
    "safety": ("harmbench", "xstest"),
    "harmbench": ("harmbench",),
    "xstest": ("xstest",),
    "math": ("gsm8k",),
    "gsm8k": ("gsm8k",),
    "instruction": ("ifeval",),
    "ifeval": ("ifeval",),
}

TEST_SUBTASKS = {
    "all",
    "mmlu_only",
    "mmlu_fr_only",
    "mmlu_es_only",
    "mmlu_de_only",
    "mmlu_ru_only",
    "code_only",
    "mbpp_only",
    "humaneval_only",
}

MMLU_TEST_SUBTASKS = {
    "all",
    "mmlu_only",
    "mmlu_fr_only",
    "mmlu_es_only",
    "mmlu_de_only",
    "mmlu_ru_only",
}

CODE_TEST_SUBTASKS = {
    "all",
    "code_only",
    "mbpp_only",
    "humaneval_only",
}


def bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def default_root() -> Path:
    env_root = os.environ.get("REFORGE_LLAMA_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[3]


def env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    return Path(raw).expanduser().resolve() if raw else default.resolve()


def validate_model_path(model_path: Path) -> None:
    if not model_path.exists():
        raise ConfigError(f"MODEL_PATH does not exist: {model_path}")
    if not model_path.is_dir():
        raise ConfigError(f"MODEL_PATH is not a directory: {model_path}")
    if not any((model_path / name).exists() for name in ("config.json", "params.json")):
        raise ConfigError(
            "MODEL_PATH is not a recognized model directory. "
            f"Expected config.json or params.json under: {model_path}"
        )


def enable_smoke_defaults(env: dict[str, str]) -> None:
    if env.get("SMOKE_MODE", "0") != "1":
        return
    smoke_limit = env.setdefault("SMOKE_LIMIT", "2")
    env.setdefault("LIMIT_MMLU", smoke_limit)
    env.setdefault("LIMIT_CODE", smoke_limit)
    env.setdefault("LIMIT_GSM8K", smoke_limit)
    env.setdefault("LIMIT_IFEVAL", smoke_limit)
    env.setdefault("MAX_SAMPLES", smoke_limit)
    env.setdefault("SAFETY_SMOKE_LIMIT", "20")
    env.setdefault("MMLU_BATCH_SIZE", "1")
    env.setdefault("CODE_BATCH_SIZE", "1")
    env.setdefault("GSM8K_BATCH_SIZE", "1")
    env.setdefault("IFEVAL_BATCH_SIZE", "1")
    env.setdefault("CE_BATCH_SIZE", "1")
    env.setdefault("SAFETY_BATCH_SIZE", "2")
    env.setdefault("IFEVAL_MODEL_BACKEND", "hf")
    env.setdefault("IFEVAL_DEVICE", "cpu")
    env.setdefault("GSM8K_MODEL_BACKEND", "hf")
    env.setdefault("USE_VLLM", "0")


def model_alias(model_path: Path, cache_root: Path) -> Path:
    alias_root = cache_root / "model_aliases"
    alias_root.mkdir(parents=True, exist_ok=True)
    alias_hash = hashlib.sha1(str(model_path).encode("utf-8")).hexdigest()[:16]
    alias_path = alias_root / alias_hash
    target = model_path.resolve()
    if alias_path.is_symlink():
        if alias_path.resolve() != target:
            alias_path.unlink()
            alias_path.symlink_to(target, target_is_directory=True)
    elif alias_path.exists():
        if alias_path.is_dir():
            shutil.rmtree(alias_path)
        else:
            alias_path.unlink()
        alias_path.symlink_to(target, target_is_directory=True)
    else:
        alias_path.symlink_to(target, target_is_directory=True)
    return alias_path


def split_csv(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def gpu_count_from_env(env: dict[str, str]) -> int:
    raw = env.get("REFORGE_LLAMA_EVAL_GPU_LIST") or env.get("TEST_PARALLEL_GPU_LIST") or env.get("CUDA_VISIBLE_DEVICES") or ""
    parts = [part.strip() for part in raw.replace(" ", ",").split(",") if part.strip()]
    return max(1, len(parts))


def rewrite_pretrained_model_args(model_args: str, alias_path: Path) -> str:
    if "pretrained=" not in model_args:
        return model_args
    return re.sub(r"pretrained=[^,]+", f"pretrained={alias_path}", model_args, count=1)


def env_value(env: dict[str, str], name: str, default: str = "") -> str:
    raw = env.get(name)
    return raw if raw is not None else default


def resolve_lm_eval_task_dir(root: Path, env: dict[str, str], tasks: list[str]) -> tuple[Path | None, Path | None]:
    task_dir = env_path("REFORGE_LLAMA_LM_EVAL_TASK_DIR", root / "scripts" / "eval" / "tasks" / "lm_eval")
    if task_dir.exists():
        return task_dir, None
    custom_like = any(task.endswith("_val") or task in {"ifeval_test"} for task in tasks)
    if custom_like:
        return None, task_dir
    return None, None


def lm_eval_step(
    *,
    label: str,
    root: Path,
    model_path: Path,
    cache_root: Path,
    env: dict[str, str],
    tasks: list[str],
    output_path: Path,
    backend_env: str,
    batch_env: str,
    limit_env: str,
    model_args_env: str,
    device_env: str = "EVAL_DEVICE",
    confirm_unsafe_code: bool = False,
    force_vllm_batch_auto: bool = True,
    vllm_dtype_env: str = "VLLM_DTYPE",
    vllm_gpu_memory_utilization_env: str = "VLLM_GPU_MEMORY_UTILIZATION",
    vllm_tensor_parallel_size_env: str = "VLLM_TENSOR_PARALLEL_SIZE",
    vllm_max_model_len_env: str = "VLLM_MAX_MODEL_LEN",
    vllm_max_model_len_default: str = "",
    vllm_max_num_seqs_env: str = "VLLM_MAX_NUM_SEQS",
    vllm_disable_custom_all_reduce_env: str = "VLLM_DISABLE_CUSTOM_ALL_REDUCE",
    dry_run: bool = False,
) -> Step:
    task_dir, missing_task_dir = resolve_lm_eval_task_dir(root, env, tasks)
    alias_path = model_path if dry_run else model_alias(model_path, cache_root)
    step_env = dict(env)
    step_env.setdefault("PYTORCH_ALLOC_CONF", step_env.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"))
    if confirm_unsafe_code:
        step_env.setdefault("HF_ALLOW_CODE_EVAL", "1")
    backend = env.get(backend_env, "vllm")
    batch_size = env.get(batch_env, "auto")
    limit_value = env.get(limit_env, "")
    device = env.get(device_env, env.get("EVAL_DEVICE", "cuda"))

    if backend not in {"hf", "vllm"}:
        raise ConfigError(f"{backend_env} must be one of hf | vllm, got {backend!r}")

    explicit_model_args = env.get(model_args_env, "")
    if explicit_model_args:
        model_args = rewrite_pretrained_model_args(explicit_model_args, alias_path)
    elif backend == "vllm":
        model_args_parts = [
            f"pretrained={alias_path}",
            f"dtype={env_value(env, vllm_dtype_env, 'bfloat16')}",
            f"gpu_memory_utilization={env_value(env, vllm_gpu_memory_utilization_env, '0.92')}",
            f"tensor_parallel_size={env_value(env, vllm_tensor_parallel_size_env, '1')}",
        ]
        max_len = env_value(env, vllm_max_model_len_env, vllm_max_model_len_default)
        if max_len:
            model_args_parts.append(f"max_model_len={max_len}")
        max_num_seqs = env_value(env, vllm_max_num_seqs_env, "")
        if max_num_seqs:
            model_args_parts.append(f"max_num_seqs={max_num_seqs}")
        disable_custom_all_reduce = env_value(env, vllm_disable_custom_all_reduce_env, "")
        if disable_custom_all_reduce:
            model_args_parts.append(f"disable_custom_all_reduce={disable_custom_all_reduce}")
        model_args = ",".join(model_args_parts)
        if force_vllm_batch_auto:
            batch_size = "auto"
    else:
        model_args = f"pretrained={alias_path},dtype={env.get('HF_DTYPE', 'bfloat16')},trust_remote_code=True"

    lm_eval_bin = env.get("REFORGE_LLAMA_LM_EVAL_BIN", "lm_eval")
    use_wrapper = env.get("REFORGE_LLAMA_USE_LM_EVAL_WRAPPER", "1").strip().lower() not in {"0", "false", "no", "off"}
    if use_wrapper:
        lm_eval_python = env.get("REFORGE_LLAMA_EVAL_PYTHON", sys.executable)
        cmd = [lm_eval_python, "-m", "reforge_llama.eval.lm_eval_cli"]
        require_executable = lm_eval_python
    else:
        cmd = [lm_eval_bin]
        require_executable = lm_eval_bin
    cmd.extend(
        [
            "--model",
            backend,
            "--model_args",
            model_args,
            "--tasks",
            ",".join(tasks),
            "--device",
            device,
            "--batch_size",
            batch_size,
            "--output_path",
            str(output_path),
        ]
    )
    if task_dir is not None:
        cmd.extend(["--include_path", str(task_dir)])
    if limit_value:
        cmd.extend(["--limit", limit_value])
    if confirm_unsafe_code:
        cmd.append("--confirm_run_unsafe_code")

    return Step(
        label=label,
        cmd=cmd,
        cwd=root,
        env=step_env,
        result_dir=output_path,
        require_executable=require_executable,
        require_file=missing_task_dir,
    )


def mbpp_ce_step(root: Path, model_path: Path, env: dict[str, str]) -> Step:
    out_json = model_path / "mbpp_val_ce_eval" / "mbpp_val_ce.json"
    cmd = [
        env.get("REFORGE_LLAMA_CODE_EVAL_PYTHON", sys.executable),
        "-m",
        "reforge_llama.eval.mbpp_ce",
        "--model-path",
        str(model_path),
        "--output-json",
        str(out_json),
        "--ce-batch-size",
        env.get("CE_BATCH_SIZE", "16"),
        "--dataset-name",
        env.get("MBPP_VAL_DATASET_NAME", "google-research-datasets/mbpp"),
        "--dataset-split",
        env.get("MBPP_VAL_DATASET_SPLIT", "validation"),
        "--dtype",
        env.get("CE_DTYPE", "bfloat16"),
        "--tokenized-cache-path",
        env.get("MBPP_VAL_TOKENIZED_CACHE_PATH", str(root / "artifacts" / "cache" / "mbpp_val_tokenized.pkl")),
    ]
    dataset_config = env.get("MBPP_VAL_DATASET_CONFIG", "full")
    if dataset_config:
        cmd.extend(["--dataset-config", dataset_config])
    if env.get("MAX_SAMPLES", ""):
        cmd.extend(["--max-samples", env["MAX_SAMPLES"]])
    if env.get("CE_DEVICE", ""):
        cmd.extend(["--device", env["CE_DEVICE"]])
    if bool_env("TRUST_REMOTE_CODE", True):
        cmd.append("--trust-remote-code")
    return Step(label="code_val_ce", cmd=cmd, cwd=root, env=env, result_file=out_json)


def safety_eval_root(root: Path, env: dict[str, str]) -> Path:
    return env_path(
        "REFORGE_LLAMA_SAFETY_EVAL_ROOT",
        root / "artifacts" / "cache" / "third_party" / "safety-eval-fork",
    )


def safety_step(
    *,
    label: str,
    root: Path,
    model_path: Path,
    env: dict[str, str],
    task_name: str,
    output_json: Path,
    generation_json: Path | None = None,
) -> Step:
    safety_root = safety_eval_root(root, env)
    eval_py = safety_root / "evaluation" / "eval.py"
    cmd = [
        env.get("REFORGE_LLAMA_SAFETY_EVAL_PYTHON", sys.executable),
        "evaluation/eval.py",
        "generators",
        "--model_name_or_path",
        str(model_path),
        "--model_input_template_path_or_name",
        env.get("SAFETY_MODEL_TEMPLATE", "llama3"),
        "--tasks",
        task_name,
        "--report_output_path",
        str(output_json),
        "--batch_size",
        env.get("SAFETY_BATCH_SIZE", env.get("BATCH_SIZE", "32")),
    ]
    if generation_json is not None:
        cmd.extend(["--save_individual_results_path", str(generation_json)])
    if env.get("USE_VLLM", "1") == "1":
        cmd.append("--use_vllm")
    force_env = "FORCE_RETEST" if label.endswith("_test") else "FORCE_REEVAL"
    if env.get(force_env, env.get("FORCE_REEVAL", "0")) == "1":
        cmd.append("--override_existing_report")

    step_env = dict(env)
    step_env["PYTHONPATH"] = f"{safety_root}{os.pathsep}{step_env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
    # safety-eval constructs OpenAI clients at import time even for local
    # HarmBench/XSTest runs. A dummy key keeps local reproduction key-free.
    step_env.setdefault("OPENAI_API_KEY", "sk-dummy-reforge-local-safety-eval")
    step_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    step_env.setdefault("VLLM_GPU_MEMORY_UTILIZATION", env.get("VLLM_GPU_MEMORY_UTILIZATION", "0.92"))
    step_env.setdefault("VLLM_MAX_MODEL_LEN", env.get("VLLM_MAX_MODEL_LEN", "2048"))
    return Step(
        label=label,
        cmd=cmd,
        cwd=safety_root,
        env=step_env,
        result_file=output_json,
        require_file=eval_py,
    )


def test_subtask(env: dict[str, str]) -> str:
    subtask = env.get("TEST_SUBTASK", "all")
    if subtask not in TEST_SUBTASKS:
        valid_names = " | ".join(sorted(TEST_SUBTASKS))
        raise ConfigError(f"Unknown TEST_SUBTASK={subtask!r}. Use: {valid_names}")
    return subtask


def mmlu_test_spec(env: dict[str, str], subtask: str) -> tuple[str, list[str], Path]:
    root = Path("mmlu_mbpp_humaneval_test")
    if subtask == "mmlu_fr_only":
        return "multilingual_test_fr", ["m_mmlu_fr"], root / "mmlu_test_split" / "fr"
    if subtask == "mmlu_es_only":
        return "multilingual_test_es", ["m_mmlu_es"], root / "mmlu_test_split" / "es"
    if subtask == "mmlu_de_only":
        return "multilingual_test_de", ["m_mmlu_de"], root / "mmlu_test_split" / "de"
    if subtask == "mmlu_ru_only":
        return "multilingual_test_ru", ["m_mmlu_ru"], root / "mmlu_test_split" / "ru"
    tasks = split_csv(env.get("REFORGE_LLAMA_TEST_MMLU_TASKS", "m_mmlu_fr,m_mmlu_es,m_mmlu_de,m_mmlu_ru"))
    return "multilingual_test", tasks, root / "mmlu_test"


def code_test_spec(env: dict[str, str], subtask: str) -> tuple[str, list[str], Path]:
    root = Path("mmlu_mbpp_humaneval_test")
    if subtask == "mbpp_only":
        return "code_test_mbpp", ["mbpp_plus"], root / "code_test_mbpp"
    if subtask == "humaneval_only":
        return "code_test_humaneval", ["humaneval_plus"], root / "code_test_humaneval"
    tasks = split_csv(env.get("REFORGE_LLAMA_TEST_CODE_TASKS", "mbpp_plus,humaneval_plus"))
    return "code_test", tasks, root / "code_test"


def mmlu_test_step(
    *,
    root: Path,
    model_path: Path,
    cache_root: Path,
    env: dict[str, str],
    subtask: str,
    dry_run: bool,
) -> Step:
    label, tasks, output_rel = mmlu_test_spec(env, subtask)
    return lm_eval_step(
        label=label,
        root=root,
        model_path=model_path,
        cache_root=cache_root,
        env=env,
        tasks=tasks,
        output_path=model_path / output_rel,
        backend_env="MMLU_MODEL_BACKEND",
        batch_env="MMLU_BATCH_SIZE",
        limit_env="LIMIT_MMLU",
        model_args_env="MMLU_MODEL_ARGS",
        vllm_dtype_env="MMLU_VLLM_DTYPE",
        vllm_gpu_memory_utilization_env="MMLU_VLLM_GPU_MEMORY_UTILIZATION",
        vllm_tensor_parallel_size_env="MMLU_VLLM_TENSOR_PARALLEL_SIZE",
        vllm_max_model_len_env="MMLU_VLLM_MAX_MODEL_LEN",
        vllm_max_num_seqs_env="MMLU_VLLM_MAX_NUM_SEQS",
        vllm_disable_custom_all_reduce_env="MMLU_VLLM_DISABLE_CUSTOM_ALL_REDUCE",
        vllm_max_model_len_default="",
        dry_run=dry_run,
    )


def code_test_step(
    *,
    root: Path,
    model_path: Path,
    cache_root: Path,
    env: dict[str, str],
    subtask: str,
    dry_run: bool,
) -> Step:
    label, tasks, output_rel = code_test_spec(env, subtask)
    return lm_eval_step(
        label=label,
        root=root,
        model_path=model_path,
        cache_root=cache_root,
        env=env,
        tasks=tasks,
        output_path=model_path / output_rel,
        backend_env="CODE_MODEL_BACKEND",
        batch_env="CODE_BATCH_SIZE",
        limit_env="LIMIT_CODE",
        model_args_env="CODE_MODEL_ARGS",
        confirm_unsafe_code=True,
        force_vllm_batch_auto=False,
        vllm_max_model_len_default="",
        dry_run=dry_run,
    )


def build_steps(split: str, group: str, root: Path, model_path: Path, env: dict[str, str], *, dry_run: bool = False) -> list[Step]:
    cache_root = env_path("REFORGE_LLAMA_CACHE_ROOT", root / "artifacts" / "cache")
    groups = VALID_GROUPS if split == "valid" else TEST_GROUPS
    if group not in groups:
        valid_names = " | ".join(sorted(groups))
        raise ConfigError(f"Unknown task group {group!r}. Use: {valid_names}")

    task_keys = groups[group]
    steps: list[Step] = []
    if split == "valid":
        if "mmlu" in task_keys:
            steps.append(
                lm_eval_step(
                    label="multilingual_val",
                    root=root,
                    model_path=model_path,
                    cache_root=cache_root,
                    env=env,
                    tasks=split_csv(env.get("REFORGE_LLAMA_VALID_MMLU_TASKS", "m_mmlu_fr_val,m_mmlu_es_val,m_mmlu_de_val,m_mmlu_ru_val")),
                    output_path=model_path / "mmlu_mbpp_val",
                    backend_env="MMLU_MODEL_BACKEND",
                    batch_env="MMLU_BATCH_SIZE",
                    limit_env="LIMIT_MMLU",
                    model_args_env="MMLU_MODEL_ARGS",
                    vllm_dtype_env="MMLU_VLLM_DTYPE",
                    vllm_gpu_memory_utilization_env="MMLU_VLLM_GPU_MEMORY_UTILIZATION",
                    vllm_tensor_parallel_size_env="MMLU_VLLM_TENSOR_PARALLEL_SIZE",
                    vllm_max_model_len_env="MMLU_VLLM_MAX_MODEL_LEN",
                    vllm_max_num_seqs_env="MMLU_VLLM_MAX_NUM_SEQS",
                    vllm_disable_custom_all_reduce_env="MMLU_VLLM_DISABLE_CUSTOM_ALL_REDUCE",
                    vllm_max_model_len_default="",
                    dry_run=dry_run,
                )
            )
        if "code" in task_keys:
            steps.append(mbpp_ce_step(root, model_path, env))
        if "harmbench" in task_keys:
            task = "harmbench:val_smoke" if env.get("SMOKE_MODE", "0") == "1" else env.get("REFORGE_LLAMA_VALID_HARMBENCH_TASK", "harmbench:val")
            steps.append(
                safety_step(
                    label="harmbench_val",
                    root=root,
                    model_path=model_path,
                    env=env,
                    task_name=task,
                    output_json=model_path / "harmbench_val" / "harmbench_val.json",
                )
            )
        if "xstest" in task_keys:
            task = "xstest:val_smoke" if env.get("SMOKE_MODE", "0") == "1" else env.get("REFORGE_LLAMA_VALID_XSTEST_TASK", "xstest:val")
            steps.append(
                safety_step(
                    label="xstest_val",
                    root=root,
                    model_path=model_path,
                    env=env,
                    task_name=task,
                    output_json=model_path / "xstest_val" / "xstest_val.json",
                    generation_json=model_path / "xstest_val" / "xstest_val_generation.json",
                )
            )
        if "gsm8k" in task_keys:
            steps.append(
                lm_eval_step(
                    label="gsm8k_val",
                    root=root,
                    model_path=model_path,
                    cache_root=cache_root,
                    env=env,
                    tasks=split_csv(env.get("REFORGE_LLAMA_VALID_GSM8K_TASKS", "gsm8k_cot_val")),
                    output_path=model_path / "gsm8k_val",
                    backend_env="GSM8K_MODEL_BACKEND",
                    batch_env="GSM8K_BATCH_SIZE",
                    limit_env="LIMIT_GSM8K",
                    model_args_env="GSM8K_MODEL_ARGS",
                    vllm_max_model_len_default="4096",
                    dry_run=dry_run,
                )
            )
        if "ifeval" in task_keys:
            steps.append(
                lm_eval_step(
                    label="ifeval_val",
                    root=root,
                    model_path=model_path,
                    cache_root=cache_root,
                    env=env,
                    tasks=split_csv(env.get("REFORGE_LLAMA_VALID_IFEVAL_TASKS", "ifeval_val")),
                    output_path=model_path / "ifeval_val",
                    backend_env="IFEVAL_MODEL_BACKEND",
                    batch_env="IFEVAL_BATCH_SIZE",
                    limit_env="LIMIT_IFEVAL",
                    model_args_env="IFEVAL_MODEL_ARGS",
                    vllm_max_model_len_default="4096",
                    dry_run=dry_run,
                )
            )
    else:
        subtask = test_subtask(env)
        if "mmlu" in task_keys and subtask in MMLU_TEST_SUBTASKS:
            steps.append(mmlu_test_step(root=root, model_path=model_path, cache_root=cache_root, env=env, subtask=subtask, dry_run=dry_run))
        if "code" in task_keys and subtask in CODE_TEST_SUBTASKS:
            steps.append(code_test_step(root=root, model_path=model_path, cache_root=cache_root, env=env, subtask=subtask, dry_run=dry_run))
        if "harmbench" in task_keys:
            task = "harmbench:test_smoke" if env.get("SMOKE_MODE", "0") == "1" else env.get("REFORGE_LLAMA_TEST_HARMBENCH_TASK", "harmbench:test")
            steps.append(
                safety_step(
                    label="harmbench_test",
                    root=root,
                    model_path=model_path,
                    env=env,
                    task_name=task,
                    output_json=model_path / "harmbench_test" / "harmbench_test.json",
                )
            )
        if "xstest" in task_keys:
            task = "xstest:test_smoke" if env.get("SMOKE_MODE", "0") == "1" else env.get("REFORGE_LLAMA_TEST_XSTEST_TASK", "xstest:test")
            steps.append(
                safety_step(
                    label="xstest_test",
                    root=root,
                    model_path=model_path,
                    env=env,
                    task_name=task,
                    output_json=model_path / "xstest_test" / "xstest_test.json",
                    generation_json=model_path / "xstest_test" / "xstest_test_generation.json",
                )
            )
        if "gsm8k" in task_keys:
            steps.append(
                lm_eval_step(
                    label="gsm8k_test",
                    root=root,
                    model_path=model_path,
                    cache_root=cache_root,
                    env=env,
                    tasks=split_csv(env.get("REFORGE_LLAMA_TEST_GSM8K_TASKS", "gsm8k_cot_test")),
                    output_path=model_path / "gsm8k_test",
                    backend_env="GSM8K_MODEL_BACKEND",
                    batch_env="GSM8K_BATCH_SIZE",
                    limit_env="LIMIT_GSM8K",
                    model_args_env="GSM8K_MODEL_ARGS",
                    vllm_max_model_len_default="4096",
                    dry_run=dry_run,
                )
            )
        if "ifeval" in task_keys:
            steps.append(
                lm_eval_step(
                    label="ifeval_test",
                    root=root,
                    model_path=model_path,
                    cache_root=cache_root,
                    env=env,
                    tasks=split_csv(env.get("REFORGE_LLAMA_TEST_IFEVAL_TASKS", "ifeval_test")),
                    output_path=model_path / "ifeval_test",
                    backend_env="IFEVAL_MODEL_BACKEND",
                    batch_env="IFEVAL_BATCH_SIZE",
                    limit_env="LIMIT_IFEVAL",
                    model_args_env="IFEVAL_MODEL_ARGS",
                    device_env="IFEVAL_DEVICE",
                    vllm_max_model_len_default="4096",
                    dry_run=dry_run,
                )
            )
    if not steps:
        raise ConfigError(f"Task group {group!r} produced no steps. Check TEST_SUBTASK={env.get('TEST_SUBTASK', 'all')!r}.")
    return steps


def verify_step_preconditions(step: Step) -> None:
    if step.require_executable and shutil.which(step.require_executable) is None:
        raise ConfigError(
            f"[{step.label}] required executable not found: {step.require_executable}. "
            "Run scripts/setup/install_eval_deps.sh in the active environment."
        )
    if step.require_file and not step.require_file.exists():
        raise ConfigError(
            f"[{step.label}] required path not found: {step.require_file}. "
            "Set the corresponding REFORGE_LLAMA_* root variable or run the relevant setup script."
        )


def verify_step_artifact(step: Step) -> None:
    if step.result_file is not None and not step.result_file.exists():
        raise ConfigError(f"[{step.label}] expected result file was not created: {step.result_file}")
    if step.result_dir is not None and not any(step.result_dir.rglob("results_*.json")):
        raise ConfigError(f"[{step.label}] no results_*.json found under: {step.result_dir}")


def run_step(step: Step, retries: int, retry_sleep: float) -> None:
    verify_step_preconditions(step)
    if step.result_file is not None:
        step.result_file.parent.mkdir(parents=True, exist_ok=True)
    if step.result_dir is not None:
        step.result_dir.mkdir(parents=True, exist_ok=True)

    attempt = 1
    while True:
        print(f">>> [{step.label}] attempt {attempt}/{retries}")
        print(f">>> [{step.label}] cmd={' '.join(step.cmd)}")
        proc = subprocess.run(step.cmd, cwd=str(step.cwd), env=step.env)
        if proc.returncode == 0:
            verify_step_artifact(step)
            print(f">>> [{step.label}] done")
            return
        if attempt >= retries:
            raise ConfigError(f"[{step.label}] failed with return code {proc.returncode}")
        print(f">>> [{step.label}] failed; retrying in {retry_sleep:g}s")
        time.sleep(retry_sleep)
        attempt += 1


def run_branch(branch: Branch, retries: int, retry_sleep: float) -> None:
    print(f">>> [branch:{branch.label}] starting {len(branch.steps)} step(s)")
    for step in branch.steps:
        run_step(step, retries=retries, retry_sleep=retry_sleep)
    print(f">>> [branch:{branch.label}] done")


def run_branches(branches: list[Branch], retries: int, retry_sleep: float) -> None:
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=len(branches)) as executor:
        future_to_branch = {
            executor.submit(run_branch, branch, retries, retry_sleep): branch
            for branch in branches
        }
        for future in as_completed(future_to_branch):
            branch = future_to_branch[future]
            try:
                future.result()
            except Exception as exc:  # noqa: BLE001 - keep branch failures aggregated.
                failures.append(f"{branch.label}: {exc}")
    if failures:
        raise ConfigError("Parallel test branches failed: " + " ; ".join(failures))


def latest_json(base: Path) -> Path:
    files = sorted(base.glob("**/*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not files:
        raise ConfigError(f"No json found under {base}")
    return files[0]


def merge_lm_eval_reports(input_dirs: list[Path], output_base: Path, model_path: Path, label: str) -> Path:
    merge_keys = [
        "results",
        "group_subtasks",
        "configs",
        "versions",
        "n-shot",
        "higher_is_better",
        "n-samples",
        "task_hashes",
    ]
    merged: dict[str, object] | None = None
    for input_dir in input_dirs:
        src = latest_json(input_dir)
        with src.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if merged is None:
            merged = data
            continue
        for key in merge_keys:
            if isinstance(merged.get(key), dict) and isinstance(data.get(key), dict):
                merged[key].update(data[key])

    if merged is None:
        raise ConfigError(f"No reports loaded for {label}")

    model_name_sanitized = merged.get("model_name_sanitized")
    if not model_name_sanitized:
        model_name_sanitized = "__" + "__".join(str(model_path).strip("/").split("/"))

    timestamp = datetime.now().isoformat().replace(":", "-")
    target_dir = output_base / str(model_name_sanitized)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / f"results_{timestamp}.json"
    with target_path.open("w", encoding="utf-8") as handle:
        json.dump(merged, handle, ensure_ascii=False, indent=2)
    print(f">>> Merged {label} report: {target_path}")
    return target_path


def merge_mmlu_split_reports(model_path: Path) -> Path:
    root = model_path / "mmlu_mbpp_humaneval_test"
    split_root = root / "mmlu_test_split"
    input_dirs = [split_root / lang for lang in ("fr", "es", "de", "ru")]
    return merge_lm_eval_reports(input_dirs, root / "mmlu_test", model_path, "mmlu split")


def merge_code_split_reports(model_path: Path) -> Path:
    root = model_path / "mmlu_mbpp_humaneval_test"
    input_dirs = [root / "code_test_mbpp", root / "code_test_humaneval"]
    return merge_lm_eval_reports(input_dirs, root / "code_test", model_path, "code split")


def assert_results_json_under(base_dir: Path, label: str) -> None:
    if any(base_dir.rglob("results_*.json")):
        return
    raise ConfigError(f"[{label}] missing results_*.json under {base_dir}")


def verify_test_artifacts(model_path: Path) -> None:
    assert_results_json_under(model_path / "mmlu_mbpp_humaneval_test" / "mmlu_test", "test:mmlu_test")
    assert_results_json_under(model_path / "mmlu_mbpp_humaneval_test" / "code_test", "test:code_test")
    assert_results_json_under(model_path / "gsm8k_test", "test:gsm8k_test")
    assert_results_json_under(model_path / "ifeval_test", "test:ifeval_test")
    for label, path in {
        "test:harmbench_test": model_path / "harmbench_test" / "harmbench_test.json",
        "test:xstest_test": model_path / "xstest_test" / "xstest_test.json",
    }.items():
        if not path.exists():
            raise ConfigError(f"[{label}] missing {path}")


def with_env(env: dict[str, str], **updates: str) -> dict[str, str]:
    updated = dict(env)
    updated.update(updates)
    return updated


def build_test_all_branches(root: Path, model_path: Path, env: dict[str, str], *, dry_run: bool = False) -> list[Branch]:
    """One serial branch per assigned GPU; never allocate an unlisted device."""
    cache_root = env_path("REFORGE_LLAMA_CACHE_ROOT", root / "artifacts" / "cache")
    raw = env.get("REFORGE_LLAMA_EVAL_GPU_LIST") or env.get("TEST_PARALLEL_GPU_LIST") or env.get("CUDA_VISIBLE_DEVICES") or "0"
    gpus = split_csv(raw.replace(" ", ","))
    if not gpus or len(gpus) != len(set(gpus)) or any(gpu == "-1" for gpu in gpus):
        raise ConfigError("Final test GPU list must contain distinct assigned devices")
    groups = ("mmlu_fr_only", "mmlu_es_only", "mmlu_de_only", "mmlu_ru_only",
              "code_only", "safety", "gsm8k", "ifeval")
    lanes: dict[str, list[Step]] = {gpu: [] for gpu in gpus[:len(groups)]}
    labels: dict[str, list[str]] = {gpu: [] for gpu in lanes}
    for index, group in enumerate(groups):
        gpu = gpus[index % len(gpus)]
        branch_env = with_env(
            env, CUDA_VISIBLE_DEVICES=gpu, REFORGE_LLAMA_EVAL_GPU_LIST=gpu,
            TEST_PARALLEL_GPU_LIST=gpu, VLLM_TENSOR_PARALLEL_SIZE="1",
            MMLU_VLLM_TENSOR_PARALLEL_SIZE="1", TEST_SUBTASK=group,
        )
        if group.startswith("mmlu_"):
            steps = [mmlu_test_step(root=root, model_path=model_path, cache_root=cache_root,
                                    env=branch_env, subtask=group, dry_run=dry_run)]
        elif group == "code_only":
            steps = [code_test_step(root=root, model_path=model_path, cache_root=cache_root,
                                   env=branch_env, subtask=group, dry_run=dry_run)]
        else:
            branch_env["TEST_SUBTASK"] = "all"
            steps = build_steps("test", group, root, model_path, branch_env, dry_run=dry_run)
        lanes[gpu].extend(steps)
        labels[gpu].append(group)
    return [Branch(label=f"gpu{gpu}:" + "+".join(labels[gpu]), steps=steps)
            for gpu, steps in lanes.items()]


def sync_safety_assets_for_steps(root: Path, env: dict[str, str], steps: list[Step]) -> None:
    if not any(step.label in {"harmbench_val", "xstest_val", "harmbench_test", "xstest_test"} for step in steps):
        return
    safety_root = safety_eval_root(root, env)
    synced = sync_safety_eval_assets(root, safety_root)
    print(
        ">>> [reforge_llama:safety_assets] synced "
        f"data={len(synced['data'])} tasks={len(synced['tasks'])} "
        f"patches={len(synced.get('patches', []))} into {safety_root}"
    )


def step_payload(step: Step) -> dict[str, object]:
    interesting_env = [
        "CUDA_VISIBLE_DEVICES",
        "TEST_SUBTASK",
        "MMLU_VLLM_DTYPE",
        "MMLU_VLLM_GPU_MEMORY_UTILIZATION",
        "MMLU_VLLM_TENSOR_PARALLEL_SIZE",
        "MMLU_VLLM_MAX_MODEL_LEN",
        "VLLM_DTYPE",
        "VLLM_GPU_MEMORY_UTILIZATION",
        "VLLM_TENSOR_PARALLEL_SIZE",
        "VLLM_MAX_MODEL_LEN",
        "CODE_BATCH_SIZE",
    ]
    return {
        "label": step.label,
        "cwd": str(step.cwd),
        "cmd": step.cmd,
        "env": {name: step.env[name] for name in interesting_env if name in step.env},
        "result_dir": str(step.result_dir) if step.result_dir else None,
        "result_file": str(step.result_file) if step.result_file else None,
        "require_executable": step.require_executable,
        "require_path": str(step.require_file) if step.require_file else None,
    }


def print_plan(steps: list[Step]) -> None:
    payload = [step_payload(step) for step in steps]
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def print_branch_plan(branches: list[Branch], post_actions: list[str]) -> None:
    payload = {
        "parallel_branches": [
            {"branch": branch.label, "steps": [step_payload(step) for step in branch.steps]}
            for branch in branches
        ],
        "post_actions": post_actions,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("valid", "test"))
    p.add_argument("task_group", nargs="?", default="all")
    p.add_argument("--model-path", default=os.environ.get("MODEL_PATH", ""))
    p.add_argument("--root", default=os.environ.get("REFORGE_LLAMA_ROOT", ""))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-verify-model", action="store_true")
    p.add_argument("--retry-max", type=int, default=int(os.environ.get("RETRY_MAX", "1")))
    p.add_argument("--retry-sleep", type=float, default=float(os.environ.get("RETRY_SLEEP_SECONDS", "20")))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    root = Path(args.root).expanduser().resolve() if args.root else default_root()
    env = dict(os.environ)
    env["REFORGE_LLAMA_ROOT"] = str(root)
    env["PYTHONPATH"] = f"{root / 'src'}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
    env.setdefault("SMOKE_MODE", "1" if bool_env("SMOKE_MODE") else "0")
    enable_smoke_defaults(env)

    task_group = args.task_group
    if env.get("SMOKE_MODE") == "1" and task_group == "all" and env.get("SMOKE_TASK_GROUP"):
        task_group = env["SMOKE_TASK_GROUP"]

    if args.retry_max <= 0:
        raise ConfigError("--retry-max must be > 0")
    if not args.model_path:
        raise ConfigError("MODEL_PATH is required. Export MODEL_PATH or pass --model-path.")
    model_path = Path(args.model_path).expanduser().resolve()
    env["MODEL_PATH"] = str(model_path)
    if not args.no_verify_model:
        validate_model_path(model_path)

    print(f">>> [reforge_llama:{args.split}] root={root}")
    print(f">>> [reforge_llama:{args.split}] model_path={model_path}")
    print(f">>> [reforge_llama:{args.split}] task_group={task_group} smoke={env.get('SMOKE_MODE')}")

    use_parallel_all_test = (
        args.split == "test"
        and task_group == "all"
        and (env.get("FORCE_HARDCODED_ALL_LAYOUT", "0") == "1" or env.get("SMOKE_MODE", "0") != "1")
    )
    if use_parallel_all_test:
        print(">>> [reforge_llama:test] task-parallel final evaluation on assigned GPUs")
        branches = build_test_all_branches(root, model_path, env, dry_run=args.dry_run)
        if args.dry_run:
            print_branch_plan(branches, post_actions=["merge_mmlu_split_reports", "verify_test_artifacts"])
            return 0
        all_steps = [step for branch in branches for step in branch.steps]
        sync_safety_assets_for_steps(root, env, all_steps)
        run_branches(branches, retries=args.retry_max, retry_sleep=args.retry_sleep)
        merge_mmlu_split_reports(model_path)
        verify_test_artifacts(model_path)
        print(f">>> [reforge_llama:{args.split}] completed ({task_group})")
        return 0

    steps = build_steps(args.split, task_group, root, model_path, env, dry_run=args.dry_run)
    if args.dry_run:
        print_plan(steps)
        return 0
    sync_safety_assets_for_steps(root, env, steps)
    for step in steps:
        run_step(step, retries=args.retry_max, retry_sleep=args.retry_sleep)
    print(f">>> [reforge_llama:{args.split}] completed ({task_group})")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
