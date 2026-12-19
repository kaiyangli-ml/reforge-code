"""Public REFORGE-assisted BO entrypoint."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

from reforge_llama.bo import paths
from reforge_llama.bo.cli import add_assisted_args, add_common_bo_args, common_kwargs, parse_configured_args
from reforge_llama.bo.core import optimizer
from reforge_llama.bo.core.objective import build_objective
from reforge_llama.setup.common import MODEL_REPOS
from reforge_llama.setup.prepare_assisted_grams import missing_paths, parse_task_names


def _infer_model_key(base_model: str) -> str:
    base = (base_model or "").rstrip("/")
    base_name = base.split("/")[-1].lower()
    for model_key, repo_id in MODEL_REPOS.items():
        repo = repo_id.rstrip("/")
        if base == repo or base_name == repo.split("/")[-1].lower():
            return model_key
    return ""


def _ensure_assisted_activation_grams(cfg: optimizer.REFORGEAssistedConfig) -> None:
    assert cfg.gram_dir is not None
    tasks = parse_task_names(cfg.task_names)
    shots = [cfg.gram_shot]
    missing = missing_paths(cfg.gram_dir, tasks, shots)
    if not missing and not cfg.force_prepare_grams:
        print(f"[assisted] activation Gram files already present: {cfg.gram_dir}", flush=True)
        return
    if not cfg.auto_prepare_grams:
        preview = "\n".join(f"  - {path}" for path in missing[:10])
        raise RuntimeError(
            "[assisted] missing activation Gram files and auto_prepare_grams=0:\n"
            f"{preview}\n"
            "rerun with --auto-prepare-grams or prepare them with "
            "python -m reforge_llama.setup.prepare_assisted_grams."
        )
    if not cfg.model_key:
        raise RuntimeError("--model-key is required to auto-prepare assisted activation Grams")

    cmd = [
        sys.executable,
        "-m",
        "reforge_llama.setup.prepare_assisted_grams",
        "--model-key",
        cfg.model_key,
        "--suite",
        cfg.suite,
        "--seed",
        str(cfg.seed),
        "--base-model",
        cfg.base_model,
        "--task-names",
        cfg.task_names,
        "--shot",
        str(cfg.gram_shot),
        "--output-dir",
        str(cfg.gram_dir),
        "--device",
        cfg.gram_prepare_device,
        "--num-threads",
        str(cfg.gram_prepare_num_threads),
        "--max-seq-length",
        str(cfg.gram_prepare_max_seq_length),
        "--dataset-num-proc",
        str(cfg.gram_prepare_dataset_num_proc),
        "--batch-size",
        str(cfg.gram_prepare_batch_size),
    ]
    if cfg.force_prepare_grams:
        cmd.append("--force")
    print(f"[assisted] preparing missing activation Grams under {cfg.gram_dir}", flush=True)
    env = paths.prepend_pythonpath(dict(os.environ))
    subprocess.run(cmd, check=True, cwd=str(paths.llama_root()), env=env)

    missing = missing_paths(cfg.gram_dir, tasks, shots)
    if missing:
        preview = "\n".join(f"  - {path}" for path in missing[:10])
        raise RuntimeError(f"[assisted] activation Gram preparation left missing files:\n{preview}")


def parse_cli() -> optimizer.REFORGEAssistedConfig:
    parser = argparse.ArgumentParser(description="REFORGE-assisted Bayesian optimization for Llama model merging.")
    add_common_bo_args(parser, default_study_name="bo_reforge_assisted_shared")
    add_assisted_args(parser)
    ns = parse_configured_args(parser)
    if not (ns.anchor_model_path or "").strip():
        parser.error("--anchor-model-path is required")
    kwargs = common_kwargs(ns)
    kwargs.update(
        {
            "gram_dir": ns.gram_dir,
            "gram_shot": ns.gram_shot,
            "auto_prepare_grams": ns.auto_prepare_grams,
            "force_prepare_grams": ns.force_prepare_grams,
            "gram_prepare_device": ns.gram_prepare_device,
            "gram_prepare_num_threads": ns.gram_prepare_num_threads,
            "gram_prepare_max_seq_length": ns.gram_prepare_max_seq_length,
            "gram_prepare_dataset_num_proc": ns.gram_prepare_dataset_num_proc,
            "gram_prepare_batch_size": ns.gram_prepare_batch_size,
            "gamma": ns.gamma,
            "optimize_gamma": ns.optimize_gamma,
            "gamma_min": ns.gamma_min,
            "gamma_max": ns.gamma_max,
        }
    )
    if not kwargs["model_key"]:
        kwargs["model_key"] = _infer_model_key(kwargs["base_model"])
    return optimizer.REFORGEAssistedConfig(**kwargs)


def main() -> None:
    cfg = parse_cli()
    optimizer.validate_assisted_config(cfg)
    _ensure_assisted_activation_grams(cfg)
    host_mem_start_gb = optimizer.get_host_mem_available_gb()
    rt = optimizer.bootstrap_runtime_assisted(cfg)
    study = optimizer.create_study(cfg)
    trial_logs: list[dict] = []
    best_so_far: dict = {"score": float("-inf"), "path": None}
    objective = build_objective(cfg, rt, study, trial_logs, best_so_far)
    optimizer.run_optimization_loop(study, objective, cfg)
    optimizer.persist_outputs(study, cfg, trial_logs, rt, host_mem_start_gb=host_mem_start_gb)


if __name__ == "__main__":
    main()
