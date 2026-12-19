"""Public REFORGE-free BO entrypoint."""

from __future__ import annotations

import argparse

from reforge_llama.bo.cli import add_common_bo_args, common_kwargs, parse_configured_args
from reforge_llama.bo.core import optimizer
from reforge_llama.bo.core.objective import build_objective


def parse_cli() -> optimizer.REFORGEFreeConfig:
    parser = argparse.ArgumentParser(description="REFORGE-free Bayesian optimization for Llama model merging.")
    add_common_bo_args(parser, default_study_name="bo_reforge_free_shared")
    ns = parse_configured_args(parser)
    if not (ns.anchor_model_path or "").strip():
        parser.error("--anchor-model-path is required")
    return optimizer.REFORGEFreeConfig(**common_kwargs(ns))


def main() -> None:
    cfg = parse_cli()
    optimizer.validate_common_config(cfg)
    host_mem_start_gb = optimizer.get_host_mem_available_gb()
    rt = optimizer.bootstrap_runtime_free(cfg)
    study = optimizer.create_study(cfg)
    trial_logs: list[dict] = []
    best_so_far: dict = {"score": float("-inf"), "path": None}
    objective = build_objective(cfg, rt, study, trial_logs, best_so_far)
    optimizer.run_optimization_loop(study, objective, cfg)
    optimizer.persist_outputs(study, cfg, trial_logs, rt, host_mem_start_gb=host_mem_start_gb)


if __name__ == "__main__":
    main()
