"""Argument helpers for public REFORGE BO entrypoints."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def add_common_bo_args(parser: argparse.ArgumentParser, *, default_study_name: str) -> None:
    parser.add_argument("--config", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--model-key", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--model", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--suite", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--setting", type=str, choices=["reforge_free", "reforge_assisted"], default="", help=argparse.SUPPRESS)
    parser.add_argument("--method", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--target-trials", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--data-root", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--asset-root", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--output-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--cache-root", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--gpu-list", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--anchor-load-mode", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--gpu-id", type=str, default="")
    parser.add_argument("--cuda-init-retries", type=int, default=3)
    parser.add_argument("--cuda-init-retry-sleep", type=float, default=5.0)
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--max-global-trials", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--study-name", type=str, default=default_study_name)
    parser.add_argument("--storage-url", type=str, default="")
    parser.add_argument("--load-if-exists", action="store_true")
    parser.add_argument("--reset-study-if-exists", dest="reset_study_if_exists", action="store_true")
    parser.add_argument("--no-reset-study-if-exists", dest="reset_study_if_exists", action="store_false")
    parser.set_defaults(reset_study_if_exists=True)
    parser.add_argument("--stream-valid-output", action="store_true")
    parser.add_argument("--base-model", type=str, default="meta-llama/Llama-3.2-3B")
    parser.add_argument("--task-names", type=str, default="coding-safety-multilingual")
    parser.add_argument("--anchor-model-path", type=str, default="")
    parser.add_argument("--cache-dtype", type=str, default="fp32", choices=["fp32", "bf16"])
    parser.add_argument("--cache-disk-path", type=Path, default=None)
    parser.add_argument("--startup-min-host-mem-gb", type=float, default=200.0)
    parser.add_argument("--startup-mem-check-interval-sec", type=float, default=30.0)
    parser.add_argument("--startup-lock-file", type=Path, default=None)
    parser.add_argument("--disable-startup-lock", action="store_true")
    parser.add_argument("--coarse-scaling-min", type=float, default=0.8)
    parser.add_argument("--coarse-scaling-max", type=float, default=1.5)
    parser.add_argument("--coarse-lamda-attn-in-min", type=float, default=1e-5)
    parser.add_argument("--coarse-lamda-attn-in-max", type=float, default=10.0)
    parser.add_argument("--coarse-lamda-attn-out-min", type=float, default=1e-5)
    parser.add_argument("--coarse-lamda-attn-out-max", type=float, default=10.0)
    parser.add_argument("--coarse-lamda-mlp-fc-min", type=float, default=1e-5)
    parser.add_argument("--coarse-lamda-mlp-fc-max", type=float, default=10.0)
    parser.add_argument("--coarse-lamda-mlp-proj-min", type=float, default=1e-5)
    parser.add_argument("--coarse-lamda-mlp-proj-max", type=float, default=10.0)
    parser.add_argument("--coarse-scaling-back-min", type=float, default=None)
    parser.add_argument("--coarse-scaling-back-max", type=float, default=None)
    parser.add_argument("--coarse-scaling-mid-min", type=float, default=None)
    parser.add_argument("--coarse-scaling-mid-max", type=float, default=None)
    parser.add_argument("--coarse-lamda-attn-in-back-min", type=float, default=None)
    parser.add_argument("--coarse-lamda-attn-in-back-max", type=float, default=None)
    parser.add_argument("--coarse-lamda-attn-in-mid-min", type=float, default=None)
    parser.add_argument("--coarse-lamda-attn-in-mid-max", type=float, default=None)
    parser.add_argument("--coarse-lamda-attn-out-back-min", type=float, default=None)
    parser.add_argument("--coarse-lamda-attn-out-back-max", type=float, default=None)
    parser.add_argument("--coarse-lamda-attn-out-mid-min", type=float, default=None)
    parser.add_argument("--coarse-lamda-attn-out-mid-max", type=float, default=None)
    parser.add_argument("--coarse-lamda-mlp-fc-back-min", type=float, default=None)
    parser.add_argument("--coarse-lamda-mlp-fc-back-max", type=float, default=None)
    parser.add_argument("--coarse-lamda-mlp-fc-mid-min", type=float, default=None)
    parser.add_argument("--coarse-lamda-mlp-fc-mid-max", type=float, default=None)
    parser.add_argument("--coarse-lamda-mlp-proj-back-min", type=float, default=None)
    parser.add_argument("--coarse-lamda-mlp-proj-back-max", type=float, default=None)
    parser.add_argument("--coarse-lamda-mlp-proj-mid-min", type=float, default=None)
    parser.add_argument("--coarse-lamda-mlp-proj-mid-max", type=float, default=None)
    parser.add_argument(
        "--lambda-structure",
        type=str,
        default="layerwise",
        choices=["layerwise", "shared", "split10", "split15"],
    )
    parser.add_argument("--split-layer-index", type=int, default=None)
    parser.add_argument("--split-layer-index-mid", type=int, default=None)
    parser.add_argument("--enable-soft-penalty", dest="enable_soft_penalty", action="store_true")
    parser.add_argument("--disable-soft-penalty", dest="enable_soft_penalty", action="store_false")
    parser.set_defaults(enable_soft_penalty=False)
    parser.add_argument("--penalty-mmlu-floor", type=float, default=0.460)
    parser.add_argument("--penalty-code-floor", type=float, default=0.450)
    parser.add_argument("--penalty-weight", type=float, default=1.0)
    parser.add_argument("--trial-save-path", type=Path, default=None)
    parser.add_argument("--final-save-path", type=Path, default=None)
    parser.add_argument("--keep-all-trial-models", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--trials-log-jsonl", type=Path, default=None)
    parser.add_argument("--trial-metrics-jsonl", type=Path, default=None)
    parser.add_argument("--run-test-after-complete", action="store_true")
    parser.add_argument("--final-test-output-json", type=Path, default=None)
    parser.add_argument("--final-test-metrics-jsonl", type=Path, default=None)
    parser.add_argument("--verbose-every-n-keys", type=int, default=20)
    parser.add_argument("--optuna-n-jobs", type=int, default=1)
    parser.add_argument("--allow-unsafe-parallel-optuna", action="store_true")
    parser.add_argument("--final-test-gpu-list", type=str, default="")
    parser.add_argument("--final-test-wait-running-poll-sec", type=float, default=15.0)
    parser.add_argument("--final-test-wait-running-timeout-sec", type=float, default=86400.0)
    parser.add_argument("--final-test-post-quiet-sleep-sec", type=float, default=30.0)
    parser.add_argument("--final-test-skip-wait-for-running", action="store_true")


def add_assisted_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gram-dir", type=Path, default=None)
    parser.add_argument("--gram-shot", "--shot", type=int, default=128)
    parser.add_argument("--auto-prepare-grams", dest="auto_prepare_grams", action="store_true")
    parser.add_argument("--no-auto-prepare-grams", dest="auto_prepare_grams", action="store_false")
    parser.set_defaults(auto_prepare_grams=True)
    parser.add_argument("--force-prepare-grams", action="store_true")
    parser.add_argument("--gram-prepare-device", default="auto")
    parser.add_argument("--gram-prepare-num-threads", type=int, default=0)
    parser.add_argument("--gram-prepare-max-seq-length", type=int, default=0)
    parser.add_argument("--gram-prepare-dataset-num-proc", type=int, default=0)
    parser.add_argument("--gram-prepare-batch-size", type=int, default=0)
    parser.add_argument("--assisted-cache-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--gamma", type=float, default=0.0)
    parser.add_argument("--optimize-gamma", dest="optimize_gamma", action="store_true")
    parser.add_argument("--no-optimize-gamma", dest="optimize_gamma", action="store_false")
    parser.set_defaults(optimize_gamma=False)
    parser.add_argument("--gamma-min", type=float, default=0.0)
    parser.add_argument("--gamma-max", type=float, default=1.0)


def parse_configured_args(parser: argparse.ArgumentParser, argv=None):
    """Explicit CLI > YAML > parser defaults, without silently ignoring config."""
    probe, _ = parser.parse_known_args(argv)
    if probe.config is not None:
        import yaml
        with probe.config.open() as handle:
            config = yaml.safe_load(handle) or {}
        search = config.get("search", {})
        defaults = {}
        for key in ("coarse_scaling_min", "coarse_scaling_max", "lambda_structure"):
            if key in search:
                defaults[key] = search[key]
        for suffix in ("min", "max"):
            value = search.get(f"coarse_lambda_{suffix}")
            if value is not None:
                for group in ("attn_in", "attn_out", "mlp_fc", "mlp_proj"):
                    defaults[f"coarse_lamda_{group}_{suffix}"] = float(value)
        if "target_complete_trials" in search:
            defaults["target_trials"] = int(search["target_complete_trials"])
        if hasattr(probe, "gram_shot"):
            assisted = config.get("assisted", {})
            defaults["gram_shot"] = int(assisted.get("shot", probe.gram_shot))
            defaults["gamma"] = float(assisted.get("gamma", 0.0))
            defaults["optimize_gamma"] = bool(assisted.get("optimize_gamma", False))
        parser.set_defaults(**defaults)
    return parser.parse_args(argv)


def common_kwargs(ns: argparse.Namespace) -> dict[str, Any]:
    keys = [
        "model_key",
        "suite",
        "gpu_id",
        "cuda_init_retries",
        "cuda_init_retry_sleep",
        "n_trials",
        "max_global_trials",
        "seed",
        "study_name",
        "storage_url",
        "load_if_exists",
        "reset_study_if_exists",
        "stream_valid_output",
        "base_model",
        "task_names",
        "anchor_model_path",
        "cache_dtype",
        "cache_disk_path",
        "startup_min_host_mem_gb",
        "startup_mem_check_interval_sec",
        "startup_lock_file",
        "disable_startup_lock",
        "coarse_scaling_min",
        "coarse_scaling_max",
        "coarse_lamda_attn_in_min",
        "coarse_lamda_attn_in_max",
        "coarse_lamda_attn_out_min",
        "coarse_lamda_attn_out_max",
        "coarse_lamda_mlp_fc_min",
        "coarse_lamda_mlp_fc_max",
        "coarse_lamda_mlp_proj_min",
        "coarse_lamda_mlp_proj_max",
        "coarse_scaling_back_min",
        "coarse_scaling_back_max",
        "coarse_scaling_mid_min",
        "coarse_scaling_mid_max",
        "coarse_lamda_attn_in_back_min",
        "coarse_lamda_attn_in_back_max",
        "coarse_lamda_attn_in_mid_min",
        "coarse_lamda_attn_in_mid_max",
        "coarse_lamda_attn_out_back_min",
        "coarse_lamda_attn_out_back_max",
        "coarse_lamda_attn_out_mid_min",
        "coarse_lamda_attn_out_mid_max",
        "coarse_lamda_mlp_fc_back_min",
        "coarse_lamda_mlp_fc_back_max",
        "coarse_lamda_mlp_fc_mid_min",
        "coarse_lamda_mlp_fc_mid_max",
        "coarse_lamda_mlp_proj_back_min",
        "coarse_lamda_mlp_proj_back_max",
        "coarse_lamda_mlp_proj_mid_min",
        "coarse_lamda_mlp_proj_mid_max",
        "lambda_structure",
        "split_layer_index",
        "split_layer_index_mid",
        "enable_soft_penalty",
        "penalty_mmlu_floor",
        "penalty_code_floor",
        "penalty_weight",
        "trial_save_path",
        "final_save_path",
        "keep_all_trial_models",
        "output_json",
        "trials_log_jsonl",
        "trial_metrics_jsonl",
        "run_test_after_complete",
        "final_test_output_json",
        "final_test_metrics_jsonl",
        "verbose_every_n_keys",
        "optuna_n_jobs",
        "allow_unsafe_parallel_optuna",
        "final_test_gpu_list",
        "final_test_wait_running_poll_sec",
        "final_test_wait_running_timeout_sec",
        "final_test_post_quiet_sleep_sec",
        "final_test_skip_wait_for_running",
    ]
    out = {key: getattr(ns, key) for key in keys}
    if not str(out.get("suite") or "").strip():
        out["suite"] = "5tasks"

    if getattr(ns, "target_trials", None) is not None:
        target = max(0, int(ns.target_trials))
        out["n_trials"] = target
        out["max_global_trials"] = target
    if getattr(ns, "smoke", False) and out["n_trials"] > 1:
        out["n_trials"] = 1
        out["max_global_trials"] = 1

    gpu_list = str(getattr(ns, "gpu_list", "") or "").strip()
    if gpu_list:
        first_gpu = [part.strip() for part in gpu_list.split(",") if part.strip()]
        if first_gpu and not str(out.get("gpu_id") or "").strip():
            out["gpu_id"] = first_gpu[0]
        if not out["final_test_gpu_list"]:
            out["final_test_gpu_list"] = gpu_list
    if not str(out.get("gpu_id") or "").strip():
        out["gpu_id"] = "0"

    output_dir = getattr(ns, "output_dir", None)
    if output_dir is not None:
        output_dir = Path(output_dir)
        out["output_json"] = out["output_json"] or output_dir / "best_val_summary.json"
        out["trials_log_jsonl"] = out["trials_log_jsonl"] or output_dir / "trials.jsonl"
        out["trial_metrics_jsonl"] = out["trial_metrics_jsonl"] or output_dir / "trial_metrics.jsonl"
        out["final_test_output_json"] = out["final_test_output_json"] or output_dir / "best_test_summary.json"
        out["final_test_metrics_jsonl"] = out["final_test_metrics_jsonl"] or output_dir / "best_test_metrics.jsonl"
        out["trial_save_path"] = out["trial_save_path"] or output_dir / "trial_models"
        out["final_save_path"] = out["final_save_path"] or output_dir / "best_models"

    cache_root = getattr(ns, "cache_root", None)
    if cache_root is not None:
        cache_root = Path(cache_root)
        out["cache_disk_path"] = out["cache_disk_path"] or cache_root / "tensor_cache.pt"
        out["startup_lock_file"] = out["startup_lock_file"] or cache_root / "startup.lock"

    return out
