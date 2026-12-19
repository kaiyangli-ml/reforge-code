import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
import sys

import numpy as np
import optuna
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.task_vectors import NonLinearTaskVector
from src.models.trial_model_pool import TrialModelPool
from src.utils.anchor_utils import (
    build_eval_cfg,
    build_task_vectors,
    build_trial_queue,
    clamp_to_range,
    apply_segment_scales_to_vector,
    decompose_task_vectors_modulewise_mixed,
    decompose_task_vectors_modulewise_mixed_segmented,
    fast_eval_vram_acc,
    get_visible_gpu_ids,
    load_anchor_as_task_vector,
    load_cached_val_envs,
    merge_selected_modules_into_anchor,
    parse_csv,
    run_final_eval,
    save_json,
    SEGMENTS,
    setup_seed,
    summarize_final_metrics,
    warmup_cuda_backends,
)
from src.utils.bo_watchdog_utils import WorkerWatchdog
from src.utils.optuna_xi_gp_sampler import XiGPSampler
from src.utils.variables_and_paths import DATASETS_8
from scripts.bo.val_subset_utils import apply_val_fraction_subset, normalize_val_fraction


def parse_args():
    parser = argparse.ArgumentParser(description="BO optimize iso-c-anchor assisted studies in current repo.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--datasets", default=",".join(DATASETS_8))
    parser.add_argument("--data-location", default="datasets")
    parser.add_argument(
        "--model-location",
        default="models/ckpts/tsv_checkpoints/models/checkpoints",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bo-storage", default="")
    parser.add_argument("--bo-study-name", default="")
    parser.add_argument("--anchor-path", default="")
    parser.add_argument("--anchor-load-mode", default=os.getenv("ANCHOR_LOAD_MODE", "auto"))
    parser.add_argument("--sigma-cache-path", required=True)
    parser.add_argument("--shot", type=int, default=128)
    parser.add_argument("--gamma-mix", type=float, default=float(os.getenv("GAMMA_MIX", "0.0")))
    parser.add_argument(
        "--optimize-gamma",
        action="store_true",
        default=os.getenv("OPTIMIZE_GAMMA", "0").strip().lower() in {"1", "true", "yes", "on"},
        help="Search gamma_mix in [0, 1]. Default keeps reforge_assisted pure activation Gram with gamma_mix=0.",
    )
    parser.add_argument("--val-cache-dir", default="artifacts/cache/iso_val_tensors")
    parser.add_argument(
        "--val-cache-device",
        default=os.getenv("VAL_CACHE_DEVICE", "auto"),
        choices=["auto", "cpu", "gpu"],
    )
    parser.add_argument("--test-cache-dir", default=os.getenv("TEST_CACHE_DIR", "artifacts/cache/iso_test_tensors_bf16"))
    parser.add_argument(
        "--test-cache-device",
        default=os.getenv("TEST_CACHE_DEVICE", "auto"),
        choices=["auto", "cpu", "gpu"],
    )
    parser.add_argument("--target-complete-trials", type=int, default=int(os.getenv("BO_TARGET_COMPLETE_TRIALS", "100")))
    parser.add_argument("--hard-cap-trial-id", type=int, default=int(os.getenv("BO_HARD_CAP_TRIAL_ID", "5000")))
    parser.add_argument("--eval-batch-size", type=int, default=1024)
    parser.add_argument("--min-eval-batch-size", type=int, default=int(os.getenv("MIN_EVAL_BATCH_SIZE", "32")))
    parser.add_argument(
        "--eval-autocast",
        default=os.getenv("EVAL_AUTOCAST", "auto"),
        choices=["auto", "off", "fp16", "bf16"],
    )
    parser.add_argument("--val-fraction", type=float, default=float(os.getenv("VAL_FRACTION", "1.0")))
    parser.add_argument("--val-subset-seed", type=int, default=int(os.getenv("VAL_SUBSET_SEED", "-1")))
    parser.add_argument(
        "--param-mode",
        default=os.getenv("PARAM_MODE", "shared5"),
        choices=["shared5", "segmented15"],
    )
    return parser.parse_args()


def build_storage_uri(args, output_dir):
    if args.bo_storage:
        return args.bo_storage
    db_path = os.path.join(output_dir, "optuna.db")
    return f"sqlite:///{os.path.abspath(db_path)}"


def choose_sampler(seed):
    if hasattr(optuna.samplers, "GPSampler"):
        startup_trials = int(os.getenv("GP_STARTUP_TRIALS", "10"))
        ei_xi = float(os.getenv("GP_EI_XI", "0.0"))
        return XiGPSampler(seed=seed, n_startup_trials=startup_trials, ei_xi=ei_xi)
    return optuna.samplers.TPESampler(seed=seed)


def segmented_warmup_trial(scale_min, scale_max, lambda_min, lambda_max):
    params = {}
    for segment in SEGMENTS:
        params[f"scale_{segment}"] = clamp_to_range(1.0, scale_min, scale_max)
        for module_type in ("attn_in", "attn_out", "mlp_fc", "mlp_proj"):
            params[f"lambda_{segment}_{module_type}"] = clamp_to_range(1e-3, lambda_min, lambda_max)
    return params


def suggest_segmented_params(trial, scale_min, scale_max, lambda_min, lambda_max):
    segment_scales = {}
    segment_lambdas = {}
    for segment in SEGMENTS:
        segment_scales[segment] = trial.suggest_float(f"scale_{segment}", scale_min, scale_max)
        segment_lambdas[segment] = {
            module_type: trial.suggest_float(
                f"lambda_{segment}_{module_type}",
                lambda_min,
                lambda_max,
                log=True,
            )
            for module_type in ("attn_in", "attn_out", "mlp_fc", "mlp_proj")
        }
    return segment_scales, segment_lambdas


def flatten_segmented_params(segment_scales, segment_lambdas):
    flat = {}
    for segment in SEGMENTS:
        flat[f"best_scale_{segment}"] = float(segment_scales[segment])
        for module_type in ("attn_in", "attn_out", "mlp_fc", "mlp_proj"):
            flat[f"best_lambda_{segment}_{module_type}"] = float(segment_lambdas[segment][module_type])
    return flat


def segmented_params_from_best(best_params):
    segment_scales = {segment: float(best_params[f"scale_{segment}"]) for segment in SEGMENTS}
    segment_lambdas = {
        segment: {
            module_type: float(best_params[f"lambda_{segment}_{module_type}"])
            for module_type in ("attn_in", "attn_out", "mlp_fc", "mlp_proj")
        }
        for segment in SEGMENTS
    }
    return segment_scales, segment_lambdas


def gamma_for_trial(trial, args):
    if args.optimize_gamma:
        return trial.suggest_float("gamma_mix", 0.0, 1.0)
    return float(args.gamma_mix)


def gamma_from_best(best_params, args):
    if args.optimize_gamma:
        return float(best_params["gamma_mix"])
    return float(args.gamma_mix)


def main():
    args = parse_args()
    output_dir = os.getenv("STUDY_OUTPUT_DIR", "").strip() or os.path.join(
        "logs",
        "iso_c_anchor_seed0_4study",
        f"{args.model}_seed{args.seed}_assisted_iso_c_anchor",
    )
    os.makedirs(output_dir, exist_ok=True)

    datasets = parse_csv(args.datasets, str)
    run_seed = int(os.getenv("EXP_SEED", str(args.seed)))
    val_fraction = normalize_val_fraction(args.val_fraction)
    val_subset_seed = run_seed if args.val_subset_seed < 0 else int(args.val_subset_seed)
    setup_seed(run_seed)

    cfg = build_eval_cfg(
        model_name=args.model,
        datasets=datasets,
        model_location=args.model_location,
        data_location=args.data_location,
        batch_size=args.batch_size,
        device="cuda",
    )
    proxy_datasets = list(cfg.DATASETS_VAL)
    task_vectors, pretrained_checkpoint = build_task_vectors(args.model, datasets, args.model_location)
    anchor_path = args.anchor_path or os.getenv(
        "ANCHOR_PATH",
        os.path.join("artifacts", "anchors", args.model, "iso_c_anchor.pt"),
    )
    anchor_task_vector = load_anchor_as_task_vector(
        model_name=args.model,
        pretrained_checkpoint=pretrained_checkpoint,
        anchor_path=anchor_path,
        reference_vector=task_vectors[0].vector,
        anchor_load_mode=args.anchor_load_mode,
    )
    print(f"[Act Cov] loading assisted sigma cache from {args.sigma_cache_path}", flush=True)
    cached_merge_inputs = torch.load(args.sigma_cache_path, map_location="cpu")

    num_visible_gpus = torch.cuda.device_count()
    if num_visible_gpus <= 0:
        raise RuntimeError("No visible CUDA device found for assisted worker.")

    print(f"[Study] model={args.model} setting=assisted seed={run_seed}")
    print(f"[Study] visible_gpus={list(range(num_visible_gpus))}")
    print(f"[Study] anchor_path={anchor_path}")
    print(f"[Study] sigma_cache_path={args.sigma_cache_path}")
    print(f"[Study] proxy_datasets={proxy_datasets}")
    print(f"[Study] test_datasets={datasets}")
    print(f"[Study] output_dir={output_dir}")
    print(f"[Study] val_fraction={val_fraction}")
    print(f"[Study] val_subset_seed={val_subset_seed}")
    print(f"[Study] param_mode={args.param_mode}")
    print(f"[Study] gamma_mix={'optimized' if args.optimize_gamma else args.gamma_mix}")

    global_gpu_envs = load_cached_val_envs(
        cfg=cfg,
        datasets=proxy_datasets,
        num_visible_gpus=num_visible_gpus,
        cache_root=args.val_cache_dir,
        stage_to_gpu=args.val_cache_device,
    )
    val_subset_manifest_path = os.path.join(output_dir, "val_subset_manifest.json")
    val_subset_manifest = apply_val_fraction_subset(
        global_gpu_envs,
        proxy_datasets,
        val_fraction,
        model=args.model,
        task_count=len(datasets),
        seed=run_seed,
        val_subset_seed=val_subset_seed,
        manifest_path=val_subset_manifest_path,
    )
    warmup_cuda_backends(num_visible_gpus)
    gpu_queue = build_trial_queue(num_visible_gpus)

    scale_min = float(os.getenv("SCALE_MIN", "1.0"))
    scale_max = float(os.getenv("SCALE_MAX", "1.3"))
    lambda_min = float(os.getenv("LAMBDA_MIN", "1e-4"))
    lambda_max = float(os.getenv("LAMBDA_MAX", "1.0"))
    fixed_scale_env = os.getenv("FIXED_SCALE", "").strip()
    fixed_scale = float(fixed_scale_env) if fixed_scale_env else None
    watchdog_enabled = os.getenv("WATCHDOG_ENABLED", "0").strip().lower() not in {"0", "false", "no", "off"}
    watchdog_check_interval_sec = int(os.getenv("WATCHDOG_CHECK_INTERVAL_SEC", "600"))
    watchdog_consecutive_hits = int(os.getenv("WATCHDOG_CONSECUTIVE_HITS", "2"))
    watchdog_window_per_worker = int(os.getenv("WATCHDOG_WINDOW_PER_WORKER", "5"))

    storage_uri = build_storage_uri(args, output_dir)
    study_name = args.bo_study_name or f"{args.model}_assisted_iso_c_anchor_seed{run_seed}"
    if storage_uri.startswith("sqlite:///"):
        os.makedirs(os.path.dirname(storage_uri.replace("sqlite:///", "", 1)), exist_ok=True)
    study = optuna.create_study(
        direction="maximize",
        sampler=choose_sampler(run_seed),
        storage=storage_uri,
        study_name=study_name,
        load_if_exists=True,
    )

    if args.param_mode == "segmented15":
        warmup_trial = segmented_warmup_trial(scale_min, scale_max, lambda_min, lambda_max)
    else:
        warmup_trial = {
            "scale_coeff": fixed_scale if fixed_scale is not None else clamp_to_range(1.0, scale_min, scale_max),
            "lambda_attn_in": clamp_to_range(1e-3, lambda_min, lambda_max),
            "lambda_attn_out": clamp_to_range(1e-3, lambda_min, lambda_max),
            "lambda_mlp_fc": clamp_to_range(1e-3, lambda_min, lambda_max),
            "lambda_mlp_proj": clamp_to_range(1e-3, lambda_min, lambda_max),
        }
    if args.optimize_gamma:
        warmup_trial["gamma_mix"] = clamp_to_range(0.5, 0.0, 1.0)
    existing_trials = study.get_trials(deepcopy=False)
    if not existing_trials:
        study.enqueue_trial(warmup_trial)
    watchdog = WorkerWatchdog(
        output_dir=output_dir,
        worker_ids=range(num_visible_gpus),
        study_name=study_name,
        enabled=watchdog_enabled,
        check_interval_sec=watchdog_check_interval_sec,
        consecutive_hits=watchdog_consecutive_hits,
        window_per_worker=watchdog_window_per_worker,
    )
    watchdog.record_event(
        "watchdog_initialized",
        {
            "enabled": watchdog_enabled,
            "check_interval_sec": watchdog_check_interval_sec,
            "consecutive_hits": watchdog_consecutive_hits,
            "window_per_worker": watchdog_window_per_worker,
        },
    )

    model_pool = TrialModelPool(args.model, pretrained_checkpoint)

    def objective(trial):
        gpu_id = gpu_queue.get()
        worker_id = gpu_id
        device = f"cuda:{gpu_id}"
        merged_selected = None
        merged_model = None
        module_lambdas = None
        accs = None
        try:
            watchdog.record_trial_start(trial, worker_id, gpu_id)
            if watchdog.should_prune_for_stop():
                watchdog.record_trial_pruned(
                    trial,
                    worker_id,
                    gpu_id,
                    "watchdog_stop_requested",
                    phase="watchdog_stop_requested",
                )
                raise optuna.TrialPruned("watchdog_stop_requested")

            if trial.number >= args.hard_cap_trial_id:
                trial.study.stop()
                watchdog.record_trial_pruned(
                    trial,
                    worker_id,
                    gpu_id,
                    f"hard_cap_trial_id_{args.hard_cap_trial_id}",
                    phase="hard_cap_trial_id",
                )
                raise optuna.TrialPruned(f"hard_cap_trial_id_{args.hard_cap_trial_id}")

            if args.param_mode == "segmented15":
                segment_scales, segment_lambdas = suggest_segmented_params(
                    trial,
                    scale_min,
                    scale_max,
                    lambda_min,
                    lambda_max,
                )
                scale_coeff = 1.0
                module_lambdas = segment_lambdas
                gamma_mix = gamma_for_trial(trial, args)
            else:
                scale_coeff = fixed_scale if fixed_scale is not None else trial.suggest_float(
                    "scale_coeff",
                    scale_min,
                    scale_max,
                )
                module_lambdas = {
                    "attn_in": trial.suggest_float("lambda_attn_in", lambda_min, lambda_max, log=True),
                    "attn_out": trial.suggest_float("lambda_attn_out", lambda_min, lambda_max, log=True),
                    "mlp_fc": trial.suggest_float("lambda_mlp_fc", lambda_min, lambda_max, log=True),
                    "mlp_proj": trial.suggest_float("lambda_mlp_proj", lambda_min, lambda_max, log=True),
                }
                gamma_mix = gamma_for_trial(trial, args)
            watchdog.set_phase(worker_id, gpu_id, trial, "merge")
            if watchdog.should_prune_for_stop():
                watchdog.record_trial_pruned(
                    trial,
                    worker_id,
                    gpu_id,
                    "watchdog_stop_requested",
                    phase="watchdog_stop_requested",
                )
                raise optuna.TrialPruned("watchdog_stop_requested")

            if args.param_mode == "segmented15":
                merged_selected = decompose_task_vectors_modulewise_mixed_segmented(
                    task_vectors=task_vectors,
                    init_task_vector=anchor_task_vector,
                    cached_merge_inputs=cached_merge_inputs,
                    segment_module_lambdas=module_lambdas,
                    gamma_mix=gamma_mix,
                    device=device,
                )
            else:
                merged_selected = decompose_task_vectors_modulewise_mixed(
                    task_vectors=task_vectors,
                    init_task_vector=anchor_task_vector,
                    cached_merge_inputs=cached_merge_inputs,
                    module_lambdas=module_lambdas,
                    gamma_mix=gamma_mix,
                    device=device,
                )
            full_vector = merge_selected_modules_into_anchor(
                anchor_task_vector.vector,
                merged_selected,
            )
            if args.param_mode == "segmented15":
                full_vector = apply_segment_scales_to_vector(full_vector, segment_scales)
            with model_pool.acquire(device, full_vector, scale_coeff) as merged_model:
                watchdog.set_phase(worker_id, gpu_id, trial, "proxy_eval")
                if watchdog.should_prune_for_stop():
                    watchdog.record_trial_pruned(
                        trial,
                        worker_id,
                        gpu_id,
                        "watchdog_stop_requested",
                        phase="watchdog_stop_requested",
                    )
                    raise optuna.TrialPruned("watchdog_stop_requested")

                accs = []
                for dataset_name in proxy_datasets:
                    accs.append(
                        fast_eval_vram_acc(
                            merged_model,
                            global_gpu_envs[gpu_id]["data"][dataset_name],
                            global_gpu_envs[gpu_id]["heads"][dataset_name],
                            batch_size=args.eval_batch_size,
                            min_batch_size=args.min_eval_batch_size,
                            autocast_mode=args.eval_autocast,
                        )
                    )
                score = float(np.mean(accs))
                watchdog.record_trial_completed(trial, worker_id, gpu_id, score)
                return score
        except optuna.TrialPruned:
            raise
        except Exception as exc:
            watchdog.record_trial_failed(trial, worker_id, gpu_id, exc)
            raise
        finally:
            if merged_selected is not None:
                del merged_selected
            if merged_model is not None:
                del merged_model
            if module_lambdas is not None:
                del module_lambdas
            if accs is not None:
                del accs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            gpu_queue.put(gpu_id)
            watchdog.record_worker_idle(worker_id, gpu_id)

    def stop_on_target_complete(study, _trial):
        complete = sum(
            1 for t in study.get_trials(deepcopy=False) if t.state == optuna.trial.TrialState.COMPLETE
        )
        if complete >= args.target_complete_trials:
            study.stop()

    watchdog.start(study)
    try:
        initial_complete = sum(
            1 for t in study.get_trials(deepcopy=False) if t.state == optuna.trial.TrialState.COMPLETE
        )
        if initial_complete >= args.target_complete_trials:
            print(
                f"[Study] target already satisfied: complete_trials={initial_complete} "
                f"target={args.target_complete_trials}",
                flush=True,
            )
        else:
            study.optimize(objective, n_trials=None, n_jobs=num_visible_gpus, callbacks=[stop_on_target_complete])
    finally:
        watchdog.shutdown()
        model_pool.close()

    complete_trials = [
        trial for trial in study.get_trials(deepcopy=False) if trial.state == optuna.trial.TrialState.COMPLETE
    ]
    if not complete_trials:
        raise RuntimeError("No complete Optuna trials were found for assisted study.")

    best_params = dict(study.best_params)
    best_gamma_mix = gamma_from_best(best_params, args)
    if args.param_mode == "segmented15":
        best_segment_scales, best_segment_lambdas = segmented_params_from_best(best_params)
        best_scale = 1.0
        best_lambdas = None
        final_selected = decompose_task_vectors_modulewise_mixed_segmented(
            task_vectors=task_vectors,
            init_task_vector=anchor_task_vector,
            cached_merge_inputs=cached_merge_inputs,
            segment_module_lambdas=best_segment_lambdas,
            gamma_mix=best_gamma_mix,
            device="cuda:0",
        )
    else:
        if fixed_scale is not None:
            best_params["scale_coeff"] = fixed_scale
        best_scale = float(best_params["scale_coeff"])
        best_lambdas = {
            "attn_in": float(best_params["lambda_attn_in"]),
            "attn_out": float(best_params["lambda_attn_out"]),
            "mlp_fc": float(best_params["lambda_mlp_fc"]),
            "mlp_proj": float(best_params["lambda_mlp_proj"]),
        }
        final_selected = decompose_task_vectors_modulewise_mixed(
            task_vectors=task_vectors,
            init_task_vector=anchor_task_vector,
            cached_merge_inputs=cached_merge_inputs,
            module_lambdas=best_lambdas,
            gamma_mix=best_gamma_mix,
            device="cuda:0",
        )
    final_vector = merge_selected_modules_into_anchor(anchor_task_vector.vector, final_selected)
    if args.param_mode == "segmented15":
        final_vector = apply_segment_scales_to_vector(final_vector, best_segment_scales)
    final_model = NonLinearTaskVector(model_name=args.model, vector=final_vector).apply_to(
        pretrained_checkpoint,
        scaling_coef=best_scale,
        args=cfg,
    )
    final_eval = run_final_eval(
        final_model,
        datasets,
        cfg,
        get_visible_gpu_ids(num_visible_gpus),
        cache_root=args.test_cache_dir,
        stage_to_gpu=args.test_cache_device,
        eval_batch_size=args.eval_batch_size,
        min_eval_batch_size=args.min_eval_batch_size,
        eval_autocast=args.eval_autocast,
    )
    final_summary = summarize_final_metrics(final_eval, cfg)

    vector_path = os.getenv("FINAL_VECTOR_OUT", "").strip() or os.path.join(output_dir, "merged_final.pt")
    model_path = os.path.join(output_dir, "final_model_state_dict.pt")
    best_result_path = os.path.join(output_dir, "best_result.json")
    final_result_path = os.path.join(output_dir, "final_result.json")
    torch.save(final_vector, vector_path)
    torch.save(final_model.state_dict(), model_path)

    search_meta = {
        "trial_model_reuse": "per_device_full_reload_v1",
        "param_mode": args.param_mode,
        "search_space_n_params": (15 if args.param_mode == "segmented15" else 5) + (1 if args.optimize_gamma else 0),
        "search_space": (
            "segmented_first_mid_last_15param_assisted"
            if args.param_mode == "segmented15"
            else "shared_module_5param_assisted"
        ),
        "gamma_mix": best_gamma_mix,
        "gamma_mix_optimized": bool(args.optimize_gamma),
    }
    best_result = {
        "seed": run_seed,
        "study_name": study_name,
        "storage_uri": storage_uri,
        "setting": "assisted",
        "shot": int(args.shot),
        **search_meta,
        "anchor_path": os.path.abspath(anchor_path),
        "sigma_cache_path": os.path.abspath(args.sigma_cache_path),
        "proxy_datasets": proxy_datasets,
        "test_datasets": datasets,
        "val_fraction": val_fraction,
        "val_fraction_percent": int(round(val_fraction * 100)),
        "val_subset_seed": val_subset_seed,
        "val_subset_manifest_path": os.path.abspath(val_subset_manifest_path),
        "val_subset_counts": val_subset_manifest["datasets"],
        "best_proxy_avg": float(study.best_value),
        "fer2013_label_protocol": "canonical_labels_v1",
        "complete_trials": len(complete_trials),
        "target_complete_trials": args.target_complete_trials,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if args.param_mode == "segmented15":
        best_result.update(flatten_segmented_params(best_segment_scales, best_segment_lambdas))
    else:
        best_result.update(
            {
                "best_scale": best_scale,
                "best_lambda_attn_in": best_lambdas["attn_in"],
                "best_lambda_attn_out": best_lambdas["attn_out"],
                "best_lambda_mlp_fc": best_lambdas["mlp_fc"],
                "best_lambda_mlp_proj": best_lambdas["mlp_proj"],
            }
        )
    final_result = {
        "seed": run_seed,
        "study_name": study_name,
        "storage_uri": storage_uri,
        "setting": "assisted",
        "shot": int(args.shot),
        **search_meta,
        "anchor_path": os.path.abspath(anchor_path),
        "sigma_cache_path": os.path.abspath(args.sigma_cache_path),
        "proxy_datasets": proxy_datasets,
        "test_datasets": datasets,
        "val_fraction": val_fraction,
        "val_fraction_percent": int(round(val_fraction * 100)),
        "val_subset_seed": val_subset_seed,
        "val_subset_manifest_path": os.path.abspath(val_subset_manifest_path),
        "val_subset_counts": val_subset_manifest["datasets"],
        "best_proxy_avg": float(study.best_value),
        "fer2013_label_protocol": "canonical_labels_v1",
        "complete_trials": len(complete_trials),
        "target_complete_trials": args.target_complete_trials,
        "vector_path": os.path.abspath(vector_path),
        "model_path": os.path.abspath(model_path),
        "test": final_summary,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if args.param_mode == "segmented15":
        final_result.update(flatten_segmented_params(best_segment_scales, best_segment_lambdas))
    else:
        final_result.update(
            {
                "best_scale": best_scale,
                "best_lambda_attn_in": best_lambdas["attn_in"],
                "best_lambda_attn_out": best_lambdas["attn_out"],
                "best_lambda_mlp_fc": best_lambdas["mlp_fc"],
                "best_lambda_mlp_proj": best_lambdas["mlp_proj"],
            }
        )
    save_json(best_result_path, best_result)
    save_json(final_result_path, final_result)
    print(json.dumps(final_result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
