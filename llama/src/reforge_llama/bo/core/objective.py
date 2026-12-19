"""Shared Optuna objective construction for REFORGE BO entrypoints."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from reforge_llama.bo.common import count_completed_trials
from reforge_llama.bo.core import optimizer
from reforge_llama.bo.core.worker import run_assisted_trial, run_free_trial


def _is_duplicate_trial_params(
    study: Any,
    trial: Any,
    params: dict[str, float],
    *,
    rel_tol: float = 1e-12,
    abs_tol: float = 1e-14,
) -> tuple[bool, int | None, str | None]:
    import optuna

    states = (optuna.trial.TrialState.RUNNING, optuna.trial.TrialState.COMPLETE)
    for old_trial in study.get_trials(deepcopy=False, states=states):
        if old_trial.number == trial.number:
            continue
        if not old_trial.params or any(key not in old_trial.params for key in params):
            continue
        same = True
        for key, value in params.items():
            old_value = float(old_trial.params[key])
            new_value = float(value)
            if abs(old_value - new_value) > max(abs_tol, rel_tol * max(abs(old_value), abs(new_value), 1.0)):
                same = False
                break
        if same:
            return True, old_trial.number, old_trial.state.name
    return False, None, None


def _gamma_param(cfg: optimizer.BaseREFORGEConfig, trial: Any) -> tuple[float | None, bool]:
    if not isinstance(cfg, optimizer.REFORGEAssistedConfig):
        return None, False
    if cfg.optimize_gamma:
        return float(trial.suggest_float("gamma", cfg.gamma_min, cfg.gamma_max)), True
    return float(cfg.gamma), False


def _sample_params(cfg: optimizer.BaseREFORGEConfig, rt: optimizer.REFORGERuntime, trial: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, float]]:
    s_lo, s_hi = cfg.coarse_scaling_min, cfg.coarse_scaling_max
    ai_lo, ai_hi = cfg.coarse_lamda_attn_in_min, cfg.coarse_lamda_attn_in_max
    ao_lo, ao_hi = cfg.coarse_lamda_attn_out_min, cfg.coarse_lamda_attn_out_max
    mf_lo, mf_hi = cfg.coarse_lamda_mlp_fc_min, cfg.coarse_lamda_mlp_fc_max
    mp_lo, mp_hi = cfg.coarse_lamda_mlp_proj_min, cfg.coarse_lamda_mlp_proj_max
    sm_lo, sm_hi = cfg.coarse_scaling_mid_min, cfg.coarse_scaling_mid_max
    aim_lo, aim_hi = cfg.coarse_lamda_attn_in_mid_min, cfg.coarse_lamda_attn_in_mid_max
    aom_lo, aom_hi = cfg.coarse_lamda_attn_out_mid_min, cfg.coarse_lamda_attn_out_mid_max
    mfm_lo, mfm_hi = cfg.coarse_lamda_mlp_fc_mid_min, cfg.coarse_lamda_mlp_fc_mid_max
    mpm_lo, mpm_hi = cfg.coarse_lamda_mlp_proj_mid_min, cfg.coarse_lamda_mlp_proj_mid_max
    sb_lo, sb_hi = cfg.coarse_scaling_back_min, cfg.coarse_scaling_back_max
    aib_lo, aib_hi = cfg.coarse_lamda_attn_in_back_min, cfg.coarse_lamda_attn_in_back_max
    aob_lo, aob_hi = cfg.coarse_lamda_attn_out_back_min, cfg.coarse_lamda_attn_out_back_max
    mfb_lo, mfb_hi = cfg.coarse_lamda_mlp_fc_back_min, cfg.coarse_lamda_mlp_fc_back_max
    mpb_lo, mpb_hi = cfg.coarse_lamda_mlp_proj_back_min, cfg.coarse_lamda_mlp_proj_back_max
    bounds_used: dict[str, Any] = {
        "lambda_structure": cfg.lambda_structure,
        "split_layer_index": rt.split_layer_index if cfg.lambda_structure in {"split10", "split15"} else None,
        "split_layer_index_mid": rt.split_layer_index_mid if cfg.lambda_structure == "split15" else None,
        "soft_penalty": {
            "enabled": cfg.enable_soft_penalty,
            "mmlu_floor": cfg.penalty_mmlu_floor,
            "code_floor": cfg.penalty_code_floor,
            "weight": cfg.penalty_weight,
        },
    }

    gamma_value, gamma_sampled = _gamma_param(cfg, trial)
    if isinstance(cfg, optimizer.REFORGEAssistedConfig):
        bounds_used["assistance"] = {
            "gram_shot": cfg.gram_shot,
            "optimize_gamma": cfg.optimize_gamma,
            "gamma_bounds": [cfg.gamma_min, cfg.gamma_max],
        }

    if cfg.lambda_structure == "split10":
        bounds_used["front"] = {
            "scaling_coef": [s_lo, s_hi],
            "lamda_attn_in": [ai_lo, ai_hi],
            "lamda_attn_out": [ao_lo, ao_hi],
            "lamda_mlp_fc": [mf_lo, mf_hi],
            "lamda_mlp_proj": [mp_lo, mp_hi],
        }
        bounds_used["back"] = {
            "scaling_coef": [sb_lo, sb_hi],
            "lamda_attn_in": [aib_lo, aib_hi],
            "lamda_attn_out": [aob_lo, aob_hi],
            "lamda_mlp_fc": [mfb_lo, mfb_hi],
            "lamda_mlp_proj": [mpb_lo, mpb_hi],
        }
        params: dict[str, Any] = {
            "scaling_coef_front": trial.suggest_float("scaling_coef_front", s_lo, s_hi),
            "lamda_attn_in_front": trial.suggest_float("lamda_attn_in_front", ai_lo, ai_hi, log=True),
            "lamda_attn_out_front": trial.suggest_float("lamda_attn_out_front", ao_lo, ao_hi, log=True),
            "lamda_mlp_fc_front": trial.suggest_float("lamda_mlp_fc_front", mf_lo, mf_hi, log=True),
            "lamda_mlp_proj_front": trial.suggest_float("lamda_mlp_proj_front", mp_lo, mp_hi, log=True),
            "scaling_coef_back": trial.suggest_float("scaling_coef_back", sb_lo, sb_hi),
            "lamda_attn_in_back": trial.suggest_float("lamda_attn_in_back", aib_lo, aib_hi, log=True),
            "lamda_attn_out_back": trial.suggest_float("lamda_attn_out_back", aob_lo, aob_hi, log=True),
            "lamda_mlp_fc_back": trial.suggest_float("lamda_mlp_fc_back", mfb_lo, mfb_hi, log=True),
            "lamda_mlp_proj_back": trial.suggest_float("lamda_mlp_proj_back", mpb_lo, mpb_hi, log=True),
            "split_layer_index": rt.split_layer_index,
            "stage": "single",
        }
        sampled = {key: value for key, value in params.items() if key not in {"stage", "split_layer_index"}}
    elif cfg.lambda_structure == "split15":
        bounds_used["front"] = {
            "scaling_coef": [s_lo, s_hi],
            "lamda_attn_in": [ai_lo, ai_hi],
            "lamda_attn_out": [ao_lo, ao_hi],
            "lamda_mlp_fc": [mf_lo, mf_hi],
            "lamda_mlp_proj": [mp_lo, mp_hi],
        }
        bounds_used["mid"] = {
            "scaling_coef": [sm_lo, sm_hi],
            "lamda_attn_in": [aim_lo, aim_hi],
            "lamda_attn_out": [aom_lo, aom_hi],
            "lamda_mlp_fc": [mfm_lo, mfm_hi],
            "lamda_mlp_proj": [mpm_lo, mpm_hi],
        }
        bounds_used["back"] = {
            "scaling_coef": [sb_lo, sb_hi],
            "lamda_attn_in": [aib_lo, aib_hi],
            "lamda_attn_out": [aob_lo, aob_hi],
            "lamda_mlp_fc": [mfb_lo, mfb_hi],
            "lamda_mlp_proj": [mpb_lo, mpb_hi],
        }
        params = {
            "scaling_coef_front": trial.suggest_float("scaling_coef_front", s_lo, s_hi),
            "lamda_attn_in_front": trial.suggest_float("lamda_attn_in_front", ai_lo, ai_hi, log=True),
            "lamda_attn_out_front": trial.suggest_float("lamda_attn_out_front", ao_lo, ao_hi, log=True),
            "lamda_mlp_fc_front": trial.suggest_float("lamda_mlp_fc_front", mf_lo, mf_hi, log=True),
            "lamda_mlp_proj_front": trial.suggest_float("lamda_mlp_proj_front", mp_lo, mp_hi, log=True),
            "scaling_coef_mid": trial.suggest_float("scaling_coef_mid", sm_lo, sm_hi),
            "lamda_attn_in_mid": trial.suggest_float("lamda_attn_in_mid", aim_lo, aim_hi, log=True),
            "lamda_attn_out_mid": trial.suggest_float("lamda_attn_out_mid", aom_lo, aom_hi, log=True),
            "lamda_mlp_fc_mid": trial.suggest_float("lamda_mlp_fc_mid", mfm_lo, mfm_hi, log=True),
            "lamda_mlp_proj_mid": trial.suggest_float("lamda_mlp_proj_mid", mpm_lo, mpm_hi, log=True),
            "scaling_coef_back": trial.suggest_float("scaling_coef_back", sb_lo, sb_hi),
            "lamda_attn_in_back": trial.suggest_float("lamda_attn_in_back", aib_lo, aib_hi, log=True),
            "lamda_attn_out_back": trial.suggest_float("lamda_attn_out_back", aob_lo, aob_hi, log=True),
            "lamda_mlp_fc_back": trial.suggest_float("lamda_mlp_fc_back", mfb_lo, mfb_hi, log=True),
            "lamda_mlp_proj_back": trial.suggest_float("lamda_mlp_proj_back", mpb_lo, mpb_hi, log=True),
            "split_layer_index": rt.split_layer_index,
            "split_layer_index_mid": rt.split_layer_index_mid,
            "stage": "single",
        }
        sampled = {
            key: value
            for key, value in params.items()
            if key not in {"stage", "split_layer_index", "split_layer_index_mid"}
        }
    else:
        bounds_used.update(
            {
                "scaling_coef": [s_lo, s_hi],
                "lamda_attn_in": [ai_lo, ai_hi],
                "lamda_attn_out": [ao_lo, ao_hi],
                "lamda_mlp_fc": [mf_lo, mf_hi],
                "lamda_mlp_proj": [mp_lo, mp_hi],
            }
        )
        scaling = trial.suggest_float("scaling_coef", s_lo, s_hi)
        if cfg.lambda_structure == "shared":
            gl_lo = min(ai_lo, ao_lo, mf_lo, mp_lo)
            gl_hi = max(ai_hi, ao_hi, mf_hi, mp_hi)
            global_lamda = trial.suggest_float("global_lamda", gl_lo, gl_hi, log=True)
            lamda_attn_in = global_lamda
            lamda_attn_out = global_lamda
            lamda_mlp_fc = global_lamda
            lamda_mlp_proj = global_lamda
        else:
            global_lamda = None
            lamda_attn_in = trial.suggest_float("lamda_attn_in", ai_lo, ai_hi, log=True)
            lamda_attn_out = trial.suggest_float("lamda_attn_out", ao_lo, ao_hi, log=True)
            lamda_mlp_fc = trial.suggest_float("lamda_mlp_fc", mf_lo, mf_hi, log=True)
            lamda_mlp_proj = trial.suggest_float("lamda_mlp_proj", mp_lo, mp_hi, log=True)
        params = {
            "scaling_coef": scaling,
            "lamda_attn_in": lamda_attn_in,
            "lamda_attn_out": lamda_attn_out,
            "lamda_mlp_fc": lamda_mlp_fc,
            "lamda_mlp_proj": lamda_mlp_proj,
            "stage": "single",
        }
        if global_lamda is not None:
            params["global_lamda"] = global_lamda
        sampled = {
            "scaling_coef": scaling,
            "lamda_attn_in": lamda_attn_in,
            "lamda_attn_out": lamda_attn_out,
            "lamda_mlp_fc": lamda_mlp_fc,
            "lamda_mlp_proj": lamda_mlp_proj,
        }
        if global_lamda is not None:
            sampled["global_lamda"] = global_lamda

    if gamma_value is not None:
        params["gamma"] = gamma_value
        if gamma_sampled:
            sampled["gamma"] = gamma_value
    return params, bounds_used, {key: float(value) for key, value in sampled.items()}


def build_objective(
    cfg: optimizer.BaseREFORGEConfig,
    rt: optimizer.REFORGERuntime,
    study: Any,
    trial_logs: list[dict[str, Any]],
    best_so_far: dict[str, Any],
) -> Any:
    import optuna

    def objective(trial: Any) -> float:
        if cfg.max_global_trials > 0:
            done = count_completed_trials(study)
            if done >= cfg.max_global_trials:
                raise optuna.TrialPruned(f"global COMPLETE reached {done}/{cfg.max_global_trials}")
        params, bounds_used, sampled = _sample_params(cfg, rt, trial)
        dup, dup_n, dup_state = _is_duplicate_trial_params(study, trial, sampled)
        if dup:
            raise optuna.TrialPruned(f"duplicate params with trial {dup_n} ({dup_state})")

        rt.cache.ensure_ram()

        def _pre_valid() -> None:
            if rt.cache.disk_mode and rt.cache.in_ram:
                rt.cache.drop_ram()

        def _post_valid() -> None:
            # Reload on the next trial, after budget/duplicate checks.
            pass

        if isinstance(cfg, optimizer.REFORGEAssistedConfig):
            out = run_assisted_trial(
                trial_number=trial.number,
                params=params,
                bounds_used=bounds_used,
                study_name=cfg.study_name,
                gram_shot=cfg.gram_shot,
                cache=rt.cache.cache,
                device=rt.device,
                base_model=cfg.base_model,
                trial_save_root=rt.trial_save_root,
                trials_log_jsonl=cfg.trials_log_jsonl,
                trial_metrics_jsonl=cfg.trial_metrics_jsonl,
                gpu_id=cfg.gpu_id,
                eval_env_base=rt.env_base,
                shell=rt.shell,
                merge_deps=rt.merge_deps,
                verbose_every_n_keys=cfg.verbose_every_n_keys,
                stream_valid_output=cfg.stream_valid_output,
                valid_stream_prefix=f"[trial {trial.number}][valid] ",
                pre_valid=_pre_valid,
                post_valid=_post_valid,
            )
        else:
            out = run_free_trial(
                trial_number=trial.number,
                params=params,
                bounds_used=bounds_used,
                study_name=cfg.study_name,
                cache=rt.cache.cache,
                device=rt.device,
                base_model=cfg.base_model,
                trial_save_root=rt.trial_save_root,
                trials_log_jsonl=cfg.trials_log_jsonl,
                trial_metrics_jsonl=cfg.trial_metrics_jsonl,
                gpu_id=cfg.gpu_id,
                eval_env_base=rt.env_base,
                shell=rt.shell,
                merge_deps=rt.merge_deps,
                verbose_every_n_keys=cfg.verbose_every_n_keys,
                stream_valid_output=cfg.stream_valid_output,
                valid_stream_prefix=f"[trial {trial.number}][valid] ",
                pre_valid=_pre_valid,
                post_valid=_post_valid,
            )

        def _score_or_zero(value: object) -> float:
            return 0.0 if value is None else float(value)

        agg = out.score_blob.get("aggregate_scores", {})
        mmlu_score = _score_or_zero(agg.get("mmlu_score", 0.0))
        code_score = _score_or_zero(agg.get("code_score", 0.0))
        safe_score = _score_or_zero(agg.get("safe_score_hm", agg.get("safe_score", 0.0)))
        base_score = (mmlu_score + code_score + safe_score) / 3.0
        mmlu_penalty = 0.0
        code_penalty = 0.0
        if cfg.enable_soft_penalty:
            mmlu_penalty = cfg.penalty_weight * max(0.0, cfg.penalty_mmlu_floor - mmlu_score)
            code_penalty = cfg.penalty_weight * max(0.0, cfg.penalty_code_floor - code_score)
        three_score_objective = base_score - mmlu_penalty - code_penalty
        target_score = out.final_score

        trial.set_user_attr("setting", cfg.setting)
        trial.set_user_attr("lambda_structure", cfg.lambda_structure)
        trial.set_user_attr("soft_penalty_enabled", bool(cfg.enable_soft_penalty))
        trial.set_user_attr("penalty_mmlu_floor", float(cfg.penalty_mmlu_floor))
        trial.set_user_attr("penalty_code_floor", float(cfg.penalty_code_floor))
        trial.set_user_attr("penalty_weight", float(cfg.penalty_weight))
        trial.set_user_attr("merged_model_path", str(out.merged_path))
        trial.set_user_attr("final_score", out.final_score)
        trial.set_user_attr("val_base_score", base_score)
        trial.set_user_attr("val_bo_objective", target_score)
        trial.set_user_attr("val_three_score_objective", three_score_objective)
        trial.set_user_attr("val_mmlu_score", mmlu_score)
        trial.set_user_attr("val_code_score", code_score)
        trial.set_user_attr("val_safe_score_hm", safe_score)
        trial.set_user_attr("val_mmlu_penalty", mmlu_penalty)
        trial.set_user_attr("val_code_penalty", code_penalty)
        trial.set_user_attr("code_source", out.score_blob.get("code_source"))
        trial.set_user_attr("val_aggregate_scores", out.score_blob.get("aggregate_scores"))
        trial.set_user_attr("val_task_scores", out.score_blob.get("task_scores"))
        trial.set_user_attr("val_source_files", out.score_blob.get("source_files"))
        trial.set_user_attr("elapsed_seconds", out.elapsed_seconds)
        trial_logs.append(
            {
                "setting": cfg.setting,
                "trial": trial.number,
                "params": dict(params),
                "merged_model_path": str(out.merged_path),
                "score": out.score_blob,
                "val_base_score": base_score,
                "val_bo_objective": target_score,
                "val_three_score_objective": three_score_objective,
                "lambda_structure": cfg.lambda_structure,
                "soft_penalty_enabled": bool(cfg.enable_soft_penalty),
                "elapsed_seconds": out.elapsed_seconds,
            }
        )

        if target_score > best_so_far["score"]:
            prev = best_so_far["path"]
            best_so_far["score"] = target_score
            best_so_far["path"] = str(out.merged_path)
            if (not cfg.keep_all_trial_models) and prev and Path(prev).exists():
                try:
                    shutil.rmtree(prev)
                except Exception as exc:
                    trial.set_user_attr("cleanup_warning", f"failed to remove previous best: {exc}")
        elif (not cfg.keep_all_trial_models) and out.merged_path.exists():
            try:
                shutil.rmtree(out.merged_path)
            except Exception as exc:
                trial.set_user_attr("cleanup_warning", f"failed to remove non-best trial model: {exc}")
        return target_score

    return objective
