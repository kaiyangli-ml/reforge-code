"""Trial workers for REFORGE free and assisted BO flows."""

from __future__ import annotations

import gc
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from reforge_llama.bo.common import append_jsonl_locked
from reforge_llama.bo.eval.shell_runner import EvalShellRunner


@dataclass(frozen=True)
class MergeDeps:
    get_module_group: Callable[[str], str]
    make_trial_model_path: Callable[[Path, int, dict[str, Any]], Path]


@dataclass(frozen=True)
class RunTrialResult:
    merged_path: Path
    final_score: float
    score_blob: dict[str, Any]
    elapsed_seconds: float
    jsonl_record: dict[str, Any]


def _build_lamdas(params: Mapping[str, Any]) -> dict[str, float]:
    if "lamda_attn_in_mid" in params:
        return {
            "front_attn_in": float(params["lamda_attn_in_front"]),
            "front_attn_out": float(params["lamda_attn_out_front"]),
            "front_mlp_fc": float(params["lamda_mlp_fc_front"]),
            "front_mlp_proj": float(params["lamda_mlp_proj_front"]),
            "front_other": float(params["lamda_mlp_fc_front"]),
            "mid_attn_in": float(params["lamda_attn_in_mid"]),
            "mid_attn_out": float(params["lamda_attn_out_mid"]),
            "mid_mlp_fc": float(params["lamda_mlp_fc_mid"]),
            "mid_mlp_proj": float(params["lamda_mlp_proj_mid"]),
            "mid_other": float(params["lamda_mlp_fc_mid"]),
            "back_attn_in": float(params["lamda_attn_in_back"]),
            "back_attn_out": float(params["lamda_attn_out_back"]),
            "back_mlp_fc": float(params["lamda_mlp_fc_back"]),
            "back_mlp_proj": float(params["lamda_mlp_proj_back"]),
            "back_other": float(params["lamda_mlp_fc_back"]),
            "other": float(params["lamda_mlp_fc_front"]),
        }
    if "lamda_attn_in_front" in params or "lamda_attn_in_back" in params:
        return {
            "front_attn_in": float(params["lamda_attn_in_front"]),
            "front_attn_out": float(params["lamda_attn_out_front"]),
            "front_mlp_fc": float(params["lamda_mlp_fc_front"]),
            "front_mlp_proj": float(params["lamda_mlp_proj_front"]),
            "front_other": float(params["lamda_mlp_fc_front"]),
            "back_attn_in": float(params["lamda_attn_in_back"]),
            "back_attn_out": float(params["lamda_attn_out_back"]),
            "back_mlp_fc": float(params["lamda_mlp_fc_back"]),
            "back_mlp_proj": float(params["lamda_mlp_proj_back"]),
            "back_other": float(params["lamda_mlp_fc_back"]),
            "other": float(params["lamda_mlp_fc_front"]),
        }
    return {
        "attn_in": float(params["lamda_attn_in"]),
        "attn_out": float(params["lamda_attn_out"]),
        "mlp_fc": float(params["lamda_mlp_fc"]),
        "mlp_proj": float(params["lamda_mlp_proj"]),
        "other": float(params["lamda_mlp_fc"]),
    }


def _scaling_for_group(params: Mapping[str, Any], group: str) -> float:
    if "scaling_coef_mid" in params:
        if group.startswith("back_"):
            return float(params["scaling_coef_back"])
        if group.startswith("mid_"):
            return float(params["scaling_coef_mid"])
        return float(params["scaling_coef_front"])
    if "scaling_coef_front" in params or "scaling_coef_back" in params:
        if group.startswith("back_"):
            return float(params["scaling_coef_back"])
        return float(params["scaling_coef_front"])
    return float(params["scaling_coef"])


def _save_merged_model(
    *,
    trial_number: int,
    params: dict[str, Any],
    cache: dict[str, Any],
    device: str,
    base_model: str,
    trial_save_root: Path,
    merge_deps: MergeDeps,
    solve_one_key: Callable[[str, float], Any],
    verbose_every_n_keys: int,
) -> Path:
    import torch
    from transformers import AutoModelForCausalLM

    lamdas = _build_lamdas(params)
    merged_path = merge_deps.make_trial_model_path(trial_save_root, trial_number, params)
    if merged_path.exists():
        shutil.rmtree(merged_path)
    merged_path.mkdir(parents=True, exist_ok=True)

    merge_keys: list[str] = list(cache["merge_keys"])
    anchor_tv_sd: dict[str, Any] = cache["anchor_tv_sd"]
    tokenizer = cache["tokenizer"]
    merged_task_vector_dict: dict[str, Any] = {}
    total_keys = len(merge_keys)

    for idx, key in enumerate(merge_keys, start=1):
        group = merge_deps.get_module_group(key)
        l2_lambda = float(lamdas.get(group, lamdas["other"]))
        merged_task_vector_dict[key] = solve_one_key(key, l2_lambda)
        if verbose_every_n_keys > 0 and (idx == 1 or idx == total_keys or idx % verbose_every_n_keys == 0):
            print(f"[trial {trial_number}] merge progress: {idx}/{total_keys} keys", flush=True)

    for key, value in anchor_tv_sd.items():
        if key not in merged_task_vector_dict:
            merged_task_vector_dict[key] = value

    merged_model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype="auto")
    try:
        state_dict = merged_model.state_dict()
        for key, value in anchor_tv_sd.items():
            if "embed" in key.lower() or "lm_head" in key:
                continue
            group = merge_deps.get_module_group(key)
            scaling = _scaling_for_group(params, group)
            state_dict[key] += scaling * merged_task_vector_dict[key]
        merged_model.save_pretrained(str(merged_path))
        tokenizer.save_pretrained(str(merged_path))
    finally:
        del merged_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"[trial {trial_number}] merge done | path={merged_path}", flush=True)
    _ = device
    return merged_path


def _run_validation(
    *,
    trial_number: int,
    params: dict[str, Any],
    bounds_used: dict[str, Any],
    setting: str,
    study_name: str,
    merged_path: Path,
    trials_log_jsonl: Path,
    trial_metrics_jsonl: Path | None,
    gpu_id: str,
    eval_env_base: Mapping[str, str],
    shell: EvalShellRunner,
    stream_valid_output: bool,
    valid_stream_prefix: str,
    pre_valid: Callable[[], None] | None,
    post_valid: Callable[[], None] | None,
    extra_record: dict[str, Any] | None = None,
    elapsed_start: float | None = None,
) -> RunTrialResult:
    t0 = time.time() if elapsed_start is None else elapsed_start
    eval_env = dict(eval_env_base)
    eval_gpu_list = str(eval_env.get("REFORGE_LLAMA_EVAL_GPU_LIST") or "").strip()
    if not eval_gpu_list:
        eval_gpu_list = str(gpu_id)
    eval_env["MODEL_PATH"] = str(merged_path)
    eval_env["CUDA_VISIBLE_DEVICES"] = eval_gpu_list
    eval_env["TEST_PARALLEL_GPU_LIST"] = eval_gpu_list
    eval_env.setdefault("VLLM_TENSOR_PARALLEL_SIZE", "1")
    if pre_valid is not None:
        pre_valid()
    valid_res = shell.run_valid_all(
        eval_env,
        stream_output=stream_valid_output,
        stream_prefix=valid_stream_prefix,
    )
    if post_valid is not None:
        post_valid()
    if valid_res.returncode != 0:
        tail = (valid_res.stderr or valid_res.stdout)[-4000:]
        raise RuntimeError(f"[valid] trial {trial_number} rc={valid_res.returncode} tail={tail!r}")

    score_blob = shell.load_val_final_score(merged_path)
    agg = score_blob["aggregate_scores"]
    final_score = float(agg["final_score"])
    elapsed = time.time() - t0
    jsonl_record: dict[str, Any] = {
        "setting": setting,
        "study_name": study_name,
        "trial": trial_number,
        "state": "COMPLETE",
        "params": params,
        "val_final_score": final_score,
        "val_task_scores": score_blob.get("task_scores"),
        "val_aggregate_scores": agg,
        "val_source_files": score_blob.get("source_files"),
        "merged_model_path": str(merged_path),
        "elapsed_seconds": elapsed,
        "stage": params.get("stage", "single"),
        "bounds_used": bounds_used,
        "code_source": score_blob.get("code_source"),
    }
    if extra_record:
        jsonl_record.update(extra_record)
    append_jsonl_locked(trials_log_jsonl, jsonl_record)
    if trial_metrics_jsonl is not None:
        append_jsonl_locked(
            trial_metrics_jsonl,
            {
                "setting": setting,
                "study_name": study_name,
                "trial": trial_number,
                "state": "COMPLETE",
                "params": params,
                "merged_model_path": str(merged_path),
                "elapsed_seconds": elapsed,
                "score_blob": score_blob,
            },
        )
    gc.collect()
    return RunTrialResult(
        merged_path=merged_path,
        final_score=final_score,
        score_blob=score_blob,
        elapsed_seconds=elapsed,
        jsonl_record=jsonl_record,
    )


def run_assisted_trial(
    *,
    trial_number: int,
    params: dict[str, Any],
    bounds_used: dict[str, Any],
    study_name: str,
    gram_shot: int,
    cache: dict[str, Any],
    device: str,
    base_model: str,
    trial_save_root: Path,
    trials_log_jsonl: Path,
    trial_metrics_jsonl: Path | None,
    gpu_id: str,
    eval_env_base: Mapping[str, str],
    shell: EvalShellRunner,
    merge_deps: MergeDeps,
    verbose_every_n_keys: int = 20,
    stream_valid_output: bool = False,
    valid_stream_prefix: str = "",
    pre_valid: Callable[[], None] | None = None,
    post_valid: Callable[[], None] | None = None,
) -> RunTrialResult:
    from reforge_llama.bo.utils.state_dict import redundant_task_vector_matrix_closed_form

    anchor_tv_sd = cache["anchor_tv_sd"]
    tv_sd = cache["tv_sd"]
    grams_by_param = cache["grams_by_param"]

    def solve_one_key(key: str, l2_lambda: float) -> Any:
        if key not in grams_by_param:
            raise RuntimeError(f"[merge] missing activation Gram for key={key}")
        return redundant_task_vector_matrix_closed_form(
            key=key,
            vectors=tv_sd[key],
            grams=grams_by_param[key],
            init_vector=anchor_tv_sd[key],
            l2_lambda=l2_lambda,
            eps=1e-12,
            device=device,
        )

    t0 = time.time()
    merged_path = _save_merged_model(
        trial_number=trial_number,
        params=params,
        cache=cache,
        device=device,
        base_model=base_model,
        trial_save_root=trial_save_root,
        merge_deps=merge_deps,
        solve_one_key=solve_one_key,
        verbose_every_n_keys=verbose_every_n_keys,
    )
    del solve_one_key, anchor_tv_sd, tv_sd, grams_by_param
    result = _run_validation(
        trial_number=trial_number,
        params=params,
        bounds_used=bounds_used,
        setting="reforge_assisted",
        study_name=study_name,
        merged_path=merged_path,
        trials_log_jsonl=trials_log_jsonl,
        trial_metrics_jsonl=trial_metrics_jsonl,
        gpu_id=gpu_id,
        eval_env_base=eval_env_base,
        shell=shell,
        stream_valid_output=stream_valid_output,
        valid_stream_prefix=valid_stream_prefix,
        pre_valid=pre_valid,
        post_valid=post_valid,
        extra_record={
            "gram_shot": gram_shot,
            "gamma": params.get("gamma"),
        },
        elapsed_start=t0,
    )
    return result


def run_free_trial(
    *,
    trial_number: int,
    params: dict[str, Any],
    bounds_used: dict[str, Any],
    study_name: str,
    cache: dict[str, Any],
    device: str,
    base_model: str,
    trial_save_root: Path,
    trials_log_jsonl: Path,
    trial_metrics_jsonl: Path | None,
    gpu_id: str,
    eval_env_base: Mapping[str, str],
    shell: EvalShellRunner,
    merge_deps: MergeDeps,
    verbose_every_n_keys: int = 20,
    stream_valid_output: bool = False,
    valid_stream_prefix: str = "",
    pre_valid: Callable[[], None] | None = None,
    post_valid: Callable[[], None] | None = None,
) -> RunTrialResult:
    from reforge_llama.bo.utils.state_dict import redundant_task_vector_matrix_closed_form_free

    anchor_tv_sd = cache["anchor_tv_sd"]
    tv_sd = cache["tv_sd"]
    tv_sd_concat = cache["tv_sd_concat"]

    def solve_one_key(key: str, l2_lambda: float) -> Any:
        return redundant_task_vector_matrix_closed_form_free(
            key=key,
            vectors=tv_sd[key],
            vectors_concat=tv_sd_concat[key],
            init_vector=anchor_tv_sd[key],
            l2_lambda=l2_lambda,
            eps=1e-12,
            device=device,
        )

    t0 = time.time()
    merged_path = _save_merged_model(
        trial_number=trial_number,
        params=params,
        cache=cache,
        device=device,
        base_model=base_model,
        trial_save_root=trial_save_root,
        merge_deps=merge_deps,
        solve_one_key=solve_one_key,
        verbose_every_n_keys=verbose_every_n_keys,
    )
    del solve_one_key, anchor_tv_sd, tv_sd, tv_sd_concat
    result = _run_validation(
        trial_number=trial_number,
        params=params,
        bounds_used=bounds_used,
        setting="reforge_free",
        study_name=study_name,
        merged_path=merged_path,
        trials_log_jsonl=trials_log_jsonl,
        trial_metrics_jsonl=trial_metrics_jsonl,
        gpu_id=gpu_id,
        eval_env_base=eval_env_base,
        shell=shell,
        stream_valid_output=stream_valid_output,
        valid_stream_prefix=valid_stream_prefix,
        pre_valid=pre_valid,
        post_valid=post_valid,
        elapsed_start=t0,
    )
    return result


def dump_json_pretty(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)
