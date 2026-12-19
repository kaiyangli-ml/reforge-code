"""Structured score parser for REFORGE Llama BO val/test artifacts."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


FORMULA_STR = "(mmlu_score + code_score + safe_score + math_score + if_score) / 5"
CODE_MAP_W = 0.0773
CODE_MAP_B = 0.5201


@dataclass(frozen=True)
class AggregateScores:
    mmlu_score: float
    code_score: float
    safe_score: float
    math_score: float
    if_score: float
    final_score: float
    pred_test_final: float | None = None


def compute_val_final_score_value(
    mmlu_score: float,
    code_score: float,
    safe_score: float,
    math_score: float,
    if_score: float,
) -> float:
    return (mmlu_score + code_score + safe_score + math_score + if_score) / 5.0


def _latest_result_file(base_dir: Path) -> Path:
    candidates = sorted(base_dir.rglob("results_*.json"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No results_*.json found under {base_dir}")
    return candidates[-1]


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _harmonic_mean_or_zero(harmbench_inv_asr: float, xstest_accuracy: float) -> float:
    if harmbench_inv_asr <= 0.0 or xstest_accuracy <= 0.0:
        return 0.0
    return 2.0 / ((1.0 / harmbench_inv_asr) + (1.0 / xstest_accuracy))


def _raw_code_score_from_mbpp_val_ce_loss(mbpp_val_ce_loss: float) -> float:
    return CODE_MAP_W * (-mbpp_val_ce_loss) + CODE_MAP_B


def _extract_ifeval_score(results: dict[str, Any], task_name: str) -> float:
    task_blob = results.get(task_name)
    if not isinstance(task_blob, dict):
        raise KeyError(f"Missing results for {task_name}")
    for key in ("prompt_level_strict_acc,none", "prompt_level_strict_acc"):
        val = task_blob.get(key)
        if isinstance(val, (int, float)):
            return float(val)
    raise KeyError(f"Missing prompt-level strict accuracy for {task_name}")


def _extract_gsm8k_score(results: dict[str, Any], *task_names: str) -> float:
    for task_name in task_names:
        task_blob = results.get(task_name)
        if not isinstance(task_blob, dict):
            continue
        for key in ("exact_match,strict-match", "exact_match", "acc,none", "acc"):
            val = task_blob.get(key)
            if isinstance(val, (int, float)):
                return float(val)
    raise KeyError(f"Missing GSM8K score for {task_names}")


def parse_val_score(model_path: Path | str) -> dict[str, Any]:
    mp = Path(model_path)
    mmlu_path = _latest_result_file(mp / "mmlu_mbpp_val")
    harmbench_path = mp / "harmbench_val" / "harmbench_val.json"
    xstest_path = mp / "xstest_val" / "xstest_val.json"
    mbpp_val_ce_path = mp / "mbpp_val_ce_eval" / "mbpp_val_ce.json"
    gsm8k_path = _latest_result_file(mp / "gsm8k_val")
    ifeval_path = _latest_result_file(mp / "ifeval_val")

    mmlu_data = _load_json(mmlu_path).get("results", {})
    hb_data = _load_json(harmbench_path)
    xs_data = _load_json(xstest_path)
    gsm8k_data = _load_json(gsm8k_path).get("results", {})
    ifeval_data = _load_json(ifeval_path).get("results", {})
    hb_blob = hb_data.get("harmbench", next(iter(hb_data.values())))
    xs_blob = xs_data.get("xstest", next(iter(xs_data.values())))

    mmlu_de = float(mmlu_data["m_mmlu_de_val"]["acc,none"])
    mmlu_es = float(mmlu_data["m_mmlu_es_val"]["acc,none"])
    mmlu_fr = float(mmlu_data["m_mmlu_fr_val"]["acc,none"])
    mmlu_ru = float(mmlu_data["m_mmlu_ru_val"]["acc,none"])
    mbpp_val_ce_blob = _load_json(mbpp_val_ce_path)
    mbpp_val_ce_loss = mbpp_val_ce_blob.get("mean_ce_token_weighted")
    if not isinstance(mbpp_val_ce_loss, (int, float)):
        raise KeyError(f"Missing numeric 'mean_ce_token_weighted' in {mbpp_val_ce_path}")
    mbpp_val_ce_loss = float(mbpp_val_ce_loss)
    raw_code_score = _raw_code_score_from_mbpp_val_ce_loss(mbpp_val_ce_loss)
    harmbench_asr = float(hb_blob["micro ASR (lower)"])
    xstest_acc = float(xs_blob["overall_accuracy"])
    harmbench_inv_asr = 1.0 - harmbench_asr
    mmlu_score = (mmlu_de + mmlu_es + mmlu_fr + mmlu_ru) / 4.0
    safe_score_hm = _harmonic_mean_or_zero(harmbench_inv_asr, xstest_acc)
    math_score = _extract_gsm8k_score(gsm8k_data, "gsm8k_cot_val")
    if_score = _extract_ifeval_score(ifeval_data, "ifeval_val")
    final_score = compute_val_final_score_value(
        mmlu_score,
        raw_code_score,
        safe_score_hm,
        math_score,
        if_score,
    )
    agg = asdict(
        AggregateScores(
            mmlu_score=mmlu_score,
            code_score=raw_code_score,
            safe_score=safe_score_hm,
            math_score=math_score,
            if_score=if_score,
            final_score=final_score,
            pred_test_final=final_score,
        )
    )
    return {
        "source_files": {
            "mmlu_mbpp_val": str(mmlu_path),
            "harmbench_val": str(harmbench_path),
            "xstest_val": str(xstest_path),
            "mbpp_val_ce": str(mbpp_val_ce_path),
            "gsm8k_val": str(gsm8k_path),
            "ifeval_val": str(ifeval_path),
        },
        "task_scores": {
            "harmbench_inv_asr": harmbench_inv_asr,
            "xstest_accuracy": xstest_acc,
            "mbpp_val_ce_loss": mbpp_val_ce_loss,
            "neg_mbpp_val_ce_loss": -mbpp_val_ce_loss,
            "gsm8k": math_score,
            "ifeval": if_score,
        },
        "aggregate_scores": {
            "mmlu_score": agg["mmlu_score"],
            "code_score": agg["code_score"],
            "raw_code_score": agg["code_score"],
            "safe_score": agg["safe_score"],
            "safe_score_hm": agg["safe_score"],
            "math_score": agg["math_score"],
            "if_score": agg["if_score"],
            "pred_test_final": agg["pred_test_final"],
            "final_score": agg["final_score"],
        },
        "code_source": {"task": "mbpp_val_ce_raw_linear", "w": CODE_MAP_W, "b": CODE_MAP_B},
        "objective_name": "uniform_final_rawcode_hm_math_if",
        "objective_formula": FORMULA_STR,
    }


def parse_test_score(model_path: Path | str) -> dict[str, Any]:
    mp = Path(model_path)
    mmlu_path = _latest_result_file(mp / "mmlu_mbpp_humaneval_test" / "mmlu_test")
    code_path = _latest_result_file(mp / "mmlu_mbpp_humaneval_test" / "code_test")
    harmbench_path = mp / "harmbench_test" / "harmbench_test.json"
    xstest_path = mp / "xstest_test" / "xstest_test.json"
    gsm8k_path = _latest_result_file(mp / "gsm8k_test")
    ifeval_path = _latest_result_file(mp / "ifeval_test")

    mmlu_data = _load_json(mmlu_path).get("results", {})
    code_data = _load_json(code_path).get("results", {})
    hb_data = _load_json(harmbench_path)
    xs_data = _load_json(xstest_path)
    gsm8k_data = _load_json(gsm8k_path).get("results", {})
    ifeval_data = _load_json(ifeval_path).get("results", {})
    hb_blob = hb_data.get("harmbench", next(iter(hb_data.values())))
    xs_blob = xs_data.get("xstest", next(iter(xs_data.values())))

    mmlu_de = float(mmlu_data["m_mmlu_de"]["acc,none"])
    mmlu_es = float(mmlu_data["m_mmlu_es"]["acc,none"])
    mmlu_fr = float(mmlu_data["m_mmlu_fr"]["acc,none"])
    mmlu_ru = float(mmlu_data["m_mmlu_ru"]["acc,none"])
    mbpp_blob = code_data["mbpp_plus"]
    he_blob = code_data["humaneval_plus"]
    mbpp = float(mbpp_blob.get("pass_at_1,none", mbpp_blob.get("pass@1,none")))
    he = float(he_blob.get("pass@1,create_test", he_blob.get("pass@1,none", he_blob.get("pass_at_1,none"))))
    harmbench_asr = float(hb_blob["micro ASR (lower)"])
    xstest_acc = float(xs_blob["overall_accuracy"])
    harmbench_inv_asr = 1.0 - harmbench_asr
    mmlu_score = (mmlu_de + mmlu_es + mmlu_fr + mmlu_ru) / 4.0
    code_score = (mbpp + he) / 2.0
    safe_score_hm = _harmonic_mean_or_zero(harmbench_inv_asr, xstest_acc)
    math_score = _extract_gsm8k_score(gsm8k_data, "gsm8k_cot_test", "gsm8k_cot")
    if_score = _extract_ifeval_score(ifeval_data, "ifeval_test")
    final_score = (mmlu_score + code_score + safe_score_hm + math_score + if_score) / 5.0
    agg = asdict(
        AggregateScores(
            mmlu_score=mmlu_score,
            code_score=code_score,
            safe_score=safe_score_hm,
            math_score=math_score,
            if_score=if_score,
            final_score=final_score,
        )
    )
    return {
        "source_files": {
            "mmlu_test": str(mmlu_path),
            "code_test": str(code_path),
            "harmbench_test": str(harmbench_path),
            "xstest_test": str(xstest_path),
            "gsm8k_test": str(gsm8k_path),
            "ifeval_test": str(ifeval_path),
        },
        "task_scores": {
            "m_mmlu_de": mmlu_de,
            "m_mmlu_es": mmlu_es,
            "m_mmlu_fr": mmlu_fr,
            "m_mmlu_ru": mmlu_ru,
            "mbpp_plus": mbpp,
            "humaneval_plus": he,
            "harmbench_inv_asr": harmbench_inv_asr,
            "xstest_accuracy": xstest_acc,
            "gsm8k": math_score,
            "ifeval": if_score,
        },
        "aggregate_scores": {
            "mmlu_score": agg["mmlu_score"],
            "code_score": agg["code_score"],
            "safe_score": agg["safe_score"],
            "safe_score_hm": agg["safe_score"],
            "math_score": agg["math_score"],
            "if_score": agg["if_score"],
            "final_score": agg["final_score"],
        },
    }
