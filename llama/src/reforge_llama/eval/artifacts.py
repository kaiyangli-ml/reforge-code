#!/usr/bin/env python3
"""Read-only helpers for expected REFORGE Llama evaluation artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ArtifactRef:
    """One expected artifact path with existence metadata."""

    label: str
    path: Path
    exists: bool


def _ref(label: str, path: Path) -> ArtifactRef:
    return ArtifactRef(label=label, path=path, exists=path.exists())


def has_lm_eval_result(base_dir: Path) -> bool:
    """Return true when an lm-eval ``results_*.json`` exists below ``base_dir``."""

    return base_dir.exists() and any(base_dir.rglob("results_*.json"))


def index_val_artifacts(model_path: Path | str) -> list[ArtifactRef]:
    """Expected outputs after ``scripts/eval/valid.sh all``."""

    mp = Path(model_path)
    return [
        _ref("multilingual_val_dir", mp / "mmlu_mbpp_val"),
        _ref("code_val_ce_json", mp / "mbpp_val_ce_eval" / "mbpp_val_ce.json"),
        _ref("safety_harmbench_val_json", mp / "harmbench_val" / "harmbench_val.json"),
        _ref("safety_xstest_val_json", mp / "xstest_val" / "xstest_val.json"),
        _ref("math_gsm8k_val_dir", mp / "gsm8k_val"),
        _ref("instruction_ifeval_val_dir", mp / "ifeval_val"),
    ]


def index_test_artifacts(model_path: Path | str) -> list[ArtifactRef]:
    """Expected outputs after ``scripts/eval/test.sh all``."""

    mp = Path(model_path)
    return [
        _ref("multilingual_test_dir", mp / "mmlu_mbpp_humaneval_test" / "mmlu_test"),
        _ref("code_test_dir", mp / "mmlu_mbpp_humaneval_test" / "code_test"),
        _ref("safety_harmbench_test_json", mp / "harmbench_test" / "harmbench_test.json"),
        _ref("safety_xstest_test_json", mp / "xstest_test" / "xstest_test.json"),
        _ref("math_gsm8k_test_dir", mp / "gsm8k_test"),
        _ref("instruction_ifeval_test_dir", mp / "ifeval_test"),
    ]


def format_index(refs: list[ArtifactRef]) -> str:
    """Compact human-readable string for logs."""

    return "; ".join(f"{ref.label}={'Y' if ref.exists else 'N'}:{ref.path}" for ref in refs)
