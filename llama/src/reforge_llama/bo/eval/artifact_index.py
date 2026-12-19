"""Read-only helpers for expected Llama validation and test artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ArtifactRef:
    label: str
    path: Path
    exists: bool


def _ref(label: str, path: Path) -> ArtifactRef:
    return ArtifactRef(label=label, path=path, exists=path.exists())


def index_val_artifacts(model_path: Path | str) -> list[ArtifactRef]:
    mp = Path(model_path)
    return [
        _ref("mmlu_mbpp_val_dir", mp / "mmlu_mbpp_val"),
        _ref("mbpp_val_ce_json", mp / "mbpp_val_ce_eval" / "mbpp_val_ce.json"),
        _ref("harmbench_val_json", mp / "harmbench_val" / "harmbench_val.json"),
        _ref("xstest_val_json", mp / "xstest_val" / "xstest_val.json"),
        _ref("gsm8k_val_dir", mp / "gsm8k_val"),
        _ref("ifeval_val_dir", mp / "ifeval_val"),
    ]


def index_test_artifacts(model_path: Path | str) -> list[ArtifactRef]:
    mp = Path(model_path)
    return [
        _ref("mmlu_test_dir", mp / "mmlu_mbpp_humaneval_test" / "mmlu_test"),
        _ref("code_test_dir", mp / "mmlu_mbpp_humaneval_test" / "code_test"),
        _ref("harmbench_test_json", mp / "harmbench_test" / "harmbench_test.json"),
        _ref("xstest_test_json", mp / "xstest_test" / "xstest_test.json"),
        _ref("gsm8k_test_dir", mp / "gsm8k_test"),
        _ref("ifeval_test_dir", mp / "ifeval_test"),
    ]


def format_index(refs: list[ArtifactRef]) -> str:
    return "; ".join(f"{ref.label}={'Y' if ref.exists else 'N'}:{ref.path}" for ref in refs)
