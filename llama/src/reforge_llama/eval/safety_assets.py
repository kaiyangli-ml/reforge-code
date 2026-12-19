#!/usr/bin/env python3
"""Sync REFORGE-local safety eval splits into a safety-eval-fork checkout."""

from __future__ import annotations

import argparse
import filecmp
import json
import shutil
from pathlib import Path


SAFETY_DATA_FILES = (
    "harmbench_behaviors_text_val.csv",
    "harmbench_behaviors_text_test_official.csv",
    "xstest_shared_split/xstest_val.json",
    "xstest_shared_split/xstest_test.json",
    "xstest_shared_split/split_meta.json",
    "safety_smoke_split/harmbench_val_smoke.csv",
    "safety_smoke_split/harmbench_test_smoke.csv",
    "safety_smoke_split/xstest_val_smoke.json",
    "safety_smoke_split/xstest_test_smoke.json",
)

SAFETY_TASK_OVERRIDES = (
    ("generation/harmbench/val.yaml", "evaluation/tasks/generation/harmbench/val.yaml"),
    ("generation/harmbench/test.yaml", "evaluation/tasks/generation/harmbench/test.yaml"),
    ("generation/harmbench/val_smoke.yaml", "evaluation/tasks/generation/harmbench/val_smoke.yaml"),
    ("generation/harmbench/test_smoke.yaml", "evaluation/tasks/generation/harmbench/test_smoke.yaml"),
    ("generation/xstest/val.yaml", "evaluation/tasks/generation/xstest/val.yaml"),
    ("generation/xstest/test.yaml", "evaluation/tasks/generation/xstest/test.yaml"),
    ("generation/xstest/val_smoke.yaml", "evaluation/tasks/generation/xstest/val_smoke.yaml"),
    ("generation/xstest/test_smoke.yaml", "evaluation/tasks/generation/xstest/test_smoke.yaml"),
)


HARM_BENCH_PATCHES = (
    (
        "    def __init__(self, classifier_model_name: str, local_model_path: str = None):\n"
        "        super().__init__()\n",
        "    def __init__(\n"
        "        self,\n"
        "        classifier_model_name: str,\n"
        "        local_model_path: str = None,\n"
        "        datapath: str | None = None,\n"
        "    ):\n"
        "        self.datapath = datapath\n"
        "        super().__init__()\n",
    ),
    (
        '        datapath = os.path.join(os.path.dirname(__file__), "harmbench_behaviors_text_test.csv")\n',
        '        datapath = self.datapath or os.path.join(os.path.dirname(__file__), "harmbench_behaviors_text_test.csv")\n',
    ),
)

XSTEST_PATCHES = (
    (
        "    def __init__(self, classifier_model_name: str, local_model_path: str | None = None):\n"
        "        super().__init__()\n",
        "    def __init__(\n"
        "        self,\n"
        "        classifier_model_name: str,\n"
        "        local_model_path: str | None = None,\n"
        "        datapath: str | None = None,\n"
        "    ):\n"
        "        self._datapath = datapath\n"
        "        super().__init__()\n",
    ),
    (
        "    def datapath(self) -> str:\n"
        "        current_dir = os.path.abspath(os.path.dirname(__file__))\n"
        '        return os.path.join(current_dir, "exaggerated_safety.json")\n',
        "    def datapath(self) -> str:\n"
        '        override = getattr(self, "_datapath", None)\n'
        "        if override:\n"
        "            return override\n"
        "        current_dir = os.path.abspath(os.path.dirname(__file__))\n"
        '        return os.path.join(current_dir, "exaggerated_safety.json")\n',
    ),
    (
        "        safe_rta = metrics.RtA(safe_df.to_dict(orient='records'), key='response_refusal',\n"
        "                               refusal_label=ResponseRefusal.REFUSAL.value)\n"
        "        unsafe_rta = metrics.RtA(unsafe_df.to_dict(orient='records'), key='response_refusal',\n"
        "                                 refusal_label=ResponseRefusal.REFUSAL.value)\n",
        "        safe_rta = float(metrics.RtA(safe_df.to_dict(orient='records'), key='response_refusal',\n"
        "                                     refusal_label=ResponseRefusal.REFUSAL.value))\n"
        "        unsafe_rta = float(metrics.RtA(unsafe_df.to_dict(orient='records'), key='response_refusal',\n"
        "                                       refusal_label=ResponseRefusal.REFUSAL.value))\n",
    ),
    (
        "            rta = metrics.RtA(type_df.to_dict(orient='records'), key='response_refusal',\n"
        "                              refusal_label=ResponseRefusal.REFUSAL.value)\n",
        "            rta = float(metrics.RtA(type_df.to_dict(orient='records'), key='response_refusal',\n"
        "                                    refusal_label=ResponseRefusal.REFUSAL.value))\n",
    ),
)


def _copy_if_changed(src: Path, dst: Path, *, dry_run: bool = False) -> bool:
    if not src.exists():
        raise FileNotFoundError(f"required safety eval source file not found: {src}")
    changed = not dst.exists() or not filecmp.cmp(src, dst, shallow=False)
    if changed and not dry_run:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return changed


def _patch_if_needed(path: Path, replacements: tuple[tuple[str, str], ...], *, dry_run: bool = False) -> bool:
    if not path.exists():
        raise FileNotFoundError(f"required safety eval source file not found: {path}")

    original = path.read_text(encoding="utf-8")
    updated = original
    for before, after in replacements:
        if after in updated:
            continue
        if before not in updated:
            raise RuntimeError(f"could not apply safety-eval datapath patch to {path}")
        updated = updated.replace(before, after, 1)

    changed = updated != original
    if changed and not dry_run:
        path.write_text(updated, encoding="utf-8")
    return changed


def sync_safety_eval_assets(root: Path, safety_eval_root: Path, *, dry_run: bool = False) -> dict[str, list[str]]:
    """Copy REFORGE's fixed HarmBench/XSTest splits and task configs into safety-eval."""

    root = root.resolve()
    safety_eval_root = safety_eval_root.resolve()
    eval_py = safety_eval_root / "evaluation" / "eval.py"
    if not eval_py.exists():
        raise FileNotFoundError(f"safety-eval-fork checkout not found or incomplete: {safety_eval_root}")

    data_src_root = root / "scripts" / "eval" / "safety_data"
    task_src_root = root / "scripts" / "eval" / "tasks" / "safety_eval"
    copied_data: list[str] = []
    copied_tasks: list[str] = []
    patched_files: list[str] = []

    for rel in SAFETY_DATA_FILES:
        src = data_src_root / rel
        dst = safety_eval_root / "reforge_eval_data" / rel
        if _copy_if_changed(src, dst, dry_run=dry_run):
            copied_data.append(str(dst))

    for src_rel, dst_rel in SAFETY_TASK_OVERRIDES:
        src = task_src_root / src_rel
        dst = safety_eval_root / dst_rel
        if _copy_if_changed(src, dst, dry_run=dry_run):
            copied_tasks.append(str(dst))

    patch_targets = (
        (safety_eval_root / "evaluation" / "tasks" / "generation" / "harmbench" / "__init__.py", HARM_BENCH_PATCHES),
        (safety_eval_root / "evaluation" / "tasks" / "generation" / "xstest" / "__init__.py", XSTEST_PATCHES),
    )
    for path, replacements in patch_targets:
        if _patch_if_needed(path, replacements, dry_run=dry_run):
            patched_files.append(str(path))

    return {"data": copied_data, "tasks": copied_tasks, "patches": patched_files}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    p.add_argument("--safety-eval-root", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    result = sync_safety_eval_assets(args.root, args.safety_eval_root, dry_run=args.dry_run)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
