#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from config_utils import asset_paths, asset_root, load_config, task_names


LEGACY_CHECKPOINT_ROOTS = {
    "ViT-B-32": "models/ckpts/tsv_checkpoints/models/checkpoints/ViT-B-32",
    "ViT-L-14": "models/ckpts/tsv_checkpoints/models/checkpoints/ViT-L-14",
}

LEGACY_ANCHOR_PATHS = {
    ("ViT-B-32", 8, "ta"): "artifacts/anchors/ta_best_models/ViT-B-32_8tasks_ta_alpha/ViT-B-32_8tasks_ta_best_alpha_0p2_state_dict.pt",
    ("ViT-B-32", 14, "ta"): "artifacts/anchors/ta_best_models/ViT-B-32_14tasks_ta_alpha/ViT-B-32_14tasks_ta_best_alpha_0p1_state_dict.pt",
    ("ViT-B-32", 20, "ta"): "artifacts/anchors/ta_best_models/ViT-B-32_20tasks_ta_alpha/ViT-B-32_20tasks_ta_best_alpha_0p1_state_dict.pt",
    ("ViT-B-32", 8, "ties"): "artifacts/anchors/ties_best_models/ViT-B-32_8tasks_ties_kalpha/ViT-B-32_8tasks_ties_best_k_10_alpha_1_state_dict.pt",
    ("ViT-B-32", 14, "ties"): "artifacts/anchors/ties_best_models/ViT-B-32_14tasks_ties_kalpha/ViT-B-32_14tasks_ties_best_k_10_alpha_0p8_state_dict.pt",
    ("ViT-B-32", 20, "ties"): "artifacts/anchors/ties_best_models/ViT-B-32_20tasks_ties_kalpha/ViT-B-32_20tasks_ties_best_k_10_alpha_0p6_state_dict.pt",
    ("ViT-B-32", 8, "tsv"): "artifacts/anchors/tsvm_best_models/ViT-B-32_8tasks_tsvm_best/ViT-B-32_8tasks_tsvm_best_alpha_1_state_dict.pt",
    ("ViT-B-32", 14, "tsv"): "artifacts/anchors/tsvm_best_models/ViT-B-32_14tasks_tsvm_best/ViT-B-32_14tasks_tsvm_best_alpha_1_state_dict.pt",
    ("ViT-B-32", 20, "tsv"): "artifacts/anchors/tsvm_best_models/ViT-B-32_20tasks_tsvm_best/ViT-B-32_20tasks_tsvm_best_alpha_0p9_state_dict.pt",
    ("ViT-B-32", 8, "iso_cts"): "results/iso_cts_best_models/ViT-B-32_8task_best_alpha_1p6.pt",
    ("ViT-B-32", 14, "iso_cts"): "results/iso_cts_best_models/ViT-B-32_14task_best_alpha_1p2.pt",
    ("ViT-B-32", 20, "iso_cts"): "results/iso_cts_best_models/ViT-B-32_20task_best_alpha_1p0.pt",
    ("ViT-B-32", 8, "regmean"): "artifacts/anchors/regmean_best_models/ViT-B-32_8tasks_regmean/ViT-B-32_8tasks_regmean_state_dict.pt",
    ("ViT-B-32", 14, "regmean"): "artifacts/anchors/regmean_best_models/ViT-B-32_14tasks_regmean/ViT-B-32_14tasks_regmean_state_dict.pt",
    ("ViT-B-32", 20, "regmean"): "artifacts/anchors/regmean_best_models/ViT-B-32_20tasks_regmean/ViT-B-32_20tasks_regmean_state_dict.pt",
    ("ViT-B-32", 8, "wudi"): "artifacts/anchors/wudi_best_models/ViT-B-32_8tasks_wudi_iter/ViT-B-32_8tasks_wudi_iter_state_dict.pt",
    ("ViT-B-32", 14, "wudi"): "artifacts/anchors/wudi_best_models/ViT-B-32_14tasks_wudi_iter/ViT-B-32_14tasks_wudi_iter_state_dict.pt",
    ("ViT-B-32", 20, "wudi"): "artifacts/anchors/wudi_best_models/ViT-B-32_20tasks_wudi_iter/ViT-B-32_20tasks_wudi_iter_state_dict.pt",
    ("ViT-L-14", 8, "ta"): "artifacts/anchors/ta_best_models/ViT-L-14_8tasks_ta_alpha/ViT-L-14_8tasks_ta_best_alpha_0p3_state_dict.pt",
    ("ViT-L-14", 14, "ta"): "artifacts/anchors/ta_best_models/ViT-L-14_14tasks_ta_alpha/ViT-L-14_14tasks_ta_best_alpha_0p2_state_dict.pt",
    ("ViT-L-14", 20, "ta"): "artifacts/anchors/ta_best_models/ViT-L-14_20tasks_ta_alpha/ViT-L-14_20tasks_ta_best_alpha_0p1_state_dict.pt",
    ("ViT-L-14", 8, "ties"): "artifacts/anchors/ties_best_models/ViT-L-14_8tasks_ties_kalpha/ViT-L-14_8tasks_ties_best_k_20_alpha_1_state_dict.pt",
    ("ViT-L-14", 14, "ties"): "artifacts/anchors/ties_best_models/ViT-L-14_14tasks_ties_kalpha/ViT-L-14_14tasks_ties_best_k_10_alpha_1_state_dict.pt",
    ("ViT-L-14", 20, "ties"): "artifacts/anchors/ties_best_models/ViT-L-14_20tasks_ties_kalpha/ViT-L-14_20tasks_ties_best_k_10_alpha_0p8_state_dict.pt",
    ("ViT-L-14", 8, "tsv"): "artifacts/anchors/tsvm_best_models/ViT-L-14_8tasks_tsvm_best/ViT-L-14_8tasks_tsvm_best_alpha_1p1_state_dict.pt",
    ("ViT-L-14", 14, "tsv"): "artifacts/anchors/tsvm_best_models/ViT-L-14_14tasks_tsvm_best/ViT-L-14_14tasks_tsvm_best_alpha_1_state_dict.pt",
    ("ViT-L-14", 20, "tsv"): "artifacts/anchors/tsvm_best_models/ViT-L-14_20tasks_tsvm_best/ViT-L-14_20tasks_tsvm_best_alpha_1_state_dict.pt",
    ("ViT-L-14", 8, "iso_cts"): "results/iso_cts_best_models/ViT-L-14_8task_best_alpha_1p9.pt",
    ("ViT-L-14", 14, "iso_cts"): "results/iso_cts_best_models/ViT-L-14_14task_best_alpha_1p5.pt",
    ("ViT-L-14", 20, "iso_cts"): "results/iso_cts_best_models/ViT-L-14_20task_best_alpha_1p2.pt",
    ("ViT-L-14", 8, "regmean"): "artifacts/anchors/regmean_best_models/ViT-L-14_8tasks_regmean/ViT-L-14_8tasks_regmean_state_dict.pt",
    ("ViT-L-14", 14, "regmean"): "artifacts/anchors/regmean_best_models/ViT-L-14_14tasks_regmean/ViT-L-14_14tasks_regmean_state_dict.pt",
    ("ViT-L-14", 20, "regmean"): "artifacts/anchors/regmean_best_models/ViT-L-14_20tasks_regmean/ViT-L-14_20tasks_regmean_state_dict.pt",
    ("ViT-L-14", 8, "wudi"): "artifacts/anchors/wudi_best_models/ViT-L-14_8tasks_wudi_iter/ViT-L-14_8tasks_wudi_iter_state_dict.pt",
    ("ViT-L-14", 14, "wudi"): "artifacts/anchors/wudi_best_models/ViT-L-14_14tasks_wudi_iter/ViT-L-14_14tasks_wudi_iter_state_dict.pt",
    ("ViT-L-14", 20, "wudi"): "artifacts/anchors/wudi_best_models/ViT-L-14_20tasks_wudi_iter/ViT-L-14_20tasks_wudi_iter_state_dict.pt",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage REFORGE ViT assets into the release asset tree.")
    parser.add_argument("--config", default="configs/vit_b_32/8tasks/free_ta.yaml")
    parser.add_argument("--asset-root", default="")
    parser.add_argument("--from-legacy", default="")
    parser.add_argument(
        "--from-checkpoints",
        action="store_true",
        help="Create the release asset layout from assets/checkpoints/<model> files.",
    )
    parser.add_argument("--copy", action="store_true", help="Copy files instead of creating symlinks.")
    return parser.parse_args()


def link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() and not dst.exists():
        dst.unlink()
    if dst.exists() or dst.is_symlink():
        return
    try:
        if copy:
            shutil.copy2(src, dst)
        else:
            os.symlink(src, dst)
    except FileExistsError:
        if not (dst.exists() or dst.is_symlink()):
            raise


def stage_from_legacy(config: dict, root: Path, legacy: Path, copy: bool) -> None:
    model = config.get("model", {}).get("name", "ViT-B-32")
    suite = config.get("tasks", {}).get("suite", "8tasks")
    anchor_name = str(config.get("assets", {}).get("anchor", {}).get("name", "")).replace("-", "_")
    task_count = len(task_names(config))
    anchor_paths = dict((label, path) for label, path, _ in asset_paths(config, root))
    anchor_dst = anchor_paths.get("anchor")
    if anchor_dst is not None:
        anchor_rel = LEGACY_ANCHOR_PATHS.get((model, task_count, anchor_name))
        if anchor_rel is None:
            raise FileNotFoundError(f"No legacy anchor source registered for {model} / {task_count} tasks / {anchor_name}")
        link_or_copy(legacy / anchor_rel, anchor_dst, copy)

    checkpoint_view = root / "checkpoints" / model
    public_root = root / model / suite
    legacy_checkpoint_root = LEGACY_CHECKPOINT_ROOTS.get(model)
    if legacy_checkpoint_root is None:
        raise FileNotFoundError(f"No legacy checkpoint source registered for {model}")
    src_zero = legacy / legacy_checkpoint_root / "MNISTVal" / "nonlinear_zeroshot.pt"
    link_or_copy(src_zero, checkpoint_view / "MNISTVal" / "nonlinear_zeroshot.pt", copy)

    for task in task_names(config):
        task_val = f"{task}Val"
        src_ft = legacy / legacy_checkpoint_root / task_val / "nonlinear_finetuned.pt"
        dst_ft = public_root / "finetuned" / task_val / "nonlinear_finetuned.pt"
        link_or_copy(src_ft, dst_ft, copy)
        link_or_copy(src_ft, checkpoint_view / task_val / "nonlinear_finetuned.pt", copy)

        src_head = legacy / legacy_checkpoint_root / f"head_{task_val}.pt"
        dst_head = public_root / "heads" / f"head_{task_val}.pt"
        link_or_copy(src_head, dst_head, copy)
        link_or_copy(src_head, checkpoint_view / f"head_{task_val}.pt", copy)


def stage_from_checkpoint_view(config: dict, root: Path, copy: bool) -> None:
    model = config.get("model", {}).get("name", "ViT-B-32")
    suite = config.get("tasks", {}).get("suite", "8tasks")
    checkpoint_view = root / "checkpoints" / model
    public_root = root / model / suite

    for task in task_names(config):
        task_val = f"{task}Val"
        src_ft = checkpoint_view / task_val / "nonlinear_finetuned.pt"
        dst_ft = public_root / "finetuned" / task_val / "nonlinear_finetuned.pt"
        if src_ft.exists():
            link_or_copy(src_ft, dst_ft, copy)

        src_head = checkpoint_view / f"head_{task_val}.pt"
        dst_head = public_root / "heads" / f"head_{task_val}.pt"
        if src_head.exists():
            link_or_copy(src_head, dst_head, copy)


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    root = Path(args.asset_root).expanduser().resolve() if args.asset_root else asset_root(config)
    root.mkdir(parents=True, exist_ok=True)

    if args.from_legacy:
        legacy = Path(args.from_legacy).expanduser().resolve()
        print(f"[Stage] staging assets from legacy root: {legacy}")
        stage_from_legacy(config, root, legacy, args.copy)
        print(f"[Stage] assets staged under: {root}")
        return 0

    if args.from_checkpoints:
        print(f"[Stage] staging release asset layout from checkpoint view: {root / 'checkpoints'}")
        stage_from_checkpoint_view(config, root, args.copy)
        print(f"[Stage] assets staged under: {root}")
        return 0

    print("[Stage] No asset source specified.")
    print("        Use --from-legacy /path/to/iso-merging on the dev server,")
    print("        or download assets from HF/Google Drive and run --from-checkpoints.")
    return 2


if __name__ == "__main__":
    sys.exit(main())
