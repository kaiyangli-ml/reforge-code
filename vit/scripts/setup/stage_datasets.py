#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from config_utils import data_root, load_config, task_names
from verify_datasets import DATASET_CANDIDATES, find_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage REFORGE ViT datasets into the release data tree.")
    parser.add_argument("--config", default="configs/vit_b_32/8tasks/free_ta.yaml")
    parser.add_argument("--data-root", default="")
    parser.add_argument("--from-legacy", default="")
    parser.add_argument("--copy", action="store_true", help="Copy directories instead of creating symlinks.")
    return parser.parse_args()


def link_or_copy_dir(src: Path, dst: Path, copy: bool) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() and not dst.exists():
        dst.unlink()
    if dst.exists() or dst.is_symlink():
        return
    try:
        if copy:
            shutil.copytree(src, dst)
        else:
            os.symlink(src, dst, target_is_directory=True)
    except FileExistsError:
        if not (dst.exists() or dst.is_symlink()):
            raise


def canonical_name(task: str) -> str:
    return DATASET_CANDIDATES.get(task, [task])[0]


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    dst_root = Path(args.data_root).expanduser().resolve() if args.data_root else data_root(config)
    src_root = Path(args.from_legacy).expanduser().resolve() if args.from_legacy else None
    dst_root.mkdir(parents=True, exist_ok=True)

    if src_root is None:
        print("[StageDatasets] No source specified. Use --from-legacy /path/to/datasets.")
        return 2
    if not src_root.exists():
        print(f"[StageDatasets] Source dataset root does not exist: {src_root}")
        return 2

    missing_sources: list[str] = []
    print(f"[StageDatasets] source={src_root}")
    print(f"[StageDatasets] target={dst_root}")

    for task in task_names(config):
        existing = find_dataset(dst_root, task)
        if existing is not None:
            print(f"[skip] {task}: {existing}")
            continue

        source = find_dataset(src_root, task)
        if source is None:
            print(f"[missing-source] {task}: checked {DATASET_CANDIDATES.get(task, [task])}")
            missing_sources.append(task)
            continue

        destination = dst_root / canonical_name(task)
        link_or_copy_dir(source, destination, args.copy)
        action = "copied" if args.copy else "linked"
        print(f"[{action}] {task}: {destination} -> {source}")

    if missing_sources:
        print("\n[StageDatasets] Missing source datasets:")
        for task in missing_sources:
            print(f"  - {task}")
        return 1

    print("[StageDatasets] dataset tree is staged.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
