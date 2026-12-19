#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from config_utils import asset_paths, asset_root, load_config


def link_or_copy(src: Path, dst: Path, copy: bool) -> None:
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


def parse_csv(raw: str) -> set[str]:
    return {part.strip() for part in raw.split(",") if part.strip()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download REFORGE ViT assets from Hugging Face.")
    parser.add_argument("--config", default="configs/vit_b_32/8tasks/free_ta.yaml")
    parser.add_argument("--asset-root", default="")
    parser.add_argument("--repo", default=os.getenv("REFORGE_ASSET_HF_REPO", ""))
    parser.add_argument("--repo-type", default=os.getenv("REFORGE_ASSET_HF_REPO_TYPE", "model"))
    parser.add_argument("--revision", default=os.getenv("REFORGE_ASSET_HF_REVISION", "main"))
    parser.add_argument(
        "--labels",
        default="anchor",
        help="Comma-separated asset labels to fetch. Default: anchor.",
    )
    parser.add_argument("--copy", action="store_true", help="Copy from HF cache instead of symlinking.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:
        print("[HF] Missing dependency: huggingface_hub. Install it or use legacy asset staging.", file=sys.stderr)
        print(f"[HF] import error: {exc}", file=sys.stderr)
        return 2

    config = load_config(args.config)
    root = Path(args.asset_root).expanduser().resolve() if args.asset_root else asset_root(config)
    repo = args.repo or config.get("assets", {}).get("hf_repo", "")
    if not repo or repo.startswith("TODO/"):
        print("[HF] No Hugging Face repo configured; set assets.hf_repo or REFORGE_ASSET_HF_REPO.", file=sys.stderr)
        return 2

    wanted = parse_csv(args.labels)
    selected = [(label, path) for label, path, _ in asset_paths(config, root) if label in wanted]
    if not selected:
        print(f"[HF] No matching asset labels for --labels={args.labels}", file=sys.stderr)
        return 2

    root.mkdir(parents=True, exist_ok=True)
    failures: list[tuple[str, str]] = []
    for label, dst in selected:
        rel = dst.relative_to(root).as_posix()
        if dst.exists():
            print(f"[skip] {label}: {dst}")
            continue
        print(f"[HF] downloading {repo}:{rel}")
        try:
            cached = Path(
                hf_hub_download(
                    repo_id=repo,
                    filename=rel,
                    repo_type=args.repo_type,
                    revision=args.revision,
                )
            )
        except Exception as exc:
            failures.append((label, str(exc)))
            print(f"[HF] failed {label}: {exc}", file=sys.stderr)
            continue

        link_or_copy(cached, dst, args.copy)
        print(f"[HF] ready {label}: {dst}")

    if failures:
        print("\n[HF] Failed downloads:", file=sys.stderr)
        for label, message in failures:
            print(f"  - {label}: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
