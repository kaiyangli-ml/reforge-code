#!/usr/bin/env python3
"""Download or dry-run anchor asset snapshots for the REFORGE Llama release."""

from __future__ import annotations

import argparse
from pathlib import Path

from .common import ANCHOR_ASSET_REPOS, ANCHOR_ASSET_REPO_TYPE, MODEL_REPOS, SetupError, asset_root, load_json, resolve_root_arg


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=None)
    p.add_argument("--asset-root", default=None)
    p.add_argument("--model-key", choices=("all", *MODEL_REPOS.keys()), default="all")
    p.add_argument("--revision", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--include-anchors", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--include-base", action="store_true")
    p.add_argument("--include-finetunes", action="store_true")
    p.add_argument("--manifest", type=Path, default=None, help="JSON mapping of local names to Hugging Face repo ids.")
    return p.parse_args()


def snapshot(repo_id: str, target: Path, revision: str | None, dry_run: bool, *, repo_type: str | None = None) -> None:
    if dry_run:
        type_part = f" type={repo_type}" if repo_type else ""
        print(f"DRY-RUN snapshot_download repo={repo_id}{type_part} -> {target}")
        return
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SetupError("huggingface_hub is required for asset downloads") from exc
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, repo_type=repo_type, revision=revision, local_dir=str(target))
    print(f"Downloaded {repo_id} -> {target}")


def finetune_repos(manifest_path: Path | None) -> dict[str, str]:
    if manifest_path is None:
        raise SetupError("--include-finetunes requires --manifest with repo ids")
    manifest = load_json(manifest_path.expanduser().resolve())
    repos = manifest.get("finetunes")
    if not isinstance(repos, dict) or not repos:
        raise SetupError(f"manifest is missing non-empty 'finetunes' object: {manifest_path}")
    out: dict[str, str] = {}
    for name, repo_id in repos.items():
        if not isinstance(name, str) or not isinstance(repo_id, str):
            raise SetupError("finetunes manifest entries must be string name -> string repo id")
        out[name] = repo_id
    return out


def main() -> int:
    args = parse_args()
    root = resolve_root_arg(args.root)
    assets = asset_root(root, args.asset_root)
    model_keys = list(MODEL_REPOS) if args.model_key == "all" else [args.model_key]

    for model_key in model_keys:
        suite_dir = assets / model_key / "5tasks"
        if args.include_anchors:
            snapshot(ANCHOR_ASSET_REPOS[model_key], suite_dir, args.revision, args.dry_run, repo_type=ANCHOR_ASSET_REPO_TYPE)
        if args.include_base:
            snapshot(MODEL_REPOS[model_key], suite_dir / "base", args.revision, args.dry_run)
        if args.include_finetunes:
            repos = finetune_repos(args.manifest)
            for local_name, repo_id in repos.items():
                snapshot(repo_id, suite_dir / "finetuned" / local_name, args.revision, args.dry_run)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SetupError as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(2)
