#!/usr/bin/env python3
"""Verify local model assets required by REFORGE Llama release runners."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import (
    ANCHOR_ASSET_REPOS,
    ANCHOR_ASSET_REPO_TYPE,
    METHODS,
    MODEL_REPOS,
    PUBLIC_SETTINGS,
    TASKS_5,
    SetupError,
    asset_root,
    check_path,
    resolve_root_arg,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=None)
    p.add_argument("--asset-root", default=None)
    p.add_argument("--model-key", choices=("all", *MODEL_REPOS.keys()), default="all")
    p.add_argument("--suite", default="5tasks")
    p.add_argument("--setting", choices=PUBLIC_SETTINGS, default="reforge_free")
    p.add_argument("--method", choices=METHODS, default="ta")
    p.add_argument("--require-finetunes", action="store_true")
    p.add_argument("--require-anchor", action="store_true")
    p.add_argument("--check-hf", action="store_true")
    p.add_argument("--json", action="store_true")
    return p.parse_args()


def check_hf_access(repo_id: str, *, repo_type: str | None = None) -> str | None:
    try:
        from huggingface_hub import HfApi
    except ImportError:
        return "huggingface_hub is not installed; cannot check gated model access"
    try:
        if repo_type == "dataset":
            HfApi().dataset_info(repo_id)
        else:
            HfApi().model_info(repo_id)
    except Exception as exc:  # noqa: BLE001 - surface HF auth/network failures cleanly
        label = "dataset" if repo_type == "dataset" else "model"
        return f"cannot access Hugging Face {label} {repo_id}: {exc}"
    return None


def verify_one(model_key: str, args: argparse.Namespace, root: Path, assets: Path) -> list[str]:
    errors: list[str] = []
    suite_dir = assets / model_key / args.suite
    base_label = f"{model_key} asset suite"
    err = check_path(suite_dir, base_label)
    if err:
        errors.append(err)

    if args.check_hf:
        err = check_hf_access(MODEL_REPOS[model_key])
        if err:
            errors.append(err)
        err = check_hf_access(ANCHOR_ASSET_REPOS[model_key], repo_type=ANCHOR_ASSET_REPO_TYPE)
        if err:
            errors.append(err)

    if args.require_finetunes:
        finetune_dir = suite_dir / "finetuned"
        err = check_path(finetune_dir, f"{model_key} finetuned root")
        if err:
            errors.append(err)
        for task in TASKS_5:
            err = check_path(finetune_dir / task, f"{model_key} finetune {task}")
            if err:
                errors.append(err)

    require_anchor = args.require_anchor or args.method != "pretrained"
    if require_anchor and args.method != "pretrained":
        anchor_dir = suite_dir / "anchors" / args.method
        err = check_path(anchor_dir, f"{model_key} anchor {args.method}")
        if err:
            errors.append(err)

    _ = root
    return errors


def main() -> int:
    args = parse_args()
    root = resolve_root_arg(args.root)
    assets = asset_root(root, args.asset_root)
    model_keys = list(MODEL_REPOS) if args.model_key == "all" else [args.model_key]

    errors: list[str] = []
    for model_key in model_keys:
        errors.extend(verify_one(model_key, args, root, assets))

    payload = {
        "ok": not errors,
        "asset_root": str(assets),
        "model_keys": model_keys,
        "setting": args.setting,
        "method": args.method,
        "errors": errors,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif errors:
        print("Asset verification failed:")
        for err in errors:
            print(f"  - {err}")
    else:
        print(f"Asset verification OK: {assets}")

    if errors:
        raise SetupError("asset verification failed")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SetupError as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(2)
