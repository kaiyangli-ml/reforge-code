#!/usr/bin/env python3
"""Verify benchmark data and assisted-statistic inputs for REFORGE Llama."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import MODEL_REPOS, PUBLIC_SETTINGS, SetupError, check_path, data_root, resolve_root_arg


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=None)
    p.add_argument("--data-root", default=None)
    p.add_argument("--model-key", choices=("all", *MODEL_REPOS.keys()), default="all")
    p.add_argument("--suite", default="5tasks")
    p.add_argument("--setting", choices=PUBLIC_SETTINGS, default="reforge_free")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--require-raw", action="store_true")
    p.add_argument("--require-processed", action="store_true")
    p.add_argument("--require-assisted", action="store_true")
    p.add_argument("--json", action="store_true")
    return p.parse_args()


def verify_one(model_key: str, args: argparse.Namespace, data: Path) -> list[str]:
    errors: list[str] = []
    if args.require_raw:
        err = check_path(data / "raw", "raw benchmark data")
        if err:
            errors.append(err)
    if args.require_processed:
        err = check_path(data / "processed", "processed benchmark data")
        if err:
            errors.append(err)

    manifest_dir = data / "manifests" / model_key / args.suite
    err = check_path(manifest_dir, f"{model_key} manifest directory")
    if err:
        errors.append(err)

    require_assisted = args.require_assisted or args.setting == "reforge_assisted"
    if require_assisted:
        assisted_dir = data / "assisted_grams" / model_key / args.suite / f"seed{args.seed}"
        err = check_path(assisted_dir, f"{model_key} assisted grams seed{args.seed}")
        if err:
            errors.append(err)
        ready = assisted_dir / "READY.json"
        err = check_path(ready, f"{model_key} assisted readiness marker", should_be_dir=False)
        if err:
            errors.append(err)
    return errors


def main() -> int:
    args = parse_args()
    root = resolve_root_arg(args.root)
    data = data_root(root, args.data_root)
    model_keys = list(MODEL_REPOS) if args.model_key == "all" else [args.model_key]
    errors: list[str] = []
    for model_key in model_keys:
        errors.extend(verify_one(model_key, args, data))

    payload = {
        "ok": not errors,
        "data_root": str(data),
        "model_keys": model_keys,
        "setting": args.setting,
        "seed": args.seed,
        "errors": errors,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif errors:
        print("Data verification failed:")
        for err in errors:
            print(f"  - {err}")
    else:
        print(f"Data verification OK: {data}")

    if errors:
        raise SetupError("data verification failed")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SetupError as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(2)
