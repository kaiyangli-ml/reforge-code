#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from config_utils import asset_paths, asset_root, legacy_root, load_config, print_check, task_names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify REFORGE ViT asset files.")
    parser.add_argument("--config", default="configs/vit_b_32/8tasks/free_ta.yaml")
    parser.add_argument("--asset-root", default="")
    parser.add_argument("--show-legacy-hints", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    root = Path(args.asset_root).expanduser().resolve() if args.asset_root else asset_root(config)
    missing_required = []

    print(f"[Assets] config={config['_config_path']}")
    print(f"[Assets] asset_root={root}")
    print(f"[Assets] tasks={','.join(task_names(config))}")

    for label, path, required in asset_paths(config, root):
        ok = path.exists()
        print_check(label, ok, str(path))
        if required and not ok:
            missing_required.append((label, path))

    if missing_required and args.show_legacy_hints:
        legacy = legacy_root(config)
        print(f"\n[Hint] A legacy source root is configured as: {legacy}")
        print("[Hint] On the development server you can stage symlinks with:")
        print(f"       bash scripts/setup/download_assets.sh --from-legacy {legacy}")

    if missing_required:
        print("\n[Assets] Missing required files:")
        for label, path in missing_required:
            print(f"  - {label}: {path}")
        return 1

    print("[Assets] all required files are present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

