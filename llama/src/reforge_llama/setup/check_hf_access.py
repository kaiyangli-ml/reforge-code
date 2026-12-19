#!/usr/bin/env python3
"""Lightweight Hugging Face access preflight for REFORGE Llama reviewers."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .common import ANCHOR_ASSET_REPOS, METHODS, MODEL_REPOS, TASKS_5, SetupError


@dataclass
class Check:
    label: str
    ok: bool
    detail: str


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-base-models", action="store_true")
    p.add_argument("--skip-finetunes", action="store_true")
    p.add_argument("--skip-anchor-assets", action="store_true")
    p.add_argument(
        "--local-base-model",
        action="append",
        default=[],
        metavar="MODEL_KEY=PATH",
        help="Use a local base model directory for a model key, for example llama32_3b=/models/Llama-3.2-3B.",
    )
    p.add_argument("--json", action="store_true")
    return p.parse_args()


def local_base_models(entries: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for entry in entries:
        if "=" not in entry:
            raise SetupError(f"--local-base-model expects MODEL_KEY=PATH, got: {entry}")
        key, raw_path = entry.split("=", 1)
        if key not in MODEL_REPOS:
            raise SetupError(f"unknown model key in --local-base-model: {key}")
        out[key] = Path(raw_path).expanduser().resolve()
    return out


def check_local_model(model_key: str, path: Path) -> Check:
    config_path = path / "config.json"
    if not path.is_dir():
        return Check(f"{model_key} local base", False, f"missing directory: {path}")
    if not config_path.is_file():
        return Check(f"{model_key} local base", False, f"missing config.json: {config_path}")
    return Check(f"{model_key} local base", True, str(config_path))


def download_config(repo_id: str, label: str, target_root: Path) -> Check:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        return Check(label, False, f"huggingface_hub is not installed: {exc}")
    try:
        target = target_root / repo_id.replace("/", "__")
        path = hf_hub_download(repo_id=repo_id, filename="config.json", local_dir=str(target))
    except Exception as exc:  # noqa: BLE001 - show gated/auth errors directly.
        return Check(label, False, f"{type(exc).__name__}: {str(exc).replace(chr(10), ' ')[:700]}")
    return Check(label, True, path)


def check_anchor_repo(model_key: str, repo_id: str) -> list[Check]:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        return [Check(f"{model_key} anchor repo", False, f"huggingface_hub is not installed: {exc}")]

    try:
        info = HfApi().model_info(repo_id)
    except Exception as exc:  # noqa: BLE001
        return [Check(f"{model_key} anchor repo", False, f"{type(exc).__name__}: {exc}")]

    files = {s.rfilename for s in info.siblings}
    checks = [Check(f"{model_key} anchor repo", True, f"{repo_id}: {len(files)} files")]
    for method in METHODS:
        if method == "pretrained":
            continue
        prefix = f"anchors/{method}/"
        method_files = [f for f in files if f.startswith(prefix)]
        required = {
            f"{prefix}config.json",
            f"{prefix}model.safetensors.index.json",
        }
        missing = sorted(required - files)
        shards = [f for f in method_files if f.endswith(".safetensors")]
        has_tokenizer = any(Path(f).name.startswith("tokenizer") for f in method_files)
        if missing or not shards or not has_tokenizer:
            problems = []
            if missing:
                problems.append(f"missing {missing}")
            if not shards:
                problems.append("missing safetensors shards")
            if not has_tokenizer:
                problems.append("missing tokenizer files")
            checks.append(Check(f"{model_key} anchor {method}", False, "; ".join(problems)))
        else:
            checks.append(Check(f"{model_key} anchor {method}", True, f"{len(shards)} shard files"))
    return checks


def main() -> int:
    args = parse_args()
    local_bases = local_base_models(args.local_base_model)
    checks: list[Check] = []
    tmp_root = Path(tempfile.mkdtemp(prefix="reforge_hf_preflight_"))
    try:
        if not args.skip_base_models:
            for model_key, repo_id in MODEL_REPOS.items():
                if model_key in local_bases:
                    checks.append(check_local_model(model_key, local_bases[model_key]))
                else:
                    checks.append(download_config(repo_id, f"{model_key} base model", tmp_root))

        if not args.skip_finetunes:
            for model_key, repo_id in MODEL_REPOS.items():
                base_name = repo_id.rsplit("/", 1)[1]
                for task in TASKS_5:
                    finetune_repo = f"MergeBench/{base_name}_{task}"
                    checks.append(download_config(finetune_repo, f"{model_key} finetune {task}", tmp_root))

        if not args.skip_anchor_assets:
            for model_key, repo_id in ANCHOR_ASSET_REPOS.items():
                checks.extend(check_anchor_repo(model_key, repo_id))
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    payload = {
        "ok": all(check.ok for check in checks),
        "checks": [check.__dict__ for check in checks],
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for check in checks:
            status = "OK" if check.ok else "FAIL"
            print(f"[{status}] {check.label}: {check.detail}")

    if not payload["ok"]:
        raise SetupError("Hugging Face preflight failed")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SetupError as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(2)
