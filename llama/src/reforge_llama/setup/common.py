#!/usr/bin/env python3
"""Shared setup constants and path helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

MODEL_REPOS = {
    "llama32_3b": "meta-llama/Llama-3.2-3B",
    "llama31_8b": "meta-llama/Llama-3.1-8B",
}

ANCHOR_ASSET_REPOS = {
    "llama32_3b": "bmmv-9x2q7/bmm-llama-3.2-3b-5tasks-assets",
    "llama31_8b": "bmmv-9x2q7/bmm-llama-3.1-8b-5tasks-assets",
}
ANCHOR_ASSET_REPO_TYPE = "model"

TASKS_5 = ("instruction", "math", "coding", "safety", "multilingual")
PUBLIC_SETTINGS = ("reforge_free", "reforge_assisted")
METHODS = ("pretrained", "ta", "ties", "regmean", "tsv", "wudi", "iso_cts")


class SetupError(RuntimeError):
    """Raised for clear setup failures."""


def package_root() -> Path:
    env_root = os.environ.get("REFORGE_LLAMA_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[3]


def resolve_root_arg(raw: str | None) -> Path:
    return Path(raw).expanduser().resolve() if raw else package_root()


def asset_root(root: Path, raw: str | None = None) -> Path:
    value = raw or os.environ.get("REFORGE_LLAMA_ASSET_ROOT")
    return Path(value).expanduser().resolve() if value else root / "assets"


def data_root(root: Path, raw: str | None = None) -> Path:
    value = raw or os.environ.get("REFORGE_LLAMA_DATA_ROOT")
    return Path(value).expanduser().resolve() if value else root / "data"


def cache_root(root: Path, raw: str | None = None) -> Path:
    value = raw or os.environ.get("REFORGE_LLAMA_CACHE_ROOT")
    return Path(value).expanduser().resolve() if value else root / "artifacts" / "cache"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise SetupError(f"Expected JSON object in {path}")
    return data


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def check_path(path: Path, label: str, *, should_be_dir: bool = True) -> str | None:
    if not path.exists():
        return f"missing {label}: {path}"
    if should_be_dir and not path.is_dir():
        return f"{label} is not a directory: {path}"
    if not should_be_dir and not path.is_file():
        return f"{label} is not a file: {path}"
    return None
