#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    import yaml
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "Missing dependency: PyYAML. Install it with `pip install pyyaml` "
        "or create the conda environment from environment.yml."
    ) from exc


REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {config_path}")
    data["_config_path"] = str(config_path)
    return data


def env_or_default(config: dict[str, Any], key: str) -> Path:
    paths = config.get("paths", {})
    env_name = paths.get(f"{key}_env")
    default_value = paths.get(f"default_{key}")
    raw = os.getenv(env_name, "").strip() if env_name else ""
    value = raw or default_value
    if not value:
        raise ValueError(f"Missing path for {key}")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def data_root(config: dict[str, Any]) -> Path:
    return env_or_default(config, "data_root")


def asset_root(config: dict[str, Any]) -> Path:
    return env_or_default(config, "asset_root")


def output_root(config: dict[str, Any]) -> Path:
    return env_or_default(config, "output_root")


def task_names(config: dict[str, Any]) -> list[str]:
    tasks = config.get("tasks", {}).get("names", [])
    if not isinstance(tasks, list) or not all(isinstance(item, str) for item in tasks):
        raise ValueError("Config field tasks.names must be a list of strings.")
    return tasks


def task_val_name(task: str) -> str:
    return f"{task}Val"


def asset_paths(config: dict[str, Any], root: Path | None = None) -> list[tuple[str, Path, bool]]:
    root = root or asset_root(config)
    assets = config.get("assets", {})
    paths: list[tuple[str, Path, bool]] = []

    anchor = assets.get("anchor", {})
    anchor_path = str(anchor.get("path", "")).strip()
    anchor_load_mode = str(anchor.get("load_mode", "")).strip().lower()
    pseudo_anchor = anchor_load_mode == "zero" or anchor_path in {
        "pretrained",
        "zero",
        "zero_anchor",
    }
    if anchor_path and not pseudo_anchor:
        paths.append(("anchor", root / anchor_path, bool(anchor.get("required", True))))

    zeroshot = assets.get("zeroshot", {})
    if zeroshot.get("path"):
        paths.append(("zeroshot", root / zeroshot["path"], bool(zeroshot.get("required", True))))

    finetuned = assets.get("finetuned", {})
    finetuned_template = finetuned.get("template", "")
    if finetuned_template:
        for task in task_names(config):
            rel = finetuned_template.format(dataset=task)
            paths.append((f"finetuned:{task}", root / rel, bool(finetuned.get("required", True))))

    heads = assets.get("heads", {})
    heads_template = heads.get("template", "")
    if heads_template:
        for task in task_names(config):
            rel = heads_template.format(dataset=task)
            paths.append((f"head:{task}", root / rel, bool(heads.get("required", True))))

    return paths


def legacy_root(config: dict[str, Any]) -> Path:
    runner = config.get("runner", {})
    env_name = runner.get("legacy_source_root_env", "REFORGE_LEGACY_SOURCE_ROOT")
    raw = os.getenv(env_name, "").strip() or runner.get("default_legacy_source_root", "")
    return Path(raw).expanduser()


def legacy_python(config: dict[str, Any]) -> str:
    runner = config.get("runner", {})
    env_name = runner.get("python_env", "PYTHON_BIN")
    return os.getenv(env_name, "").strip() or "python"


def print_check(label: str, ok: bool, detail: str) -> None:
    status = "OK" if ok else "MISSING"
    print(f"[{status}] {label}: {detail}", flush=True)
