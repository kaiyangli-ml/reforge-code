"""Path helpers for release-friendly REFORGE Llama BO defaults."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def llama_root() -> Path:
    """Return the REFORGE Llama package root."""
    env = os.environ.get("REFORGE_LLAMA_ROOT", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[3]


def src_root() -> Path:
    return Path(os.environ.get("REFORGE_LLAMA_SRC_ROOT", str(llama_root() / "src"))).resolve()


def ensure_src_on_path() -> Path:
    """Make the package source root importable for subprocess-style launches."""
    src = src_root()
    s = str(src)
    if s not in sys.path:
        sys.path.insert(0, s)
    return llama_root()


def output_root(setting: str) -> Path:
    return llama_root() / "outputs" / "bo" / setting


def cache_root(setting: str) -> Path:
    return llama_root() / "artifacts" / "cache" / "bo" / setting


def default_gram_dir() -> Path:
    return llama_root() / "artifacts" / "cache" / "grams"


def resolve_under_root(path: str | os.PathLike[str] | None, default: Path) -> Path:
    """Resolve user paths relative to the REFORGE Llama root."""
    if path is None:
        return default.resolve()
    p = Path(path).expanduser()
    if p.is_absolute():
        return p.resolve()
    return (llama_root() / p).resolve()


def prepend_pythonpath(env: dict[str, str]) -> dict[str, str]:
    """Return env with REFORGE Llama src prepended to PYTHONPATH."""
    out = dict(env)
    src = str(src_root())
    cur = out.get("PYTHONPATH", "")
    parts = [p for p in cur.split(os.pathsep) if p]
    if src not in parts:
        parts.insert(0, src)
    out["PYTHONPATH"] = os.pathsep.join(parts)
    out.setdefault("REFORGE_LLAMA_ROOT", str(llama_root()))
    return out
