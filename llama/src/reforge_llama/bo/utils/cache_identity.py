"""Cache identities bound to actual local checkpoint revisions and Gram files."""
import json
from pathlib import Path


def file_identity(path):
    p = Path(path).resolve()
    s = p.stat()
    return [str(p), s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino]


def model_identity(model):
    p = Path(model)
    if not p.is_dir():
        from huggingface_hub import snapshot_download
        p = Path(snapshot_download(str(model), local_files_only=True))
    files = sorted(q for q in p.iterdir() if q.is_file() and
                   (q.suffix in {".json", ".safetensors", ".bin", ".model"}))
    return [file_identity(q) for q in files]


def cache_identity(cfg):
    from reforge_llama.merging.main import get_ft_ckpts
    grams = []
    if cfg.setting == "reforge_assisted":
        grams = [file_identity(p) for p in sorted(Path(cfg.gram_dir).glob(f"*_{cfg.gram_shot}_shot_gram.pkl"))]
    return {"schema": "reforge_cache_v2_zero_anchor_fixed", "setting": cfg.setting,
            "base": model_identity(cfg.base_model), "anchor": model_identity(cfg.anchor_model_path),
            "tasks": cfg.task_names, "experts": [model_identity(p) for p in get_ft_ckpts(cfg.base_model, cfg.task_names)],
            "grams": grams, "dtype": cfg.cache_dtype, "qkv_gram": "concatenated"}


def write_json_atomic(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    tmp.replace(path)
