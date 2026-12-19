"""Input identities for immutable experiment assets and atomic cache receipts."""
import hashlib
import json
import os
from pathlib import Path


def file_identity(path):
    p = Path(path).resolve()
    s = p.stat()
    return {"path": str(p), "size": s.st_size, "mtime_ns": s.st_mtime_ns,
            "ctime_ns": s.st_ctime_ns, "inode": s.st_ino}


def directory_identity(root):
    root = Path(root).resolve()
    records = []
    for parent, dirs, names in os.walk(root, followlinks=True):
        dirs.sort()
        for name in sorted(names):
            p = Path(parent) / name
            if p.is_file():
                records.append(file_identity(p))
    encoded = json.dumps(records, sort_keys=True).encode()
    return {"root": str(root), "file_count": len(records),
            "stat_manifest_sha256": hashlib.sha256(encoded).hexdigest()}


def checkpoint_identity(model_location, model):
    return directory_identity(Path(model_location) / model)
