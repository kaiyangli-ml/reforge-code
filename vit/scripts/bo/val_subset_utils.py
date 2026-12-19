#!/usr/bin/env python3
import hashlib
import json
import math
import time
from pathlib import Path

import torch


def _stable_seed(*parts):
    raw = "::".join(str(part) for part in parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % (2**63)


def _atomic_json_dump(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    tmp_path.replace(path)


def normalize_val_fraction(value):
    fraction = float(value)
    if fraction > 1.0:
        fraction = fraction / 100.0
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"val_fraction must be in (0, 1] or (0, 100], got {value}")
    return fraction


def val_fraction_tag(value):
    fraction = normalize_val_fraction(value)
    percent = int(round(fraction * 100))
    return f"val{percent}"


def apply_val_fraction_subset(
    global_gpu_envs,
    datasets,
    val_fraction,
    *,
    model,
    task_count,
    seed,
    val_subset_seed=None,
    manifest_path=None,
):
    """Subset cached validation tensors in-place and return a reproducibility manifest."""
    fraction = normalize_val_fraction(val_fraction)
    dataset_names = list(datasets)
    gpu_ids = sorted(global_gpu_envs)
    if not gpu_ids:
        raise ValueError("global_gpu_envs is empty; cannot subset validation cache.")

    base_seed = int(seed if val_subset_seed is None else val_subset_seed)
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": model,
        "task_count": int(task_count),
        "val_fraction": fraction,
        "val_fraction_percent": int(round(fraction * 100)),
        "val_subset_seed": base_seed,
        "index_generation": "sha256(model, task_count, val_subset_seed, val_fraction_percent, dataset_name) -> torch.randperm",
        "datasets": {},
    }

    first_gpu = gpu_ids[0]
    indices_by_dataset = {}
    for dataset_name in dataset_names:
        payload = global_gpu_envs[first_gpu]["data"][dataset_name]
        num_examples = int(payload["labels"].size(0))
        selected = num_examples if fraction >= 1.0 else max(1, int(math.floor(num_examples * fraction)))
        seed_for_dataset = _stable_seed(
            model,
            int(task_count),
            base_seed,
            int(round(fraction * 100)),
            dataset_name,
        )
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed_for_dataset)
        indices = torch.randperm(num_examples, generator=generator)[:selected]
        indices_by_dataset[dataset_name] = indices
        manifest["datasets"][dataset_name] = {
            "original_count": num_examples,
            "selected_count": selected,
            "seed": seed_for_dataset,
        }

    for gpu_id in gpu_ids:
        for dataset_name, cpu_indices in indices_by_dataset.items():
            payload = global_gpu_envs[gpu_id]["data"][dataset_name]
            images = payload["images"]
            labels = payload["labels"]
            indices = cpu_indices.to(images.device)
            payload["images"] = images.index_select(0, indices)
            payload["labels"] = labels.index_select(0, indices.to(labels.device))

    if manifest_path is not None:
        _atomic_json_dump(manifest_path, manifest)
    return manifest
