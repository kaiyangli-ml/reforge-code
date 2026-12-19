#!/usr/bin/env python3
from __future__ import annotations

import argparse
import fcntl
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.utils.cache_identity import checkpoint_identity, directory_identity, file_identity

from src.datasets.common import maybe_dictionarize  # noqa: E402
from src.datasets.registry import get_dataset  # noqa: E402
from src.models.modeling import ImageEncoder  # noqa: E402
from src.utils.anchor_utils import (  # noqa: E402
    build_task_vectors,
    get_activation_layer_name,
    get_module_type,
    get_selected_module_keys,
)
from src.utils.raw_activation_utils import (  # noqa: E402
    InputActivationCollector,
    build_exact_shot_loader,
    sample_train_indices,
)
from src.utils.variables_and_paths import DATASETS_8, get_finetuned_path  # noqa: E402


def parse_csv(raw: str, cast=str) -> list[Any]:
    values = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            values.append(cast(part))
    return values


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def dtype_from_name(name: str) -> torch.dtype:
    normalized = str(name).strip().lower()
    if normalized in {"fp32", "float32"}:
        return torch.float32
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    raise ValueError(f"Unsupported sigma dtype: {name}")


def safe_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(path)


class SigmaCollector(InputActivationCollector):
    def __init__(self, layer_to_key: dict[str, str], store_dtype: torch.dtype):
        self.layer_to_key = layer_to_key
        self.store_dtype = store_dtype
        self.sums: dict[str, torch.Tensor] = {}
        self.counts: dict[str, int] = {}
        self.handles = []

    def _accumulate(self, layer_name: str, tensor: torch.Tensor) -> None:
        key = self.layer_to_key.get(layer_name)
        if key is None or not torch.is_tensor(tensor):
            return
        x = tensor.detach().float().reshape(-1, tensor.shape[-1])
        if x.numel() == 0:
            return
        sigma_sum = x.T.matmul(x).cpu()
        if key not in self.sums:
            self.sums[key] = sigma_sum
            self.counts[key] = int(x.shape[0])
        else:
            self.sums[key].add_(sigma_sum)
            self.counts[key] += int(x.shape[0])

    def _pre_hook(self, layer_name: str):
        def fn(_module, inputs):
            if inputs:
                self._accumulate(layer_name, inputs[0])

        return fn

    def _append(self, key, x):
        self._accumulate(key, x)

    def register(self, model: torch.nn.Module) -> None:
        super().register(model)

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def finalize(self, expected_keys: list[str]) -> dict[str, torch.Tensor]:
        missing = [key for key in expected_keys if key not in self.sums]
        if missing:
            raise RuntimeError(f"Missing activation covariances for {len(missing)} keys; first={missing[:3]}")
        sigmas = {}
        for key in expected_keys:
            count = max(int(self.counts[key]), 1)
            sigmas[key] = (self.sums[key] / count).to(self.store_dtype).cpu()
        return sigmas


def build_finetuned_encoder(model_name: str, dataset_name: str, model_location: str, device: str) -> ImageEncoder:
    checkpoint_path = get_finetuned_path(model_location, dataset_name, model_name)
    image_encoder = ImageEncoder.load(model_name, checkpoint_path)
    return image_encoder.to(device).eval()


def collect_dataset_sigmas(
    *,
    model_name: str,
    dataset_name: str,
    selected_keys: list[str],
    layer_to_key: dict[str, str],
    shot: int,
    seed: int,
    batch_size: int,
    num_workers: int,
    data_location: str,
    model_location: str,
    device: str,
    store_dtype: torch.dtype,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    print(f"[Act Cache] collecting {dataset_name}: shot={shot} seed={seed}", flush=True)
    image_encoder = build_finetuned_encoder(model_name, dataset_name, model_location, device)
    dataset = get_dataset(
        dataset_name,
        image_encoder.val_preprocess,
        location=data_location,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    indices = sample_train_indices(dataset.train_dataset, shot=shot, seed=seed)
    effective_workers = num_workers
    if type(dataset.train_dataset).__name__ == "HFStanfordCars":
        effective_workers = 0
    loader = build_exact_shot_loader(
        dataset.train_dataset,
        indices=indices,
        batch_size=batch_size,
        num_workers=effective_workers,
    )

    collector = SigmaCollector(layer_to_key=layer_to_key, store_dtype=store_dtype)
    collector.register(image_encoder)
    num_seen = 0
    num_batches = len(loader)
    with torch.no_grad():
        for batch_index, batch in enumerate(loader, start=1):
            data = maybe_dictionarize(batch)
            images = data["images"].to(device, non_blocking=True)
            _ = image_encoder(images)
            num_seen += int(images.shape[0])
            print(
                f"[Act Cache] {dataset_name}: batch {batch_index}/{num_batches}, "
                f"seen {num_seen}/{shot}",
                flush=True,
            )
    collector.remove()
    sigmas = collector.finalize(selected_keys)

    del image_encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return sigmas, {
        "dataset": dataset_name,
        "train_size": len(dataset.train_dataset),
        "num_seen": num_seen,
        "sampled_indices": [int(index) for index in indices],
        "num_layers": len(sigmas),
    }


def cache_is_valid(cache_path: Path, manifest_path: Path, expected: dict[str, Any]) -> bool:
    if not cache_path.exists() or not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if manifest.get("payload_identity") != file_identity(cache_path):
        return False
    for key, value in expected.items():
        if manifest.get(key) != value:
            return False
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare REFORGE assisted activation covariance cache.")
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--datasets", default=",".join(DATASETS_8))
    parser.add_argument("--shot", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--data-location", default="datasets")
    parser.add_argument("--model-location", default="assets/checkpoints")
    parser.add_argument("--sigma-cache-path", required=True)
    parser.add_argument("--manifest-path", default="")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--sigma-dtype", default=os.getenv("REFORGE_ACT_SIGMA_DTYPE", "fp32"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _main() -> int:
    args = parse_args()
    datasets = parse_csv(args.datasets, str)
    setup_seed(args.seed)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    store_dtype = dtype_from_name(args.sigma_dtype)
    cache_path = Path(args.sigma_cache_path).expanduser().resolve()
    manifest_path = (
        Path(args.manifest_path).expanduser().resolve()
        if args.manifest_path
        else cache_path.with_name("sample_manifest.json")
    )

    expected_manifest = {
        "schema": "true_projection_input_v2",
        "complete": True,
        "model_identity": checkpoint_identity(args.model_location, args.model),
        "data_identity": directory_identity(args.data_location),
        "model": args.model,
        "datasets": datasets,
        "shot": int(args.shot),
        "seed": int(args.seed),
        "sigma_dtype": str(args.sigma_dtype).strip().lower(),
    }
    if not args.force and cache_is_valid(cache_path, manifest_path, expected_manifest):
        print(f"[Act Cache] found valid sigma cache: {cache_path}", flush=True)
        return 0

    print("[Act Cache] building assisted sigma cache", flush=True)
    print(f"[Act Cache] model={args.model}", flush=True)
    print(f"[Act Cache] datasets={datasets}", flush=True)
    print(f"[Act Cache] shot={args.shot} seed={args.seed}", flush=True)
    print(f"[Act Cache] device={device} sigma_dtype={args.sigma_dtype}", flush=True)
    print(f"[Act Cache] output={cache_path}", flush=True)

    task_vectors, _ = build_task_vectors(args.model, datasets, args.model_location)
    selected_keys = get_selected_module_keys(task_vectors[0].vector)
    layer_to_key = {get_activation_layer_name(key): key for key in selected_keys}
    cached_merge_inputs = {
        key: {
            "vectors": torch.stack([task_vector.vector[key] for task_vector in task_vectors]).cpu(),
            "sigmas": [],
            "module_type": get_module_type(key),
        }
        for key in selected_keys
    }
    manifest = {
        **expected_manifest,
        "batch_size": int(args.batch_size),
        "num_workers": int(args.num_workers),
        "data_location": str(Path(args.data_location).expanduser().resolve()),
        "model_location": str(Path(args.model_location).expanduser().resolve()),
        "sigma_cache_path": str(cache_path),
        "selected_module_count": len(selected_keys),
        "datasets_detail": [],
    }

    for dataset_index, dataset_name in enumerate(datasets, start=1):
        print(f"[Act Cache] dataset {dataset_index}/{len(datasets)}: {dataset_name}", flush=True)
        sigmas, detail = collect_dataset_sigmas(
            model_name=args.model,
            dataset_name=dataset_name,
            selected_keys=selected_keys,
            layer_to_key=layer_to_key,
            shot=args.shot,
            seed=args.seed,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            data_location=args.data_location,
            model_location=args.model_location,
            device=device,
            store_dtype=store_dtype,
        )
        for key in selected_keys:
            cached_merge_inputs[key]["sigmas"].append(sigmas[key])
        manifest["datasets_detail"].append(detail)
        save_json(manifest_path.with_suffix(".progress.json"), {**manifest, "complete": False})

    safe_torch_save(cached_merge_inputs, cache_path)
    manifest["payload_identity"] = file_identity(cache_path)
    save_json(manifest_path, manifest)
    print(f"[Act Cache] saved sigma cache: {cache_path}", flush=True)
    print(f"[Act Cache] saved manifest: {manifest_path}", flush=True)
    return 0


def main() -> int:
    args = parse_args()
    lock_path = Path(args.sigma_cache_path).expanduser().resolve().with_suffix(".build.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _main()


if __name__ == "__main__":
    raise SystemExit(main())
