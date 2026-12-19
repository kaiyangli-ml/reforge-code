import gc
import os
import time
from pathlib import Path

import torch
from tqdm import tqdm

from .merger import Merger


def _is_excluded_key(name: str) -> bool:
    lname = name.lower()
    return "embed" in lname or "lm_head" in lname


def _is_tsv_2d_key(name: str, tensor: torch.Tensor) -> bool:
    return (not _is_excluded_key(name)) and tensor.dim() == 2 and name.endswith(".weight")


def _resolve_tsv_device() -> str:
    env_device = os.environ.get("TSV_MERGE_DEVICE", "").strip()
    if env_device:
        if env_device.startswith("cuda") and not torch.cuda.is_available():
            print("[TSV] TSV_MERGE_DEVICE requests CUDA, but CUDA unavailable; fallback to cpu.")
            return "cpu"
        return env_device
    return "cpu"


def _running_mean_delta(base_w: torch.Tensor, ft_sds, key: str) -> torch.Tensor:
    out = None
    for i, ft_sd in enumerate(ft_sds):
        delta = ft_sd[key].detach().cpu().float() - base_w
        if i == 0:
            out = delta.clone()
        else:
            out.add_((delta - out) / float(i + 1))
    return out


def _truncated_svd(mat: torch.Tensor, keep: int):
    rank = min(mat.shape[0], mat.shape[1])
    k = min(int(keep), int(rank))
    if k <= 0:
        raise ValueError(f"Invalid keep={keep} for shape={tuple(mat.shape)}")

    # Full SVD on large LLM matrices is very slow; lowrank SVD keeps TSV behavior
    # while making smoke and grid-search runs feasible.
    if rank > 2048:
        u, s, v = torch.svd_lowrank(mat, q=k, niter=2)
        vh = v.T
        return u[:, :k], s[:k], vh[:k, :]

    u, s, vh = torch.linalg.svd(mat, full_matrices=False)
    return u[:, :k], s[:k], vh[:k, :]


def _solve_tsv_delta(base_w: torch.Tensor, ft_sds, key: str, k: int, device: str) -> torch.Tensor:
    rows, cols = base_w.shape
    keep = min(int(k), int(rows), int(cols))
    if keep <= 0:
        raise ValueError(f"Invalid keep={keep} for key={key}, shape={tuple(base_w.shape)}")

    num_tasks = len(ft_sds)
    base_w = base_w.to(device=device, dtype=torch.float32)
    sum_u = torch.zeros((rows, keep * num_tasks), dtype=torch.float32, device=device)
    sum_s = torch.zeros((keep * num_tasks,), dtype=torch.float32, device=device)
    sum_v = torch.zeros((keep * num_tasks, cols), dtype=torch.float32, device=device)

    for task_idx, ft_sd in enumerate(ft_sds):
        delta = ft_sd[key].detach().to(device=device, dtype=torch.float32) - base_w
        u, s, vh = _truncated_svd(delta, keep)
        s0, s1 = task_idx * keep, (task_idx + 1) * keep
        sum_u[:, s0:s1] = u
        sum_s[s0:s1] = s
        sum_v[s0:s1, :] = vh
        del delta, u, s, vh

    u_u, _, v_u = torch.linalg.svd(sum_u, full_matrices=False)
    u_v, _, v_v = torch.linalg.svd(sum_v, full_matrices=False)
    merged = torch.linalg.multi_dot((u_u, v_u, torch.diag(sum_s), u_v, v_v))
    return merged.detach().cpu()


def _cache_key_name(key: str) -> str:
    return key.replace("/", "__").replace(".", "_")


def _resolve_tsv_cache_root(save_path: str) -> Path:
    # Optional override for cross-run cache reuse.
    env_root = os.environ.get("TSV_DELTA_CACHE_DIR", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    # Default: run-local cache under the merged model group directory.
    return Path(save_path).resolve().parent / "_tsv_delta_cache"


def _wait_for_cache_file(cache_file: Path, lock_file: Path, wait_timeout_sec: int = 21600) -> None:
    start = time.time()
    while lock_file.exists():
        if cache_file.exists():
            return
        # stale lock cleanup
        if (time.time() - start) > wait_timeout_sec:
            try:
                lock_file.unlink()
                return
            except OSError:
                pass
        time.sleep(2.0)


def _load_or_compute_tsv_delta(
    cache_file: Path,
    base_w: torch.Tensor,
    ft_sds,
    key: str,
    k: int,
    device: str,
) -> torch.Tensor:
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    if cache_file.exists():
        return torch.load(cache_file, map_location="cpu")

    lock_file = cache_file.with_suffix(cache_file.suffix + ".lock")

    while True:
        try:
            fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            is_owner = True
        except FileExistsError:
            is_owner = False

        if is_owner:
            try:
                # Another process might have finished while we were creating lock.
                if cache_file.exists():
                    return torch.load(cache_file, map_location="cpu")
                merged_delta = _solve_tsv_delta(base_w, ft_sds, key, k=k, device=device)
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                tmp_file = cache_file.with_suffix(cache_file.suffix + f".tmp_{os.getpid()}")
                torch.save(merged_delta, tmp_file)
                os.replace(tmp_file, cache_file)
                return merged_delta
            finally:
                try:
                    lock_file.unlink()
                except OSError:
                    pass

        _wait_for_cache_file(cache_file, lock_file)
        if cache_file.exists():
            return torch.load(cache_file, map_location="cpu")


class TSV(Merger):
    def __init__(self, base_model, ft_models, save_path):
        super().__init__(base_model, ft_models, save_path)

    def merge(self, **kwargs):
        alpha = float(kwargs.get("scaling_coef", 1.0))
        k = int(kwargs.get("k", 64))
        layer_limit = kwargs.get("layer_limit", None)
        layer_limit = int(layer_limit) if layer_limit is not None else None
        device = _resolve_tsv_device()
        print(f"[TSV] merge_device={device}")

        base_sd = self.base_model.state_dict()
        ft_sds = [m.state_dict() for m in self.ft_ckpts]
        out_sd = {}

        keys = list(base_sd.keys())
        if layer_limit is not None and layer_limit > 0:
            tsv_keys = sorted([k0 for k0 in keys if _is_tsv_2d_key(k0, base_sd[k0])])[:layer_limit]
            tsv_key_set = set(tsv_keys)
        else:
            tsv_key_set = set(k0 for k0 in keys if _is_tsv_2d_key(k0, base_sd[k0]))

        cache_root = _resolve_tsv_cache_root(self.save_path)
        layer_scope = "all" if not layer_limit or layer_limit <= 0 else f"top{layer_limit}"
        cache_ns = cache_root / f"k_{k}" / f"layers_{layer_scope}"
        print(f"[TSV] cache_root={cache_ns}")

        for key in tqdm(keys, desc=f"TSV(k={k}, alpha={alpha})"):
            base_w = base_sd[key].detach().cpu().float()

            if _is_excluded_key(key):
                out_sd[key] = base_sd[key].detach().cpu().clone()
                continue

            if key in tsv_key_set:
                cache_file = cache_ns / f"{_cache_key_name(key)}.pt"
                merged_delta = _load_or_compute_tsv_delta(
                    cache_file=cache_file,
                    base_w=base_w,
                    ft_sds=ft_sds,
                    key=key,
                    k=k,
                    device=device,
                )
            else:
                merged_delta = _running_mean_delta(base_w, ft_sds, key)
            out_sd[key] = (base_w + alpha * merged_delta).to(dtype=base_sd[key].dtype)
            del base_w, merged_delta
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

        self.base_model.load_state_dict(out_sd, strict=False)
        self.base_model.save_pretrained(self.save_path)
        self.tokenizer.save_pretrained(self.save_path)
