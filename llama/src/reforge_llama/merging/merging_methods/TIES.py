import hashlib
import gc
import os
import time
from pathlib import Path

import torch

from .merger import Merger
from .ties_merging_utils import *
from .utils import *


def _safe_tag(x) -> str:
    s = str(x)
    return s.replace("/", "_").replace(" ", "_")


def _resolve_ties_cache_root(save_path: str) -> Path:
    env_root = os.environ.get("TIES_VECTOR_CACHE_DIR", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(save_path).resolve().parent / "_ties_vector_cache"


def _model_id(model) -> str:
    return getattr(model, "name_or_path", "unknown")


def _cache_file_for_k(save_path: str, base_model_name: str, ft_models, merge_func: str, k_value) -> Path:
    root = _resolve_ties_cache_root(save_path)
    signature = "|".join([base_model_name] + [_model_id(m) for m in ft_models])
    sig = hashlib.md5(signature.encode("utf-8")).hexdigest()[:12]
    fname = f"ties_unit_vec_merge_{_safe_tag(merge_func)}_k_{_safe_tag(k_value)}.pt"
    return root / sig / fname


def _wait_lock_release(cache_file: Path, lock_file: Path, timeout_sec: int = 21600) -> None:
    start = time.time()
    while lock_file.exists():
        if cache_file.exists():
            return
        if time.time() - start > timeout_sec:
            try:
                lock_file.unlink()
                return
            except OSError:
                pass
        time.sleep(2.0)


class TIES(Merger):
    def __init__(self, base_model, ft_models, save_path):
        super().__init__(base_model, ft_models, save_path)

    def _compute_unit_task_vector(self, k_value, merge_func):
        task_vectors = [get_task_vector(ft_model, self.base_model) for ft_model in self.ft_ckpts]
        merged_tv = ties_merging(
            torch.stack(task_vectors),
            reset_thresh=k_value,
            merge_func=merge_func,
        )
        del task_vectors
        gc.collect()
        return merged_tv.detach().cpu()

    def _load_or_compute_unit_task_vector(self, k_value, merge_func):
        cache_file = _cache_file_for_k(
            save_path=self.save_path,
            base_model_name=self.base_model_name,
            ft_models=self.ft_ckpts,
            merge_func=merge_func,
            k_value=k_value,
        )
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        lock_file = cache_file.with_suffix(cache_file.suffix + ".lock")

        if cache_file.exists():
            print(f"[TIES] reuse cached unit vector: {cache_file}")
            return torch.load(cache_file, map_location="cpu")

        while True:
            try:
                fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                is_owner = True
            except FileExistsError:
                is_owner = False

            if is_owner:
                try:
                    if cache_file.exists():
                        print(f"[TIES] reuse cached unit vector: {cache_file}")
                        return torch.load(cache_file, map_location="cpu")

                    print(f"[TIES] building unit vector cache: {cache_file}")
                    start = time.time()
                    merged_tv = self._compute_unit_task_vector(k_value=k_value, merge_func=merge_func)
                    tmp = cache_file.with_suffix(cache_file.suffix + f".tmp_{os.getpid()}")
                    torch.save(merged_tv, tmp)
                    os.replace(tmp, cache_file)
                    print(f"[TIES] cached unit vector in {time.time() - start:.2f}s")
                    return merged_tv
                finally:
                    try:
                        lock_file.unlink()
                    except OSError:
                        pass

            _wait_lock_release(cache_file, lock_file)
            if cache_file.exists():
                print(f"[TIES] reuse cached unit vector: {cache_file}")
                return torch.load(cache_file, map_location="cpu")

    def merge(self, **kwargs):
        scaling_coef = kwargs["scaling_coef"]
        k_value = kwargs["K"]
        merge_func = kwargs["merge_func"]

        start = time.time()
        unit_tv = self._load_or_compute_unit_task_vector(k_value=k_value, merge_func=merge_func)
        merged_tv = scaling_coef * unit_tv
        merged_model = vector_to_state_dict(merged_tv, self.base_model)
        print("Time taken for ties (with cache): ", time.time() - start)

        merged_model.save_pretrained(self.save_path)
        self.tokenizer.save_pretrained(self.save_path)

    def merge_many(self, scaling_coefs, k_value, merge_func, save_paths):
        if len(scaling_coefs) != len(save_paths):
            raise ValueError("scaling_coefs and save_paths must have the same length.")

        start = time.time()
        unit_tv = self._load_or_compute_unit_task_vector(k_value=k_value, merge_func=merge_func)
        print("Time taken for ties unit vector (with cache): ", time.time() - start)

        # After the unit vector is ready, the fine-tuned checkpoints are no longer needed.
        self.ft_ckpts = []
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        try:
            for scaling_coef, save_path in zip(scaling_coefs, save_paths):
                step_start = time.time()
                merged_tv = scaling_coef * unit_tv
                add_vector_to_model_inplace(merged_tv, self.base_model)
                Path(save_path).mkdir(parents=True, exist_ok=True)
                self.base_model.save_pretrained(save_path)
                self.tokenizer.save_pretrained(save_path)
                print(
                    f"[TIES] saved scale={scaling_coef} k={k_value} to {save_path} "
                    f"in {time.time() - step_start:.2f}s"
                )
                add_vector_to_model_inplace(-merged_tv, self.base_model)
                del merged_tv
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
