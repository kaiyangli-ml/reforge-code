import gc
import os

import torch
from tqdm import tqdm

from .merger import Merger
from .ties_merging_utils import ties_merging


def _resolve_iso_cts_device() -> str:
    env_device = os.environ.get("ISO_CTS_MERGE_DEVICE", "").strip()
    if env_device:
        if env_device.startswith("cuda") and not torch.cuda.is_available():
            print("[ISO_CTS] ISO_CTS_MERGE_DEVICE requests CUDA, but CUDA unavailable; fallback to cpu.")
            return "cpu"
        return env_device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _is_excluded_key(name: str) -> bool:
    lname = name.lower()
    return "embed" in lname or "lm_head" in lname


def _is_iso_cts_2d_key(name: str, tensor: torch.Tensor) -> bool:
    return (not _is_excluded_key(name)) and tensor.dim() == 2 and name.endswith(".weight")


def _add_diagonal_jitter(matrix: torch.Tensor, eps: float) -> torch.Tensor:
    if eps <= 0.0:
        return matrix
    out = matrix.clone()
    min_dim = min(out.shape[-2], out.shape[-1])
    idx = torch.arange(min_dim, device=out.device)
    out[idx, idx] += eps
    return out


def _svd(matrix: torch.Tensor, keep: int, *, label: str, niter: int, jitter_eps: float):
    rank = min(matrix.shape[-2], matrix.shape[-1])
    keep = min(int(keep), int(rank))
    if keep <= 0:
        raise ValueError(f"Invalid keep={keep} for {label}, shape={tuple(matrix.shape)}")

    # Full SVD is fine for small matrices. For Llama MLP matrices, use low-rank SVD
    # to keep ISO-CTS practical for grid search and smoke tests.
    if keep < rank:
        try:
            u, s, v = torch.svd_lowrank(matrix, q=keep, niter=int(niter))
            return u[:, :keep], s[:keep], v[:, :keep].T
        except RuntimeError as exc:
            print(f"[ISO_CTS] lowrank SVD failed for {label}; fallback to full SVD: {exc}")

    attempts = [
        ("native", matrix.device, matrix.dtype, 0.0),
        ("native_fp64", matrix.device, torch.float64, 0.0),
        ("cpu_fp64", "cpu", torch.float64, 0.0),
        ("cpu_fp64_jitter", "cpu", torch.float64, jitter_eps),
    ]
    last_exc = None
    for name, device, dtype, eps in attempts:
        try:
            work = matrix.to(device=device, dtype=dtype)
            work = _add_diagonal_jitter(work, eps)
            u, s, vh = torch.linalg.svd(work, full_matrices=False)
            return (
                u[:, :keep].to(device=matrix.device, dtype=matrix.dtype),
                s[:keep].to(device=matrix.device, dtype=matrix.dtype),
                vh[:keep, :].to(device=matrix.device, dtype=matrix.dtype),
            )
        except RuntimeError as exc:
            last_exc = exc
            print(f"[ISO_CTS] SVD failed for {label} on {name}: {exc}")
    raise RuntimeError(f"SVD failed for {label}") from last_exc


def _orthogonalize_columns(matrix: torch.Tensor, *, label: str):
    try:
        u, _, vh = _svd(matrix, keep=min(matrix.shape), label=label, niter=2, jitter_eps=1e-8)
        return u @ vh
    except RuntimeError as exc:
        print(f"[ISO_CTS] polar orthogonalization failed for {label}; fallback to QR: {exc}")
        q, _ = torch.linalg.qr(matrix.to(device="cpu", dtype=torch.float64), mode="reduced")
        return q.to(device=matrix.device, dtype=matrix.dtype)


def _orthogonalize_rows(matrix: torch.Tensor, *, label: str):
    return _orthogonalize_columns(matrix.T, label=label).T


def _common_delta(
    deltas: list[torch.Tensor],
    use_ties: bool,
    ties_k: float,
    ties_merge_func: str,
    common_merge: str,
) -> torch.Tensor:
    if not use_ties:
        merged = sum(deltas)
        if common_merge == "mean":
            merged = merged / float(len(deltas))
        return merged
    flat = torch.stack([d.reshape(-1) for d in deltas], dim=0)
    merged = ties_merging(flat, reset_thresh=ties_k, merge_func=ties_merge_func)
    return merged.reshape_as(deltas[0])


def _rank_plan(min_dim: int, requested_k: int, num_tasks: int, common_fraction: float) -> tuple[int, int, int]:
    total_rank = min_dim if requested_k <= 0 else min(int(requested_k), int(min_dim))
    common_rank = int(round(total_rank * float(common_fraction)))
    common_rank = max(0, min(total_rank, common_rank))
    task_total = total_rank - common_rank
    task_rank = task_total // int(num_tasks)

    # Make the concatenated task-specific space evenly divisible by task count.
    task_total = task_rank * int(num_tasks)
    common_rank = total_rank - task_total
    if total_rank > 0 and common_rank <= 0 and task_rank <= 0:
        common_rank = total_rank
    return total_rank, common_rank, task_rank


def _merge_iso_cts_delta(
    deltas: list[torch.Tensor],
    *,
    key: str,
    k: int,
    common_fraction: float,
    common_merge: str,
    use_ties: bool,
    ties_k: float,
    ties_merge_func: str,
    niter: int,
    jitter_eps: float,
) -> torch.Tensor:
    shape = deltas[0].shape
    num_tasks = len(deltas)
    total_rank, common_rank, task_rank = _rank_plan(min(shape), k, num_tasks, common_fraction)
    if total_rank <= 0:
        return torch.zeros_like(deltas[0])

    common_w = _common_delta(
        deltas,
        use_ties=use_ties,
        ties_k=ties_k,
        ties_merge_func=ties_merge_func,
        common_merge=common_merge,
    )
    common_u, common_s, common_vh = _svd(
        common_w,
        keep=max(1, common_rank),
        label=f"{key}:common",
        niter=niter,
        jitter_eps=jitter_eps,
    )
    common_u = common_u[:, :common_rank]
    common_s = common_s[:common_rank]
    common_vh = common_vh[:common_rank, :]

    pieces_u = []
    pieces_s = []
    pieces_vh = []
    if task_rank > 0:
        projector = common_u @ common_u.T if common_rank > 0 else None
        for task_idx, delta in enumerate(deltas):
            task_specific = delta if projector is None else delta - projector @ delta
            u, s, vh = _svd(
                task_specific,
                keep=task_rank,
                label=f"{key}:task_specific:{task_idx}",
                niter=niter,
                jitter_eps=jitter_eps,
            )
            pieces_u.append(u[:, :task_rank])
            pieces_s.append(s[:task_rank])
            pieces_vh.append(vh[:task_rank, :])

    if common_rank > 0:
        pieces_u.append(common_u)
        pieces_s.append(common_s)
        pieces_vh.append(common_vh)

    combined_u = torch.cat(pieces_u, dim=1)
    combined_s = torch.cat(pieces_s, dim=0)
    combined_vh = torch.cat(pieces_vh, dim=0)

    combined_u = _orthogonalize_columns(combined_u, label=f"{key}:combined_u")
    combined_vh = _orthogonalize_rows(combined_vh, label=f"{key}:combined_vh")
    isotropic_s = torch.ones_like(combined_s) * combined_s.mean()
    return combined_u @ torch.diag(isotropic_s) @ combined_vh


def build_iso_cts_task_vector(
    base_sd,
    ft_sds,
    *,
    k: int = 100,
    common_space_fraction: float = 0.8,
    common_merge: str = "sum",
    layer_limit: int | None = None,
    use_ties: bool = False,
    ties_k: float = 20.0,
    ties_merge_func: str = "dis-sum",
    non2d_merge: str = "mean",
    svd_niter: int = 2,
    jitter_eps: float = 1e-8,
    device: str | None = None,
    store_dtype: torch.dtype | None = None,
    show_progress: bool = True,
):
    if device is None:
        device = _resolve_iso_cts_device()
    if not 0.0 <= common_space_fraction <= 1.0:
        raise ValueError(f"common_space_fraction must be in [0, 1], got {common_space_fraction}")
    if common_merge not in {"sum", "mean"}:
        raise ValueError(f"common_merge must be sum or mean, got {common_merge}")
    if non2d_merge not in {"mean", "sum"}:
        raise ValueError(f"non2d_merge must be mean or sum, got {non2d_merge}")

    target_keys = sorted([key for key, val in base_sd.items() if _is_iso_cts_2d_key(key, val)])
    if layer_limit is not None and int(layer_limit) > 0:
        target_keys = target_keys[: int(layer_limit)]
    target_key_set = set(target_keys)

    vector = {}
    iterator = list(base_sd.keys())
    if show_progress:
        iterator = tqdm(iterator, desc=f"ISO_CTS vector(k={k}, c={common_space_fraction})")

    for key in iterator:
        if _is_excluded_key(key):
            continue

        base_w_cpu = base_sd[key].detach().cpu()
        if key in target_key_set:
            base_w = base_w_cpu.to(device=device, dtype=torch.float32)
            deltas = [
                ft_sd[key].detach().to(device=device, dtype=torch.float32) - base_w
                for ft_sd in ft_sds
            ]
            merged_delta = _merge_iso_cts_delta(
                deltas,
                key=key,
                k=k,
                common_fraction=common_space_fraction,
                common_merge=common_merge,
                use_ties=use_ties,
                ties_k=ties_k,
                ties_merge_func=ties_merge_func,
                niter=svd_niter,
                jitter_eps=jitter_eps,
            ).detach().cpu()
        else:
            deltas = [ft_sd[key].detach().cpu().float() - base_w_cpu.float() for ft_sd in ft_sds]
            merged_delta = sum(deltas)
            if non2d_merge == "mean":
                merged_delta = merged_delta / float(len(deltas))

        if store_dtype is not None:
            merged_delta = merged_delta.to(dtype=store_dtype)
        vector[key] = merged_delta
        del base_w_cpu, deltas, merged_delta
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    return vector


class ISO_CTS(Merger):
    def __init__(self, base_model, ft_models, save_path):
        super().__init__(base_model, ft_models, save_path)

    def merge(self, **kwargs):
        scaling_coef = float(kwargs.get("scaling_coef", 1.0))
        k = int(kwargs.get("k", 100))
        common_fraction = float(kwargs.get("common_space_fraction", 0.8))
        common_merge = str(kwargs.get("common_merge", "sum"))
        layer_limit = kwargs.get("layer_limit", None)
        layer_limit = int(layer_limit) if layer_limit is not None else None
        use_ties = bool(kwargs.get("use_ties", False))
        ties_k = float(kwargs.get("ties_k", 20.0))
        ties_merge_func = str(kwargs.get("ties_merge_func", "dis-sum"))
        non2d_merge = str(kwargs.get("non2d_merge", "mean"))
        niter = int(kwargs.get("svd_niter", 2))
        jitter_eps = float(kwargs.get("jitter_eps", 1e-8))
        device = _resolve_iso_cts_device()

        print(
            "[ISO_CTS] "
            f"merge_device={device} scaling_coef={scaling_coef} k={k} "
            f"common_space_fraction={common_fraction} common_merge={common_merge} use_ties={use_ties} "
            f"non2d_merge={non2d_merge}"
        )

        base_sd = self.base_model.state_dict()
        ft_sds = [m.state_dict() for m in self.ft_ckpts]
        out_sd = {key: val.detach().cpu().clone() for key, val in base_sd.items()}
        vector = build_iso_cts_task_vector(
            base_sd,
            ft_sds,
            k=k,
            common_space_fraction=common_fraction,
            common_merge=common_merge,
            layer_limit=layer_limit,
            use_ties=use_ties,
            ties_k=ties_k,
            ties_merge_func=ties_merge_func,
            non2d_merge=non2d_merge,
            svd_niter=niter,
            jitter_eps=jitter_eps,
            device=device,
        )
        for key, merged_delta in tqdm(vector.items(), desc=f"ISO_CTS apply(alpha={scaling_coef})"):
            base_w_cpu = base_sd[key].detach().cpu()
            out_sd[key] = (base_w_cpu.float() + scaling_coef * merged_delta.float()).to(dtype=base_sd[key].dtype)
            del base_w_cpu, merged_delta

        self.base_model.load_state_dict(out_sd, strict=False)
        self.base_model.save_pretrained(self.save_path)
        self.tokenizer.save_pretrained(self.save_path)


ISOCTS = ISO_CTS
