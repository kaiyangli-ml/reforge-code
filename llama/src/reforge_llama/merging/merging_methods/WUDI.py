import gc
import os

import torch
from tqdm import tqdm

from .merger import Merger


def _resolve_wudi_device() -> str:
    env_device = os.environ.get("WUDI_MERGE_DEVICE", "").strip()
    if env_device:
        if env_device.startswith("cuda") and not torch.cuda.is_available():
            print("[WUDI] WUDI_MERGE_DEVICE requests CUDA, but CUDA unavailable; fallback to cpu.")
            return "cpu"
        return env_device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _is_excluded_key(name: str) -> bool:
    lname = name.lower()
    return "embed" in lname or "lm_head" in lname


def _get_module_group(name: str) -> str:
    if any(x in name for x in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight")):
        return "attn_in"
    if "self_attn.o_proj.weight" in name:
        return "attn_out"
    if any(x in name for x in ("mlp.gate_proj.weight", "mlp.up_proj.weight")):
        return "mlp_fc"
    if "mlp.down_proj.weight" in name:
        return "mlp_proj"
    return "other"


def _is_wudi_target(name: str, tensor: torch.Tensor) -> bool:
    if _is_excluded_key(name):
        return False
    if tensor.dim() != 2 or not name.endswith(".weight"):
        return False
    return _get_module_group(name) != "other"


def _solve_wudi_delta(vectors: torch.Tensor, iter_num: int, lr: float, device: str) -> torch.Tensor:
    # vectors: [num_tasks, out_dim, in_dim]
    vectors = vectors.to(dtype=torch.float32, device=device)
    merged = torch.nn.Parameter(torch.sum(vectors, dim=0))
    optimizer = torch.optim.Adam([merged], lr=lr, weight_decay=0.0)

    l2_norms = torch.square(torch.norm(vectors.reshape(vectors.shape[0], -1), p=2, dim=-1))
    l2_norms = torch.clamp(l2_norms, min=1e-12)

    disturbing = None
    inner = None
    loss = None
    for _ in range(int(iter_num)):
        disturbing = merged.unsqueeze(0) - vectors
        inner = torch.matmul(disturbing, vectors.transpose(1, 2))
        loss = torch.sum(torch.square(inner) / l2_norms.unsqueeze(-1).unsqueeze(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    out = merged.detach().cpu()
    del vectors, merged, optimizer, disturbing, inner, loss
    gc.collect()
    return out


class WUDI(Merger):
    def __init__(self, base_model, ft_models, save_path):
        super().__init__(base_model, ft_models, save_path)

    def merge(self, **kwargs):
        iter_num = int(kwargs.get("iter_num", 100))
        lr = float(kwargs.get("lr", 1e-4))
        layer_limit = kwargs.get("layer_limit", None)
        layer_limit = int(layer_limit) if layer_limit is not None else None
        device = _resolve_wudi_device()
        print(f"[WUDI] merge_device={device}")

        base_sd = self.base_model.state_dict()
        ft_sds = [m.state_dict() for m in self.ft_ckpts]
        out_sd = {k: v.detach().cpu().clone() for k, v in base_sd.items()}

        target_keys = [
            k for k, v in base_sd.items()
            if _is_wudi_target(k, v)
        ]
        target_keys = sorted(target_keys)
        if layer_limit is not None and layer_limit > 0:
            target_keys = target_keys[:layer_limit]

        for key in tqdm(target_keys, desc=f"WUDI(iter={iter_num}, lr={lr})"):
            base_w = base_sd[key].detach().cpu().float()
            deltas = [ft_sd[key].detach().cpu().float() - base_w for ft_sd in ft_sds]
            stacked = torch.stack(deltas, dim=0)
            merged_delta = _solve_wudi_delta(stacked, iter_num=iter_num, lr=lr, device=device)
            out_sd[key] = (base_w + merged_delta).to(dtype=base_sd[key].dtype)
            del base_w, deltas, stacked, merged_delta
            gc.collect()

        self.base_model.load_state_dict(out_sd, strict=False)
        self.base_model.save_pretrained(self.save_path)
        self.tokenizer.save_pretrained(self.save_path)
