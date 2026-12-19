"""State-dict and closed-form tensor helpers for REFORGE Llama BO."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def cast_state_dict_dtype(sd: dict[str, Any], dtype: Any) -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {}
    for key, value in sd.items():
        out[key] = value.to(dtype) if torch.is_floating_point(value) else value
    return out


def concat_qkv_in_merge_module(merge_module_state_dict: dict[str, Any]) -> dict[str, Any]:
    """Replace q/k/v tensors with a shared qkv-concatenated tensor, matching merger semantics."""
    import torch

    layer_map: defaultdict[str, dict[str, str]] = defaultdict(dict)
    for name in merge_module_state_dict.keys():
        if "self_attn.q_proj.weight" in name:
            layer_map[name.split(".self_attn.q_proj.weight")[0]]["q"] = name
        elif "self_attn.k_proj.weight" in name:
            layer_map[name.split(".self_attn.k_proj.weight")[0]]["k"] = name
        elif "self_attn.v_proj.weight" in name:
            layer_map[name.split(".self_attn.v_proj.weight")[0]]["v"] = name

    for parts in layer_map.values():
        if not all(part in parts for part in ("q", "k", "v")):
            continue
        q_name = parts["q"]
        k_name = parts["k"]
        v_name = parts["v"]
        wcat = torch.cat(
            [
                merge_module_state_dict[q_name],
                merge_module_state_dict[k_name],
                merge_module_state_dict[v_name],
            ],
            dim=0,
        )
        merge_module_state_dict[q_name] = wcat
        merge_module_state_dict[k_name] = wcat
        merge_module_state_dict[v_name] = wcat
    return merge_module_state_dict


def get_module_group(param_name: str) -> str:
    if any(
        marker in param_name
        for marker in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight")
    ):
        return "attn_in"
    if "self_attn.o_proj.weight" in param_name:
        return "attn_out"
    if any(marker in param_name for marker in ("mlp.gate_proj.weight", "mlp.up_proj.weight")):
        return "mlp_fc"
    if "mlp.down_proj.weight" in param_name:
        return "mlp_proj"
    return "other"


def redundant_task_vector_matrix_closed_form(
    *,
    key: str,
    vectors: Any,
    grams: Any,
    init_vector: Any | None,
    l2_lambda: float,
    eps: float,
    device: str,
) -> Any:
    """Trace-normalized closed-form solve for activation-assisted BO."""
    import torch

    v = vectors.to(device)
    g = grams.to(device)
    dtype = v.dtype
    _, out_dim, in_dim = v.shape
    if l2_lambda <= 0:
        raise ValueError(f"[{key}] matrix closed-form requires l2_lambda > 0, got {l2_lambda}")
    lam = float(l2_lambda)
    if init_vector is None:
        m0 = torch.zeros(out_dim, in_dim, device=device, dtype=dtype)
    else:
        m0 = init_vector.to(device).to(dtype)

    a = lam * torch.eye(in_dim, device=device, dtype=dtype)
    b = lam * m0.clone()
    for task_idx in range(v.shape[0]):
        vt = v[task_idx]
        gt = g[task_idx].to(dtype)
        alpha_t = 1.0 / torch.trace(gt).clamp_min(eps)
        a = a + alpha_t * gt
        b = b + alpha_t * (vt @ gt)
    return torch.linalg.solve(a.T.float(), b.T.float()).T.detach().cpu()


def redundant_task_vector_matrix_closed_form_free(
    *,
    key: str,
    vectors: Any,
    vectors_concat: Any,
    init_vector: Any | None,
    l2_lambda: float,
    eps: float,
    device: str,
) -> Any:
    """Free BO closed-form solve using qkv-concatenated task vectors as self-Gram inputs."""
    import torch

    v = vectors.to(device)
    v_concat = vectors_concat.to(device)
    dtype = v.dtype
    _, out_dim, in_dim = v.shape
    if l2_lambda <= 0:
        raise ValueError(f"[{key}] matrix closed-form requires l2_lambda > 0, got {l2_lambda}")
    lam = float(l2_lambda)
    if init_vector is None:
        m0 = torch.zeros(out_dim, in_dim, device=device, dtype=dtype)
    else:
        m0 = init_vector.to(device).to(dtype)

    a = lam * torch.eye(in_dim, device=device, dtype=dtype)
    b = lam * m0.clone()
    for task_idx in range(v.shape[0]):
        vt = v[task_idx]
        vt_concat = v_concat[task_idx]
        gt = vt_concat.T @ vt_concat
        norm2 = torch.sum(vt_concat * vt_concat).clamp_min(eps)
        alpha_t = 1.0 / norm2
        a = a + alpha_t * gt
        b = b + alpha_t * (vt @ gt)
    return torch.linalg.solve(a.T.float(), b.T.float()).T.detach().cpu()
