import os

import torch
from transformers import PreTrainedModel


def flatten_ckpt_into_vec(ckpt):
    return torch.cat([param.flatten() for param in ckpt.values()])


def resolve_merge_vector_device() -> str:
    """
    Device used by vectorized merge ops.
    Default is CPU for safety; set MERGE_VECTOR_DEVICE=cuda:0 to accelerate.
    """
    env_device = os.environ.get("MERGE_VECTOR_DEVICE", "").strip()
    if env_device:
        if env_device.startswith("cuda") and not torch.cuda.is_available():
            print("[merge-utils] MERGE_VECTOR_DEVICE requests CUDA, but CUDA unavailable; fallback to cpu.")
            return "cpu"
        return env_device
    return "cpu"


def select_trainable_params(model):
    params = {}
    for name, param in model.named_parameters():
        if "embed" not in name and "Embedding" not in name:
            params[name] = param
    return params


def get_task_vector(ft_model, base_model):
    device = resolve_merge_vector_device()
    ft_model.to(device)
    base_model.to(device)

    ft_vec = flatten_ckpt_into_vec(select_trainable_params(ft_model))
    base_vec = flatten_ckpt_into_vec(select_trainable_params(base_model))
    return ft_vec - base_vec


def vector_to_state_dict(vec, pretrained_model, return_dict=False):
    add_vector_to_model_inplace(vec, pretrained_model)
    if return_dict:
        return pretrained_model.state_dict()
    return pretrained_model


def add_vector_to_model_inplace(vec, pretrained_model):
    device = resolve_merge_vector_device()
    i = 0
    vec = vec.to(device)
    pretrained_model.to(device)
    with torch.no_grad():
        for key, value in pretrained_model.state_dict().items():
            if "embed" in key.lower() or "lm_head" in key:
                continue
            if torch.nonzero(value).size(0) == 0:
                continue
            delta = vec[i:i + value.numel()].reshape(value.shape).to(device=value.device, dtype=value.dtype)
            value.add_(delta)
            i += value.numel()


def state_dict_diff(model_or_sd_1, model_or_sd_2, to_float=True):
    """
    Return result[key] = sd1[key] - sd2[key], excluding embeddings and lm_head.
    """
    sd1 = model_or_sd_1.state_dict() if isinstance(model_or_sd_1, PreTrainedModel) else model_or_sd_1
    sd2 = model_or_sd_2.state_dict() if isinstance(model_or_sd_2, PreTrainedModel) else model_or_sd_2

    keys1 = set(sd1.keys())
    keys2 = set(sd2.keys())
    if keys1 != keys2:
        missing1 = keys2 - keys1
        missing2 = keys1 - keys2
        raise ValueError(f"State dict keys mismatch.\nOnly in model1: {missing2}\nOnly in model2: {missing1}")

    diff_sd = {}
    for key in keys1:
        if "embed" in key.lower() or "lm_head" in key.lower():
            continue

        value1 = sd1[key]
        value2 = sd2[key]
        if to_float:
            value1 = value1.float()
            value2 = value2.float()
        if value1.shape != value2.shape:
            raise ValueError(f"Shape mismatch at key '{key}': {value1.shape} vs {value2.shape}")
        diff_sd[key] = value1 - value2

    return diff_sd


def stack_state_dicts(sd_list, to_float=False):
    if not sd_list:
        raise ValueError("sd_list is empty!")

    keys = list(sd_list[0].keys())
    for i, sd in enumerate(sd_list):
        if sd.keys() != sd_list[0].keys():
            raise ValueError(f"State dict keys mismatch at index {i}")

    stacked_sd = {}
    for key in keys:
        tensors = []
        for sd in sd_list:
            tensor = sd[key]
            if to_float:
                tensor = tensor.float()
            tensors.append(tensor)
        stacked_sd[key] = torch.stack(tensors, dim=0)

    return stacked_sd
