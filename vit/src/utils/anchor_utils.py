import copy
import contextlib
import gc
import json
import math
import os
import pickle
import queue
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

try:
    torch.multiprocessing.set_sharing_strategy(
        os.getenv("REFORGE_TORCH_SHARING_STRATEGY", "file_system")
    )
except RuntimeError as exc:
    print(f"[REFORGE] warning: could not set torch sharing strategy: {exc}", flush=True)

from src.datasets.common import get_dataloader, maybe_dictionarize
from src.datasets.registry import get_dataset
from src.eval.eval_with_loss import eval_single_dataset_with_loss
from src.models.heads import get_classification_head
from src.models.modeling import ImageClassifier, ImageEncoder
from src.models.task_vectors import NonLinearTaskVector
from src.utils import utils as model_utils
from src.utils.variables_and_paths import (
    DATASETS_8,
    get_finetuned_path,
    get_single_task_accuracies_path,
    get_zeroshot_path,
)


SEGMENTS = ("first", "mid", "last")
SEGMENT_LAYER_RANGES = {
    "first": range(0, 4),
    "mid": range(4, 8),
    "last": range(8, 12),
}
_RESBLOCK_RE = re.compile(r"\.resblocks\.(\d+)\.")


def segment_ranges_to_jsonable(segment_layer_ranges):
    ranges = segment_layer_ranges or SEGMENT_LAYER_RANGES
    return {
        str(segment): [int(min(layer_range)), int(max(layer_range))]
        for segment, layer_range in ranges.items()
    }


def parse_csv(raw, cast=str):
    values = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        values.append(cast(part))
    return values


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def setup_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_eval_cfg(
    model_name,
    datasets=None,
    model_location="models/ckpts/tsv_checkpoints/models/checkpoints",
    data_location="datasets",
    batch_size=32,
    device="cuda",
):
    cfg = OmegaConf.load("config/config.yaml")
    method_cfg = OmegaConf.load("config/method/iso_c.yaml")
    datasets = list(datasets or DATASETS_8)

    with open_dict(cfg):
        cfg.method = method_cfg
        cfg.model = model_name
        cfg.num_tasks = len(datasets)
        cfg.model_location = model_location
        cfg.data_location = data_location
        cfg.batch_size = batch_size
        cfg.wandb.mode = "disabled"
        cfg.save_subfolder = ""
        cfg.DATASETS = datasets
        cfg.DATASETS_VAL = [dataset + "Val" for dataset in datasets]
        cfg.save_dir = os.path.join(cfg.model_location, cfg.model)
        cfg.device = device
        accuracy_path = get_single_task_accuracies_path(cfg.model)
        if os.path.isfile(accuracy_path):
            with open(accuracy_path, "r", encoding="utf-8") as f:
                cfg.finetuning_accuracies = json.load(f)
        else:
            # The supplementary release omitted this reporting-only file for
            # ViT-L/14.  Search and raw top-1 evaluation do not depend on it;
            # preserve those results and mark normalized metrics unavailable.
            print(
                f"[Metrics] single-task accuracy file is missing: {accuracy_path}; "
                "normalized final metrics will be null.",
                flush=True,
            )
            cfg.finetuning_accuracies = {dataset: None for dataset in datasets}
    return cfg


def extract_state_dict(obj):
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "state_dict"):
        return obj.state_dict()
    raise TypeError(f"Unsupported checkpoint object type: {type(obj)}")


def get_pretrained_checkpoint(model_name, model_location):
    return get_zeroshot_path(model_location, "MNIST", model_name)


def build_task_vectors(model_name, datasets, model_location):
    pretrained_checkpoint = get_pretrained_checkpoint(model_name, model_location)
    pretrained_state_dict = extract_state_dict(torch.load(pretrained_checkpoint, map_location="cpu"))
    task_vectors = []
    for dataset_name in datasets:
        finetuned_path = get_finetuned_path(model_location, dataset_name, model_name)
        finetuned_state_dict = extract_state_dict(torch.load(finetuned_path, map_location="cpu"))
        task_vectors.append(
            NonLinearTaskVector(
                model_name=model_name,
                pretrained_checkpoint=pretrained_state_dict,
                finetuned_checkpoint=finetuned_state_dict,
            )
        )
    return task_vectors, pretrained_checkpoint


def _resolve_anchor_load_mode(anchor_name_or_path, anchor_load_mode="auto"):
    anchor_basename = os.path.basename(anchor_name_or_path).lower()
    if anchor_basename in {"pretrained", "pretrained.pt", "zero_anchor", "zero_anchor.pt"}:
        return "zero"

    mode = anchor_load_mode.strip().lower()
    if mode == "auto":
        mode = "task_vector" if anchor_basename == "tsv.pt" else "state_dict"
    if mode not in {"zero", "task_vector", "state_dict"}:
        raise ValueError(
            f"Unsupported anchor load mode: {anchor_load_mode}. "
            "Expected auto/zero/task_vector/state_dict."
        )
    return mode


def make_zero_anchor_vector(reference_vector):
    return {key: torch.zeros_like(value) for key, value in reference_vector.items()}


def load_anchor_as_task_vector(
    model_name,
    pretrained_checkpoint,
    anchor_path,
    reference_vector,
    anchor_load_mode="auto",
):
    mode = _resolve_anchor_load_mode(anchor_path, anchor_load_mode)
    if mode == "zero":
        return NonLinearTaskVector(model_name=model_name, vector=make_zero_anchor_vector(reference_vector))

    if not os.path.exists(anchor_path):
        raise FileNotFoundError(f"Anchor file not found: {anchor_path}")

    anchor_obj = torch.load(anchor_path, map_location="cpu")
    if mode == "task_vector":
        anchor_state = extract_state_dict(anchor_obj)
        return NonLinearTaskVector(model_name=model_name, vector=dict(anchor_state))

    pretrained_state = extract_state_dict(torch.load(pretrained_checkpoint, map_location="cpu"))
    anchor_state = extract_state_dict(anchor_obj)
    delta = {}
    for key, base_v in pretrained_state.items():
        if key not in anchor_state:
            continue
        if not torch.is_floating_point(base_v):
            continue
        target_v = anchor_state[key].to(dtype=base_v.dtype, device="cpu")
        base_v = base_v.to("cpu")
        if target_v.shape != base_v.shape:
            continue
        delta[key] = target_v - base_v
    return NonLinearTaskVector(model_name=model_name, vector=delta)


def get_module_type(key):
    if "attn.in_proj_weight" in key:
        return "attn_in"
    if "attn.out_proj.weight" in key:
        return "attn_out"
    if "mlp.c_fc.weight" in key:
        return "mlp_fc"
    if "mlp.c_proj.weight" in key:
        return "mlp_proj"
    return None


def infer_num_resblock_layers(keys):
    max_layer_idx = None
    for key in keys:
        match = _RESBLOCK_RE.search(str(key))
        if match:
            layer_idx = int(match.group(1))
            max_layer_idx = (
                layer_idx if max_layer_idx is None else max(max_layer_idx, layer_idx)
            )
    return None if max_layer_idx is None else max_layer_idx + 1


def segment_for_layer(layer_idx, segment_layer_ranges=None, num_layers=None):
    layer_idx = int(layer_idx)

    if segment_layer_ranges is not None:
        for segment, layer_range in segment_layer_ranges.items():
            if layer_idx in layer_range:
                return segment
        return None

    if num_layers is None:
        for segment, layer_range in SEGMENT_LAYER_RANGES.items():
            if layer_idx in layer_range:
                return segment
        return None

    num_layers = int(num_layers)
    if num_layers <= 0 or layer_idx < 0 or layer_idx >= num_layers:
        return None
    segment_idx = min((layer_idx * len(SEGMENTS)) // num_layers, len(SEGMENTS) - 1)
    return SEGMENTS[segment_idx]


def segment_for_key(key, segment_layer_ranges=None, num_layers=None):
    match = _RESBLOCK_RE.search(str(key))
    if not match:
        return None
    return segment_for_layer(
        int(match.group(1)),
        segment_layer_ranges=segment_layer_ranges,
        num_layers=num_layers,
    )


def apply_segment_scales_to_vector(vector, segment_scales, segment_layer_ranges=None):
    scaled = {}
    num_layers = (
        None if segment_layer_ranges is not None else infer_num_resblock_layers(vector.keys())
    )
    for key, value in vector.items():
        segment = segment_for_key(
            key,
            segment_layer_ranges=segment_layer_ranges,
            num_layers=num_layers,
        )
        if segment in segment_scales:
            scaled[key] = value.detach().cpu() * float(segment_scales[segment])
        else:
            scaled[key] = value.detach().cpu().clone()
    return scaled


def get_activation_layer_name(weight_key):
    return weight_key.replace(".weight", "").replace("_weight", "")


def get_selected_module_keys(reference_vector):
    return [key for key in reference_vector.keys() if get_module_type(key)]


def merge_selected_modules_into_anchor(anchor_vector, selected_overrides):
    full_vector = {}
    for key, value in anchor_vector.items():
        full_vector[key] = value.detach().cpu().clone()
    for key, value in selected_overrides.items():
        full_vector[key] = value.detach().cpu()
    return full_vector


def _build_param_key(params):
    quantized = {}
    for key, value in params.items():
        if key in {"scale", "scale_coeff"}:
            quantized[key] = round(float(value), 4)
        elif key == "gamma_mix":
            quantized[key] = round(float(value), 3)
        elif "lam" in key or "lambda" in key:
            quantized[key] = round(math.log10(max(float(value), 1e-12)), 3)
        else:
            quantized[key] = value
    return "|".join(f"{key}={repr(quantized[key])}" for key in sorted(quantized.keys()))


def clamp_to_range(value, low, high):
    return min(max(float(value), float(low)), float(high))


def get_redundant_task_vector_matrix_closed_form(
    vectors,
    init_vector=None,
    l2_lambda=1e-3,
    eps=1e-12,
    device="cuda",
):
    V = vectors.to(device)
    dtype = V.dtype
    _, out_dim, in_dim = V.shape
    lam = float(l2_lambda)

    if init_vector is None:
        M0 = torch.zeros(out_dim, in_dim, device=device, dtype=dtype)
    else:
        M0 = init_vector.to(device=device, dtype=dtype)

    A = lam * torch.eye(in_dim, device=device, dtype=dtype)
    B = lam * M0.clone()

    for idx in range(V.shape[0]):
        Vt = V[idx]
        Gt = Vt.T @ Vt
        norm2 = torch.sum(Vt * Vt).clamp_min(eps)
        alpha_t = 1.0 / norm2
        A = A + alpha_t * Gt
        B = B + alpha_t * (Vt @ Gt)

    merged = torch.linalg.solve(A.T, B.T).T
    return merged.detach().cpu()


def decompose_task_vectors_modulewise_closed_form(
    task_vectors,
    init_task_vector,
    module_lambdas,
    device="cuda",
):
    selected = {}
    selected_keys = get_selected_module_keys(task_vectors[0].vector)
    for key in selected_keys:
        module_type = get_module_type(key)
        selected[key] = get_redundant_task_vector_matrix_closed_form(
            vectors=torch.stack([task_vector.vector[key] for task_vector in task_vectors]),
            init_vector=init_task_vector.vector.get(key),
            l2_lambda=module_lambdas[module_type],
            device=device,
        )
    return selected


def decompose_task_vectors_modulewise_closed_form_segmented(
    task_vectors,
    init_task_vector,
    segment_module_lambdas,
    device="cuda",
    segment_layer_ranges=None,
):
    selected = {}
    selected_keys = get_selected_module_keys(task_vectors[0].vector)
    num_layers = (
        None if segment_layer_ranges is not None else infer_num_resblock_layers(selected_keys)
    )
    for key in selected_keys:
        segment = segment_for_key(
            key,
            segment_layer_ranges=segment_layer_ranges,
            num_layers=num_layers,
        )
        module_type = get_module_type(key)
        if segment is None or module_type is None:
            raise ValueError(f"Cannot map key to segmented lambda: {key}")
        selected[key] = get_redundant_task_vector_matrix_closed_form(
            vectors=torch.stack([task_vector.vector[key] for task_vector in task_vectors]),
            init_vector=init_task_vector.vector.get(key),
            l2_lambda=segment_module_lambdas[segment][module_type],
            device=device,
        )
    return selected


@torch.no_grad()
def get_closed_form_merge_mixed(
    vectors,
    sigmas,
    init_vector,
    l2_lambda,
    gamma_mix,
    device="cuda",
    eps=1e-12,
):
    V = vectors.to(device)
    _, out_dim, in_dim = V.shape
    M0 = (
        init_vector.to(device=device, dtype=V.dtype)
        if init_vector is not None
        else torch.zeros(out_dim, in_dim, device=device, dtype=V.dtype)
    )

    lam = float(l2_lambda)
    gamma = float(gamma_mix)
    A = lam * torch.eye(in_dim, device=device, dtype=V.dtype)
    B = lam * M0.clone()

    for idx in range(V.shape[0]):
        Vt = V[idx]
        G_df = Vt.T @ Vt
        G_df = G_df / torch.trace(G_df).clamp_min(eps)

        G_act = sigmas[idx].to(device=device, dtype=V.dtype)
        G_act = G_act / torch.trace(G_act).clamp_min(eps)

        Gt = gamma * G_df + (1.0 - gamma) * G_act
        A = A + Gt
        B = B + (Vt @ Gt)

    merged = torch.linalg.solve(A.T, B.T).T
    return merged.detach().cpu()


def decompose_task_vectors_modulewise_mixed(
    task_vectors,
    init_task_vector,
    cached_merge_inputs,
    module_lambdas,
    gamma_mix,
    device="cuda",
):
    selected = {}
    for key, item in cached_merge_inputs.items():
        selected[key] = get_closed_form_merge_mixed(
            vectors=torch.stack([task_vector.vector[key] for task_vector in task_vectors]),
            sigmas=item["sigmas"],
            init_vector=init_task_vector.vector.get(key),
            l2_lambda=module_lambdas[item["module_type"]],
            gamma_mix=gamma_mix,
            device=device,
        )
    return selected


def decompose_task_vectors_modulewise_mixed_segmented(
    task_vectors,
    init_task_vector,
    cached_merge_inputs,
    segment_module_lambdas,
    gamma_mix,
    device="cuda",
    segment_layer_ranges=None,
):
    selected = {}
    num_layers = (
        None
        if segment_layer_ranges is not None
        else infer_num_resblock_layers(cached_merge_inputs.keys())
    )
    for key, item in cached_merge_inputs.items():
        segment = segment_for_key(
            key,
            segment_layer_ranges=segment_layer_ranges,
            num_layers=num_layers,
        )
        if segment is None:
            raise ValueError(f"Cannot map key to segmented lambda: {key}")
        selected[key] = get_closed_form_merge_mixed(
            vectors=torch.stack([task_vector.vector[key] for task_vector in task_vectors]),
            sigmas=item["sigmas"],
            init_vector=init_task_vector.vector.get(key),
            l2_lambda=segment_module_lambdas[segment][item["module_type"]],
            gamma_mix=gamma_mix,
            device=device,
        )
    return selected


def _resolve_eval_autocast_dtype(device, autocast_mode):
    if not isinstance(device, str) or not device.startswith("cuda"):
        return None

    mode = str(autocast_mode or "auto").strip().lower()
    if mode in {"0", "false", "no", "off", "none"}:
        return None
    if mode in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if mode in {"fp16", "float16", "half"}:
        return torch.float16
    if mode != "auto":
        raise ValueError(
            f"Unsupported eval autocast mode: {autocast_mode}. Expected auto/off/fp16/bf16."
        )

    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def fast_eval_vram_acc(
    image_encoder,
    vram_data,
    head,
    batch_size=1024,
    min_batch_size=32,
    autocast_mode="auto",
):
    model = ImageClassifier(image_encoder, head)
    model.eval()
    images, labels = vram_data["images"], vram_data["labels"]
    num_examples = images.size(0)
    device = next(image_encoder.parameters()).device
    if hasattr(head, "to"):
        head = head.to(device)
        model.classification_head = head
    autocast_dtype = _resolve_eval_autocast_dtype(str(device), autocast_mode)

    current_batch_size = int(batch_size)
    min_batch_size = max(1, int(min_batch_size))
    while True:
        correct = 0.0
        try:
            with torch.no_grad():
                for start in range(0, num_examples, current_batch_size):
                    x = images[start : start + current_batch_size]
                    y = labels[start : start + current_batch_size]
                    if x.device != device:
                        x = x.to(device, non_blocking=True)
                    if y.device != device:
                        y = y.to(device, non_blocking=True)
                    amp_ctx = (
                        torch.autocast(device_type="cuda", dtype=autocast_dtype)
                        if autocast_dtype is not None
                        else contextlib.nullcontext()
                    )
                    with amp_ctx:
                        logits = model_utils.get_logits(x, model)
                    correct += logits.argmax(dim=1).eq(y).sum().item()
            return correct / num_examples
        except torch.cuda.OutOfMemoryError:
            if current_batch_size <= min_batch_size:
                raise
            next_batch_size = max(min_batch_size, current_batch_size // 2)
            if next_batch_size == current_batch_size:
                raise
            print(
                f"[Eval] CUDA OOM at batch_size={current_batch_size}; retrying with batch_size={next_batch_size}",
                flush=True,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            current_batch_size = next_batch_size


def get_visible_gpu_ids(num_visible_gpus):
    requested = os.getenv("FINAL_EVAL_GPU_IDS", "").strip()
    if requested:
        visible = []
        for part in requested.split(","):
            part = part.strip()
            if not part:
                continue
            gpu_id = int(part)
            if 0 <= gpu_id < num_visible_gpus:
                visible.append(gpu_id)
        if visible:
            return visible
    return list(range(num_visible_gpus))


def final_eval_parallel_enabled(num_visible_gpus):
    flag = os.getenv("FINAL_EVAL_PARALLEL", "0").strip().lower()
    return num_visible_gpus > 1 and flag not in {"0", "false", "no", "off"}


def _eval_dataset_on_device(base_state_dict, dataset_name, cfg, device, eval_num_workers):
    local_cfg = copy.deepcopy(cfg)
    local_cfg.device = device
    local_cfg.eval_num_workers = eval_num_workers
    encoder = ImageEncoder(cfg.model)
    encoder.load_state_dict(base_state_dict)
    encoder = encoder.to(device)
    try:
        metrics, _ = eval_single_dataset_with_loss(encoder, dataset_name, local_cfg)
        return dataset_name, metrics
    finally:
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()


def fast_eval_vram_metrics(
    image_encoder,
    vram_data,
    head,
    batch_size=1024,
    min_batch_size=32,
    autocast_mode="auto",
):
    model = ImageClassifier(image_encoder, head)
    model.eval()
    images, labels = vram_data["images"], vram_data["labels"]
    num_examples = images.size(0)
    device = next(image_encoder.parameters()).device
    if hasattr(head, "to"):
        head = head.to(device)
        model.classification_head = head
    autocast_dtype = _resolve_eval_autocast_dtype(str(device), autocast_mode)

    current_batch_size = int(batch_size)
    min_batch_size = max(1, int(min_batch_size))
    while True:
        total_correct = 0.0
        total_loss = 0.0
        try:
            with torch.no_grad():
                for start in range(0, num_examples, current_batch_size):
                    x = images[start : start + current_batch_size]
                    y = labels[start : start + current_batch_size]
                    if x.device != device:
                        x = x.to(device, non_blocking=True)
                    if y.device != device:
                        y = y.to(device, non_blocking=True)
                    amp_ctx = (
                        torch.autocast(device_type="cuda", dtype=autocast_dtype)
                        if autocast_dtype is not None
                        else contextlib.nullcontext()
                    )
                    with amp_ctx:
                        logits = model_utils.get_logits(x, model)
                        loss = torch.nn.functional.cross_entropy(logits, y, reduction="sum")
                    total_loss += loss.item()
                    total_correct += logits.argmax(dim=1).eq(y).sum().item()
            return {
                "top1": total_correct / num_examples,
                "loss": total_loss / num_examples,
            }
        except torch.cuda.OutOfMemoryError:
            if current_batch_size <= min_batch_size:
                raise
            next_batch_size = max(min_batch_size, current_batch_size // 2)
            if next_batch_size == current_batch_size:
                raise
            print(
                f"[Eval] CUDA OOM at batch_size={current_batch_size}; retrying with batch_size={next_batch_size}",
                flush=True,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            current_batch_size = next_batch_size


def _build_tensor_cache_for_dataset(
    model_name,
    dataset_name,
    data_location,
    batch_size,
    num_workers,
    cache_path,
    cache_label,
    image_dtype=torch.float32,
):
    print(f"[{cache_label}] building {dataset_name} for {model_name} -> {cache_path}", flush=True)
    preprocess = ImageEncoder(model_name).val_preprocess
    dataset = get_dataset(
        dataset_name,
        preprocess,
        location=data_location,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    dataloader = get_dataloader(
        dataset,
        is_train=False,
        args=type("Args", (), {"batch_size": batch_size})(),
        image_encoder=None,
    )
    all_images = []
    all_labels = []
    for batch in dataloader:
        batch = maybe_dictionarize(batch)
        images = batch["images"].cpu()
        if images.dtype != image_dtype:
            images = images.to(dtype=image_dtype)
        all_images.append(images)
        all_labels.append(batch["labels"].cpu())
    payload = {"images": torch.cat(all_images), "labels": torch.cat(all_labels)}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(f"{cache_path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, cache_path)
    return payload


def _load_tensor_cache_payload(cache_path, image_dtype):
    payload = torch.load(cache_path, map_location="cpu")
    cached_dtype = payload["images"].dtype
    if cached_dtype != image_dtype:
        raise RuntimeError(
            f"cache dtype mismatch: found {cached_dtype}, expected {image_dtype}"
        )
    return payload


def _ensure_tensor_cache_for_dataset(
    model_name,
    dataset_name,
    data_location,
    batch_size,
    num_workers,
    cache_path,
    cache_label,
    image_dtype,
):
    # Old FER caches may encode sad/surprise/neutral in display order.
    # Preserve them, but never reuse them with the released checkpoint labels.
    if dataset_name in ("FER2013", "FER2013Val"):
        cache_path = cache_path.with_name(cache_path.stem + ".canonical_labels_v1.pt")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        print(f"[{cache_label}] loading cached tensors for {dataset_name} from {cache_path}", flush=True)
        try:
            return _load_tensor_cache_payload(cache_path, image_dtype)
        except (EOFError, RuntimeError, pickle.UnpicklingError) as exc:
            print(
                f"[{cache_label}] cache read failed for {dataset_name} from {cache_path}: {exc}. Rebuilding...",
                flush=True,
            )
            try:
                cache_path.unlink()
            except FileNotFoundError:
                pass

    lock_path = cache_path.with_name(f"{cache_path.name}.lock")
    lock_poll_sec = float(os.getenv("CACHE_BUILD_LOCK_POLL_SEC", "2"))
    stale_lock_sec = float(os.getenv("CACHE_BUILD_LOCK_STALE_SEC", "21600"))
    announced_wait = False
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8") as lock_file:
                lock_file.write(f"pid={os.getpid()} time={time.time()}\n")
            try:
                if cache_path.exists():
                    print(
                        f"[{cache_label}] cache for {dataset_name} appeared before rebuild; loading {cache_path}",
                        flush=True,
                    )
                    return _load_tensor_cache_payload(cache_path, image_dtype)
                return _build_tensor_cache_for_dataset(
                    model_name=model_name,
                    dataset_name=dataset_name,
                    data_location=data_location,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    cache_path=cache_path,
                    cache_label=cache_label,
                    image_dtype=image_dtype,
                )
            finally:
                try:
                    lock_path.unlink()
                except FileNotFoundError:
                    pass
        except FileExistsError:
            if cache_path.exists():
                print(
                    f"[{cache_label}] cache for {dataset_name} is ready after waiting; loading {cache_path}",
                    flush=True,
                )
                return _load_tensor_cache_payload(cache_path, image_dtype)
            try:
                lock_age_sec = time.time() - lock_path.stat().st_mtime
                if lock_age_sec > stale_lock_sec:
                    print(
                        f"[{cache_label}] removing stale cache lock for {dataset_name}: {lock_path}",
                        flush=True,
                    )
                    lock_path.unlink()
                    continue
            except FileNotFoundError:
                continue
            if not announced_wait:
                print(
                    f"[{cache_label}] waiting for another process to finish building {dataset_name} -> {cache_path}",
                    flush=True,
                )
                announced_wait = True
            time.sleep(lock_poll_sec)


def _resolve_cache_image_dtype(cache_label):
    specific_env = "VAL_CACHE_IMAGE_DTYPE" if cache_label == "Val Cache" else "TEST_CACHE_IMAGE_DTYPE"
    default_dtype = "fp32" if cache_label == "Val Cache" else "bf16"
    raw = os.getenv(specific_env, os.getenv("CACHE_IMAGE_DTYPE", default_dtype)).strip().lower()
    mapping = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    if raw not in mapping:
        raise ValueError(
            f"Unsupported {specific_env}={raw}. Expected one of fp32/fp16/bf16."
        )
    return raw, mapping[raw]


def _resolve_stage_to_gpu(cache_bytes, device_ids, stage_to_gpu, budget_ratio_env, cache_label):
    if isinstance(stage_to_gpu, str):
        stage_mode = stage_to_gpu.strip().lower()
    else:
        stage_mode = "gpu" if stage_to_gpu else "cpu"
    if stage_mode not in {"auto", "cpu", "gpu"}:
        raise ValueError(
            f"Unsupported stage_to_gpu mode: {stage_to_gpu}. Expected auto/cpu/gpu."
        )

    if stage_mode == "auto":
        budget_ratio = float(os.getenv(budget_ratio_env, "0.6"))
        total_gpu_bytes = min(
            torch.cuda.get_device_properties(gpu_id).total_memory for gpu_id in device_ids
        )
        free_gpu_bytes = []
        for gpu_id in device_ids:
            with torch.cuda.device(gpu_id):
                free_bytes, _ = torch.cuda.mem_get_info()
            free_gpu_bytes.append(free_bytes)
        min_free_gpu_bytes = min(free_gpu_bytes)
        total_budget_bytes = budget_ratio * total_gpu_bytes
        free_budget_bytes = budget_ratio * min_free_gpu_bytes
        use_gpu = cache_bytes <= min(total_budget_bytes, free_budget_bytes)
        print(
            f"[{cache_label}] auto stage decision: "
            f"cache={cache_bytes / (1024 ** 3):.2f} GiB per GPU, "
            f"total_budget={total_budget_bytes / (1024 ** 3):.2f} GiB, "
            f"free_budget={free_budget_bytes / (1024 ** 3):.2f} GiB -> "
            f"{'gpu' if use_gpu else 'cpu'}",
            flush=True,
        )
        return use_gpu

    use_gpu = stage_mode == "gpu"
    print(
        f"[{cache_label}] stage mode forced to {'gpu' if use_gpu else 'cpu'} "
        f"(cache={cache_bytes / (1024 ** 3):.2f} GiB per GPU)",
        flush=True,
    )
    return use_gpu


def _load_cached_tensor_envs(
    cfg,
    datasets,
    num_visible_gpus,
    cache_root,
    num_workers,
    stage_to_gpu,
    load_heads,
    cache_label,
    budget_ratio_env,
    gpu_ids=None,
):
    device_ids = list(range(num_visible_gpus)) if gpu_ids is None else list(gpu_ids)
    cache_root = Path(cache_root) / cfg.model
    image_dtype_name, image_dtype = _resolve_cache_image_dtype(cache_label)
    cpu_cache = {}
    for dataset_name in datasets:
        cache_path = cache_root / f"{dataset_name}.pt"
        cpu_cache[dataset_name] = _ensure_tensor_cache_for_dataset(
            model_name=cfg.model,
            dataset_name=dataset_name,
            data_location=cfg.data_location,
            batch_size=cfg.batch_size,
            num_workers=num_workers,
            cache_path=cache_path,
            cache_label=cache_label,
            image_dtype=image_dtype,
        )

    cache_bytes = 0
    for payload in cpu_cache.values():
        cache_bytes += payload["images"].numel() * payload["images"].element_size()
        cache_bytes += payload["labels"].numel() * payload["labels"].element_size()

    stage_to_gpu = _resolve_stage_to_gpu(
        cache_bytes=cache_bytes,
        device_ids=device_ids,
        stage_to_gpu=stage_to_gpu,
        budget_ratio_env=budget_ratio_env,
        cache_label=cache_label,
    )
    print(
        f"[{cache_label}] image dtype={image_dtype_name}",
        flush=True,
    )

    global_gpu_envs = {}
    for gpu_id in device_ids:
        device = f"cuda:{gpu_id}"
        print(
            f"[{cache_label}] preparing cached tensors for {device} with data_on="
            f"{'gpu' if stage_to_gpu else 'cpu'}",
            flush=True,
        )
        global_gpu_envs[gpu_id] = {"data": {}, "heads": {}}
        for dataset_name in datasets:
            images = cpu_cache[dataset_name]["images"]
            labels = cpu_cache[dataset_name]["labels"]
            if stage_to_gpu:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
            global_gpu_envs[gpu_id]["data"][dataset_name] = {
                "images": images,
                "labels": labels,
            }
            if load_heads:
                global_gpu_envs[gpu_id]["heads"][dataset_name] = get_classification_head(cfg, dataset_name).to(device)
    return global_gpu_envs


def run_final_eval(
    base_encoder,
    datasets,
    cfg,
    gpu_ids,
    cache_root=None,
    stage_to_gpu="auto",
    eval_batch_size=None,
    min_eval_batch_size=32,
    eval_autocast="auto",
):
    eval_num_workers = int(os.getenv("FINAL_EVAL_NUM_WORKERS", "8"))
    results = {}
    base_state_dict = {
        key: value.detach().cpu().clone() for key, value in base_encoder.state_dict().items()
    }
    eval_batch_size = int(eval_batch_size or cfg.batch_size)

    if cache_root:
        cache_envs = _load_cached_tensor_envs(
            cfg=cfg,
            datasets=datasets,
            num_visible_gpus=len(gpu_ids),
            cache_root=cache_root,
            num_workers=eval_num_workers,
            stage_to_gpu=stage_to_gpu,
            load_heads=True,
            cache_label="Test Cache",
            budget_ratio_env="TEST_CACHE_GPU_BUDGET_RATIO",
            gpu_ids=gpu_ids,
        )

        if not final_eval_parallel_enabled(len(gpu_ids)):
            print(
                f"[Final Eval] mode=sequential_cached gpu_ids={[gpu_ids[0]]} datasets={list(datasets)}",
                flush=True,
            )
            device = f"cuda:{gpu_ids[0]}"
            encoder = ImageEncoder(cfg.model)
            encoder.load_state_dict(base_state_dict)
            encoder = encoder.to(device)
            try:
                for dataset_name in datasets:
                    metrics = fast_eval_vram_metrics(
                        encoder,
                        cache_envs[gpu_ids[0]]["data"][dataset_name],
                        cache_envs[gpu_ids[0]]["heads"][dataset_name],
                        batch_size=eval_batch_size,
                        min_batch_size=min_eval_batch_size,
                        autocast_mode=eval_autocast,
                    )
                    print(
                        f"Done evaluating on {dataset_name} via cached tensors.\t "
                        f"Accuracy: {100 * metrics['top1']:.2f}%.\t "
                        f"Loss: {metrics['loss']:.4f}.",
                        flush=True,
                    )
                    results[dataset_name] = metrics
                return results
            finally:
                del encoder
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

        max_workers = min(len(datasets), len(gpu_ids))
        futures = {}
        assignments = {}
        for idx, dataset_name in enumerate(datasets):
            gpu_id = gpu_ids[idx % len(gpu_ids)]
            assignments[dataset_name] = gpu_id
        print(
            f"[Final Eval] mode=parallel_cached gpu_ids={gpu_ids} assignments={assignments}",
            flush=True,
        )

        def _eval_cached_dataset(base_state_dict, dataset_name, cfg, device, env_bundle):
            encoder = ImageEncoder(cfg.model)
            encoder.load_state_dict(base_state_dict)
            encoder = encoder.to(device)
            try:
                metrics = fast_eval_vram_metrics(
                    encoder,
                    env_bundle["data"][dataset_name],
                    env_bundle["heads"][dataset_name],
                    batch_size=eval_batch_size,
                    min_batch_size=min_eval_batch_size,
                    autocast_mode=eval_autocast,
                )
                print(
                    f"Done evaluating on {dataset_name} via cached tensors.\t "
                    f"Accuracy: {100 * metrics['top1']:.2f}%.\t "
                    f"Loss: {metrics['loss']:.4f}.",
                    flush=True,
                )
                return dataset_name, metrics
            finally:
                del encoder
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for idx, dataset_name in enumerate(datasets):
                gpu_id = gpu_ids[idx % len(gpu_ids)]
                futures[
                    executor.submit(
                        _eval_cached_dataset,
                        base_state_dict,
                        dataset_name,
                        cfg,
                        f"cuda:{gpu_id}",
                        cache_envs[gpu_id],
                    )
                ] = dataset_name
            for future in as_completed(futures):
                dataset_name, metrics = future.result()
                results[dataset_name] = metrics
        return results

    if not final_eval_parallel_enabled(len(gpu_ids)):
        print(
            f"[Final Eval] mode=sequential gpu_ids={[gpu_ids[0]]} datasets={list(datasets)}",
            flush=True,
        )
        device = f"cuda:{gpu_ids[0]}"
        for dataset_name in datasets:
            _, metrics = _eval_dataset_on_device(base_state_dict, dataset_name, cfg, device, eval_num_workers)
            results[dataset_name] = metrics
        return results

    max_workers = min(len(datasets), len(gpu_ids))
    futures = {}
    assignments = {}
    for idx, dataset_name in enumerate(datasets):
        gpu_id = gpu_ids[idx % len(gpu_ids)]
        assignments[dataset_name] = gpu_id
    print(
        f"[Final Eval] mode=parallel gpu_ids={gpu_ids} assignments={assignments}",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for idx, dataset_name in enumerate(datasets):
            gpu_id = gpu_ids[idx % len(gpu_ids)]
            futures[
                executor.submit(
                    _eval_dataset_on_device,
                    base_state_dict,
                    dataset_name,
                    cfg,
                    f"cuda:{gpu_id}",
                    eval_num_workers,
                )
            ] = dataset_name

        for future in as_completed(futures):
            dataset_name, metrics = future.result()
            results[dataset_name] = metrics
    return results


def summarize_final_metrics(results, cfg):
    per_dataset_top1 = {}
    per_dataset_normalized = {}
    per_dataset_loss = {}
    for dataset_name, metrics in results.items():
        top1 = float(metrics["top1"])
        per_dataset_top1[dataset_name] = top1
        per_dataset_loss[dataset_name] = float(metrics["loss"])
        denominator = cfg.finetuning_accuracies.get(dataset_name)
        per_dataset_normalized[dataset_name] = (
            top1 / float(denominator) if denominator is not None and float(denominator) > 0 else None
        )

    avg_top1 = float(np.mean(list(per_dataset_top1.values())))
    available_normalized = [value for value in per_dataset_normalized.values() if value is not None]
    avg_normalized_top1 = (
        float(np.mean(available_normalized)) if available_normalized else None
    )
    avg_loss = float(np.mean(list(per_dataset_loss.values())))
    return {
        "avg_top1": avg_top1,
        "avg_normalized_top1": avg_normalized_top1,
        "avg_loss": avg_loss,
        "per_dataset_top1": per_dataset_top1,
        "per_dataset_normalized_top1": per_dataset_normalized,
        "per_dataset_loss": per_dataset_loss,
    }


def warmup_cuda_backends(num_visible_gpus):
    for gpu_id in range(num_visible_gpus):
        torch.linalg.solve(
            torch.eye(2, device=f"cuda:{gpu_id}"),
            torch.ones(2, 2, device=f"cuda:{gpu_id}"),
        )


def _build_val_tensor_cache_for_dataset(model_name, dataset_name, data_location, batch_size, num_workers, cache_path):
    return _build_tensor_cache_for_dataset(
        model_name=model_name,
        dataset_name=dataset_name,
        data_location=data_location,
        batch_size=batch_size,
        num_workers=num_workers,
        cache_path=cache_path,
        cache_label="Val Cache",
    )


def load_cached_val_envs(
    cfg,
    datasets,
    num_visible_gpus,
    cache_root="artifacts/cache/iso_val_tensors",
    num_workers=0,
    stage_to_gpu="auto",
    load_heads=True,
):
    return _load_cached_tensor_envs(
        cfg=cfg,
        datasets=datasets,
        num_visible_gpus=num_visible_gpus,
        cache_root=cache_root,
        num_workers=num_workers,
        stage_to_gpu=stage_to_gpu,
        load_heads=load_heads,
        cache_label="Val Cache",
        budget_ratio_env="VAL_CACHE_GPU_BUDGET_RATIO",
        gpu_ids=None,
    )


def load_cached_test_envs(
    cfg,
    datasets,
    num_visible_gpus,
    cache_root="artifacts/cache/iso_test_tensors_bf16",
    num_workers=0,
    stage_to_gpu="auto",
    load_heads=True,
    gpu_ids=None,
):
    return _load_cached_tensor_envs(
        cfg=cfg,
        datasets=datasets,
        num_visible_gpus=num_visible_gpus,
        cache_root=cache_root,
        num_workers=num_workers,
        stage_to_gpu=stage_to_gpu,
        load_heads=load_heads,
        cache_label="Test Cache",
        budget_ratio_env="TEST_CACHE_GPU_BUDGET_RATIO",
        gpu_ids=gpu_ids,
    )


def build_trial_queue(num_visible_gpus):
    gpu_queue = queue.Queue()
    for gpu_id in range(num_visible_gpus):
        gpu_queue.put(gpu_id)
    return gpu_queue


def load_activation_covariances(raw_act_path, task_vectors, datasets, sigma_cache_path=None):
    selected_keys = get_selected_module_keys(task_vectors[0].vector)
    if sigma_cache_path and os.path.exists(sigma_cache_path):
        print(f"[Act Cov] loading sigma cache from {sigma_cache_path}", flush=True)
        return torch.load(sigma_cache_path, map_location="cpu")

    print(f"[Act Cov] building sigma cache from {raw_act_path}", flush=True)
    raw_acts = torch.load(raw_act_path, map_location="cpu")
    cached_inputs = {}
    for key in selected_keys:
        layer_name = get_activation_layer_name(key)
        print(f"[Act Cov] layer={layer_name}", flush=True)
        cached_inputs[key] = {
            "vectors": torch.stack([task_vector.vector[key] for task_vector in task_vectors]),
            "sigmas": [],
            "module_type": get_module_type(key),
        }
        for dataset_name in datasets:
            x = torch.cat(raw_acts[dataset_name][layer_name]["input"], dim=0).float()
            x = x.reshape(-1, x.shape[-1])
            sigma = (x.T @ x) / max(x.shape[0], 1)
            cached_inputs[key]["sigmas"].append(sigma.cpu())
    del raw_acts
    if sigma_cache_path:
        Path(sigma_cache_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(cached_inputs, sigma_cache_path)
        print(f"[Act Cov] saved sigma cache to {sigma_cache_path}", flush=True)
    return cached_inputs
