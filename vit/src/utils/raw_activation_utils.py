import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torch.utils._python_dispatch import TorchDispatchMode

from src.datasets.common import maybe_dictionarize
from src.datasets.registry import get_dataset
from src.models.modeling import ImageEncoder
from src.utils.variables_and_paths import get_finetuned_path


def setup_seed(seed=0):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def _aliases(candidate, target):
    """Return whether two tensors share storage, without relying on equal values."""
    if not (torch.is_tensor(candidate) and torch.is_tensor(target)):
        return False
    try:
        return torch._C._is_alias_of(candidate, target)
    except (AttributeError, RuntimeError):
        # `_is_alias_of` is present in the supported PyTorch versions.  Keep a
        # storage-based fallback for environments where that private helper is
        # unavailable.
        try:
            candidate_storage = candidate.untyped_storage()
            target_storage = target.untyped_storage()
        except AttributeError:
            candidate_storage = candidate.storage()
            target_storage = target.storage()
        return candidate_storage.data_ptr() == target_storage.data_ptr()


class _OutProjInputCaptureMode(TorchDispatchMode):
    """Capture the operand passed to functional ``linear(out_proj.weight)``.

    ``nn.MultiheadAttention`` uses ``out_proj.weight`` through
    ``torch.nn.functional.linear`` rather than by calling the ``out_proj``
    module.  At dispatcher level, linear is normally represented as ``addmm``
    (or ``mm`` when there is no bias), with a transposed view of the weight.
    """

    def __init__(self, out_proj_weight, callback):
        super().__init__()
        self.out_proj_weight = out_proj_weight
        self.callback = callback
        self.num_captures = 0

    def _capture_if_target(self, x, weight, *, transposed_weight):
        expected_shape = (
            tuple(reversed(self.out_proj_weight.shape))
            if transposed_weight
            else tuple(self.out_proj_weight.shape)
        )
        if tuple(weight.shape) != expected_shape:
            return
        if not _aliases(weight, self.out_proj_weight):
            return
        self.callback(x)
        self.num_captures += 1

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten.linear.default and len(args) >= 2:
            self._capture_if_target(args[0], args[1], transposed_weight=False)
        elif func is torch.ops.aten.addmm.default and len(args) >= 3:
            self._capture_if_target(args[1], args[2], transposed_weight=True)
        elif func is torch.ops.aten.mm.default and len(args) >= 2:
            self._capture_if_target(args[0], args[1], transposed_weight=True)
        return func(*args, **kwargs)


class _ForwardOverrideHandle:
    """Small removable-handle equivalent for a temporary instance override."""

    def __init__(self, module, replacement):
        self.module = module
        self.had_instance_forward = "forward" in module.__dict__
        self.previous_instance_forward = module.__dict__.get("forward")
        self.replacement = replacement
        module.forward = replacement

    def remove(self):
        if self.module is None:
            return
        if self.module.__dict__.get("forward") is self.replacement:
            if self.had_instance_forward:
                self.module.forward = self.previous_instance_forward
            else:
                del self.module.forward
        self.module = None


class InputActivationCollector:
    """
    Collect weight-aligned input activations compatible with the WUDI raw activation format.

    Saved structure:
      task_data[layer_name] = {"input": [tensor]}
    where tensor is a single CPU fp16 tensor with exactly `shot` samples on the batch axis.
    """

    def __init__(self, store_dtype=torch.float16):
        self.data = {}
        self.handles = []
        self.store_dtype = store_dtype

    def _append(self, key, x):
        if key not in self.data:
            self.data[key] = {"input": []}
        self.data[key]["input"].append(x.detach().cpu().to(self.store_dtype))

    def _pre_hook(self, key):
        def fn(module, inputs):
            if not inputs:
                return
            x = inputs[0]
            if not torch.is_tensor(x):
                return
            self._append(key, x)

        return fn

    def _reshape_out_proj_input(self, x, query, batch_first):
        """Restore functional linear's flattened operand to MHA output layout."""
        if query.dim() == 2:
            return x.reshape(query.shape[0], -1)
        if query.dim() != 3:
            raise RuntimeError(
                f"Unsupported MultiheadAttention query shape={tuple(query.shape)}"
            )

        if batch_first:
            batch_size, target_length = query.shape[:2]
            return x.reshape(target_length, batch_size, -1).transpose(0, 1)
        target_length, batch_size = query.shape[:2]
        return x.reshape(target_length, batch_size, -1)

    def _wrap_attention_forward(self, key, module):
        original_forward = module.forward

        def forward(*args, **kwargs):
            query = args[0] if args else kwargs.get("query")
            if not torch.is_tensor(query):
                raise RuntimeError(f"Could not identify query tensor for {key}")

            def capture(x):
                restored = self._reshape_out_proj_input(
                    x,
                    query=query,
                    batch_first=bool(getattr(module, "batch_first", False)),
                )
                self._append(key, restored)

            mode = _OutProjInputCaptureMode(module.out_proj.weight, capture)
            with mode:
                output = original_forward(*args, **kwargs)
            if mode.num_captures != 1:
                raise RuntimeError(
                    f"Expected exactly one functional out projection for {key}, "
                    f"captured {mode.num_captures}. Refusing to cache a semantically "
                    "misaligned attention activation."
                )
            return output

        return forward

    def register(self, model):
        for name, module in model.named_modules():
            if name.endswith(".attn"):
                self.handles.append(
                    module.register_forward_pre_hook(self._pre_hook(f"{name}.in_proj"))
                )
                self.handles.append(
                    _ForwardOverrideHandle(
                        module,
                        self._wrap_attention_forward(f"{name}.out_proj", module),
                    )
                )
            elif name.endswith(".mlp.c_fc"):
                self.handles.append(module.register_forward_pre_hook(self._pre_hook(name)))
            elif name.endswith(".mlp.c_proj"):
                self.handles.append(module.register_forward_pre_hook(self._pre_hook(name)))

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


def infer_batch_dim(x, observed_bs_hint):
    if x.dim() != 3:
        raise ValueError(f"Expected 3D activation tensor, got shape={tuple(x.shape)}")
    if x.shape[0] == observed_bs_hint:
        return 0
    if x.shape[1] == observed_bs_hint:
        return 1
    return 1


def trim_and_stack_to_shot(layer_inputs, shot, observed_bs_hint):
    if not layer_inputs:
        raise ValueError("layer_inputs is empty")

    bdim = infer_batch_dim(layer_inputs[0], observed_bs_hint)
    x_cat = torch.cat(layer_inputs, dim=bdim)
    total = x_cat.shape[bdim]
    if total < shot:
        raise RuntimeError(f"Not enough samples after concat: total={total} < shot={shot}")

    if bdim == 0:
        return x_cat[:shot, ...]
    return x_cat[:, :shot, ...]


def sample_train_indices(train_dataset, shot, seed):
    total = len(train_dataset)
    if shot > total:
        raise ValueError(f"Requested shot={shot}, but dataset only has {total} samples")
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(total, generator=g).tolist()
    return perm[:shot]


def build_exact_shot_loader(train_dataset, indices, batch_size, num_workers):
    subset = Subset(train_dataset, indices)
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def build_finetuned_encoder(model_name, dataset_name, model_location, device):
    checkpoint_path = get_finetuned_path(model_location, dataset_name, model_name)
    image_encoder = ImageEncoder.load(model_name, checkpoint_path)
    return image_encoder.to(device).eval()


def collect_exact_shot_task_activations(
    model_name,
    dataset_name,
    shot,
    seed,
    batch_size,
    num_workers,
    data_location,
    model_location,
    device,
    store_dtype=torch.float16,
):
    image_encoder = build_finetuned_encoder(model_name, dataset_name, model_location, device)
    dataset = get_dataset(
        dataset_name,
        image_encoder.val_preprocess,
        location=data_location,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    indices = sample_train_indices(dataset.train_dataset, shot=shot, seed=seed)
    loader = build_exact_shot_loader(
        dataset.train_dataset,
        indices=indices,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    collector = InputActivationCollector(store_dtype=store_dtype)
    collector.register(image_encoder)

    observed_bs_hint = min(batch_size, shot)
    num_seen = 0
    with torch.no_grad():
        for batch in loader:
            data = maybe_dictionarize(batch)
            images = data["images"].to(device)
            _ = image_encoder(images)
            num_seen += int(images.shape[0])

    collector.remove()

    task_data = {}
    for key, payload in collector.data.items():
        if "input" not in payload:
            continue
        stacked = trim_and_stack_to_shot(
            payload["input"],
            shot=shot,
            observed_bs_hint=observed_bs_hint,
        )
        task_data[key] = {"input": [stacked]}

    del image_encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "dataset": dataset_name,
        "num_seen": num_seen,
        "sampled_indices": indices,
        "task_data": task_data,
    }


def save_manifest(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
