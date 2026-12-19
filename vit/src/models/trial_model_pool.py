"""One exclusively leased encoder per device for repeated BO evaluations."""
from contextlib import contextmanager
from copy import deepcopy
import threading

import torch

from src.models.modeling import ImageEncoder


class TrialModelPool:
    """Reset every weight from a fixed checkpoint before each evaluation.

    A lease covers both updating weights and evaluating them. Different devices
    have independent models/locks; callers sharing a device cannot overwrite a
    model while it is being evaluated. Close after BO workers have joined.
    Ordinary TaskVector.apply_to retains its fresh-model ownership semantics.
    """

    def __init__(self, model_name, checkpoint, encoder_factory=ImageEncoder):
        self.model_name = model_name
        self.checkpoint = checkpoint
        self.encoder_factory = encoder_factory
        self._lock = threading.Lock()
        self._entries = {}
        self._template = None
        self._base = None
        self._closed = False

    @staticmethod
    def _device_key(device):
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        return "cpu" if device.type == "cpu" else str(device)

    def _initialize(self):
        # Called while holding _lock. Build CLIP (including its temporary text
        # tower) only once for this pool, rather than once for every trial.
        if self._template is None:
            state = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
            template = self.encoder_factory(self.model_name).cpu()
            template.load_state_dict(state, strict=True)
            template.eval()
            self._base = {key: value.detach().cpu().clone() for key, value in state.items()}
            self._template = template

    @contextmanager
    def acquire(self, device, vector, scaling_coef=1.0):
        key = self._device_key(device)
        with self._lock:
            if self._closed:
                raise RuntimeError("TrialModelPool is closed")
            entry = self._entries.setdefault(key, {"lock": threading.Lock(), "model": None})
        with entry["lock"]:
            if self._closed:
                raise RuntimeError("TrialModelPool is closed")
            if entry["model"] is None:
                with self._lock:
                    self._initialize()
                    template = self._template
                entry["model"] = deepcopy(template).to(key)
            model = entry["model"]
            missing = self._base.keys() - vector.keys()
            if missing:
                raise ValueError(f"Incomplete BO vector; missing {sorted(missing)}")
            for name, base in self._base.items():
                if vector[name].shape != base.shape:
                    raise ValueError(f"BO vector shape mismatch: {name}")
            with torch.no_grad():
                # Preserve original apply_to arithmetic/device order. Never add
                # a delta to the previous trial's weights, even after failure.
                state = {
                    name: base.to(vector[name].device) + scaling_coef * vector[name]
                    for name, base in self._base.items()
                }
                model.load_state_dict(state, strict=True)
                model.eval()
                del state
            yield model

    def close(self):
        with self._lock:
            self._closed = True
            entries = list(self._entries.values())
        for entry in entries:
            with entry["lock"]:
                entry["model"] = None
        with self._lock:
            self._template = None
            self._base = None
            self._entries.clear()
