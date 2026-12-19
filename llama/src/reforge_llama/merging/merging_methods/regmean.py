import os
import gc
import pickle
import re
from pathlib import Path

from tqdm import tqdm

import torch
from .merger import Merger
from .regmean_utils import compute_grams, cleanup_task_loader, reduce_non_diag
from .utils import *
from ..taskloader import TaskLoader


_LAYER_NAME_RE = re.compile(r"^model\.layers\.(\d+)\.")


def _merge_progress_unit_name(param_name: str) -> str:
    """
    Group parameter names into coarse merge stages so we can show a stable
    layer-level progress indicator on screen.
    """
    m = _LAYER_NAME_RE.match(param_name)
    if m:
        return f"layer {int(m.group(1)) + 1}"
    if param_name.startswith("model.embed"):
        return "embeddings"
    if param_name.startswith("lm_head"):
        return "lm_head"
    return "non_layer"


def _load_any_cache(path: Path):
    """
    Load cache payload from .pt/.pth (torch) or .pkl (pickle).
    """
    suffix = path.suffix.lower()
    if suffix in {".pkl", ".pickle"}:
        with open(path, "rb") as f:
            return pickle.load(f)
    return torch.load(str(path), map_location="cpu", mmap=True)


def _normalize_task_grams(task_payload: dict):
    """
    Normalize one task's gram dict key style:
    - accepts both module names and '*.weight'
    - returns module-name keyed dict on CPU tensors
    """
    out = {}
    for k, v in task_payload.items():
        if not isinstance(v, torch.Tensor):
            continue
        mk = k[:-7] if k.endswith(".weight") else k
        out[mk] = v.detach().cpu()
    return out


def _convert_stacked_grams(stacked: dict, exam_datasets: list[str]):
    """
    Convert stacked gram format:
      {param_name(.weight): Tensor[T, in, in]}
    to RegMean cache format:
      {task_name: {module_name: Tensor[in, in]}}
    """
    n_tasks = len(exam_datasets)
    out = {task: {} for task in exam_datasets}
    for param_name, gram in stacked.items():
        if not isinstance(gram, torch.Tensor):
            continue
        if gram.ndim != 3:
            continue
        if gram.shape[0] != n_tasks:
            raise ValueError(
                f"Stacked gram task dimension mismatch for key={param_name}: "
                f"cache has {gram.shape[0]} tasks, run needs {n_tasks} tasks ({exam_datasets})"
            )
        module_name = param_name[:-7] if param_name.endswith(".weight") else param_name
        for idx, task in enumerate(exam_datasets):
            out[task][module_name] = gram[idx].detach().cpu()
    return out


def _load_regmean_gram_cache(cache_fp: Path, exam_datasets: list[str]):
    """
    Supports:
    1) RegMean native cache:
       {"tasks": {task: {module: gram}}} or {task: {module: gram}}
    2) Stacked tensor cache:
       {param: [T,in,in]}
    """
    payload = _load_any_cache(cache_fp)
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported gram cache format: {cache_fp}")

    if "tasks" in payload and isinstance(payload["tasks"], dict):
        return (
            {task: _normalize_task_grams(task_payload) for task, task_payload in payload["tasks"].items()},
            "regmean_native",
        )

    if all(task in payload and isinstance(payload[task], dict) for task in exam_datasets):
        return ({task: _normalize_task_grams(payload[task]) for task in exam_datasets}, "regmean_flat")

    if "grams_by_param" in payload and isinstance(payload["grams_by_param"], dict):
        return (_convert_stacked_grams(payload["grams_by_param"], exam_datasets), "stacked_named")

    if payload and all(isinstance(v, torch.Tensor) and v.ndim == 3 for v in payload.values()):
        return (_convert_stacked_grams(payload, exam_datasets), "stacked_direct")

    raise ValueError(f"Unrecognized gram cache schema: {cache_fp}")


def _normalize_regmean_task_names(task_names: str) -> list[str]:
    alias = {
        "instruction": "Tulu3IF",
        "tulu3if": "Tulu3IF",
        "math": "DartMath",
        "dartmath": "DartMath",
        "coding": "MagiCoder",
        "code": "MagiCoder",
        "coda": "MagiCoder",
        "magicoder": "MagiCoder",
        "safety": "WildguardMix",
        "safe": "WildguardMix",
        "wildguardmix": "WildguardMix",
        "multilingual": "Aya",
        "multi": "Aya",
        "aya": "Aya",
    }
    raw = [t.strip() for t in re.split(r"[,\-]", task_names) if t.strip()]
    out = []
    for t in raw:
        key = t.lower()
        if key not in alias:
            raise ValueError(
                f"Unsupported RegMean task name '{t}'. "
                "Supported aliases: instruction|tulu3if, math|dartmath, "
                "coding|magicoder, safety|wildguardmix, multilingual|aya."
            )
        out.append(alias[key])
    return out


def _default_gram_pkls_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "gram_pkls"


def _load_single_task_gram_pkl(cache_fp: Path) -> dict:
    payload = _load_any_cache(cache_fp)
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported single-task gram cache format: {cache_fp}")
    return _normalize_task_grams(payload)


def _try_preload_gram_pkls(exam_datasets: list[str], gram_cache: dict) -> None:
    if os.getenv("REGMEAN_PRELOAD_3TASK_GRAMS", "1") != "1":
        return
    gram_dir = Path(os.getenv("REGMEAN_3TASK_GRAM_DIR", str(_default_gram_pkls_dir()))).expanduser().resolve()
    mapping = {
        "Tulu3IF": "instruction_1000_shot_gram.pkl",
        "DartMath": "math_1000_shot_gram.pkl",
        "MagiCoder": "coding_1000_shot_gram.pkl",
        "WildguardMix": "safety_1000_shot_gram.pkl",
        "Aya": "multilingual_1000_shot_gram.pkl",
    }
    for task_name in exam_datasets:
        if task_name in gram_cache:
            continue
        filename = mapping.get(task_name)
        if not filename:
            continue
        fp = gram_dir / filename
        if not fp.exists():
            continue
        try:
            gram_cache[task_name] = _load_single_task_gram_pkl(fp)
            print(f"[RegMean] preloaded 1000-shot gram cache for task={task_name}: {fp}")
        except Exception as e:
            print(f"[RegMean] failed to preload {fp}: {e}")


_LAYER_RE = re.compile(r"model\.layers\.(\d+)\.")


def _extract_layer_idx(param_name: str):
    match = _LAYER_RE.search(param_name)
    if match is None:
        return None
    return int(match.group(1))


def _count_total_layers(param_names) -> int:
    return len({_extract_layer_idx(name) for name in param_names if _extract_layer_idx(name) is not None})

class RegMean(Merger):
    def __init__(self, base_model, ft_models, save_path):
        super().__init__(base_model, ft_models, save_path)

    def _prepare_merge_context(self, task_names: str):
        sample_size = int(os.getenv("REGMEAN_SAMPLE_SIZE", "1000"))
        skip_closed_form = os.getenv("REGMEAN_SKIP_CLOSED_FORM", "0") == "1"
        gram_cache_path = os.getenv("REGMEAN_GRAM_CACHE_PATH", "").strip()
        write_gram_cache = os.getenv("REGMEAN_GRAM_CACHE_WRITE", "1") == "1"
        gram_cache_save_path = os.getenv("REGMEAN_GRAM_CACHE_SAVE_PATH", "").strip()
        regmean_device = os.getenv("REGMEAN_DEVICE", "auto").strip().lower()
        regmean_solve_device = os.getenv("REGMEAN_SOLVE_DEVICE", "auto").strip().lower()
        verbose_merge = os.getenv("REGMEAN_VERBOSE_MERGE", "1") == "1"
        if regmean_device in ("", "auto"):
            run_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        elif regmean_device in ("cpu", "cuda", "cuda:0"):
            run_device = "cuda:0" if regmean_device.startswith("cuda") else "cpu"
        else:
            raise ValueError(f"Unsupported REGMEAN_DEVICE={regmean_device}. Use auto|cpu|cuda")
        if run_device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("REGMEAN_DEVICE requests CUDA but CUDA is not available.")
        if regmean_solve_device in ("", "auto"):
            solve_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        elif regmean_solve_device in ("cpu", "cuda", "cuda:0"):
            solve_device = "cuda:0" if regmean_solve_device.startswith("cuda") else "cpu"
        else:
            raise ValueError(
                f"Unsupported REGMEAN_SOLVE_DEVICE={regmean_solve_device}. Use auto|cpu|cuda"
            )
        if solve_device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("REGMEAN_SOLVE_DEVICE requests CUDA but CUDA is not available.")
        print(f"[RegMean] run_device={run_device}")
        print(f"[RegMean] solve_device={solve_device}")

        exam_datasets = _normalize_regmean_task_names(task_names)

        all_param_names = set()
        model_params = self.base_model.state_dict()
        all_param_names.update(model_params.keys())
        ft_state_dicts = [m.state_dict() for m in self.ft_ckpts]
        ordered_param_names = sorted(all_param_names)

        gram_cache = {}
        loaded_cache_tasks = set()
        loaded_cache_format = None
        if gram_cache_path:
            cache_fp = Path(gram_cache_path)
            if cache_fp.exists():
                gram_cache, loaded_cache_format = _load_regmean_gram_cache(cache_fp, exam_datasets)
                loaded_cache_tasks = set(gram_cache.keys())
                print(
                    f"[RegMean] loaded gram cache: {cache_fp} "
                    f"(format={loaded_cache_format}, tasks={sorted(loaded_cache_tasks)})"
                )

        # Directly reuse existing 1000-shot gram caches (instruction/math/coding/safety/multilingual).
        _try_preload_gram_pkls(exam_datasets=exam_datasets, gram_cache=gram_cache)

        for idx, dataset_name in enumerate(exam_datasets):
            if dataset_name in gram_cache:
                print(f"[RegMean] reuse cached grams for task={dataset_name}")
                continue
            finetuned_model = self.ft_ckpts[idx]
            task_loader = TaskLoader(dataset_name, self.base_model, self.tokenizer, sample_size=sample_size)
            trainer = task_loader.trainer
            dataloader = trainer.get_train_dataloader()
            with torch.no_grad():
                grams = compute_grams(trainer, finetuned_model, dataloader, force_device=run_device)
            gram_cache[dataset_name] = grams
            cleanup_task_loader(task_loader)
            del finetuned_model, grams
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        cache_write_target = None
        if write_gram_cache:
            if gram_cache_save_path:
                cache_write_target = Path(gram_cache_save_path)
            elif gram_cache_path:
                cache_write_target = Path(gram_cache_path)

        if cache_write_target is not None and loaded_cache_format not in (None, "regmean_native", "regmean_flat"):
            # Avoid clobbering stacked source caches with RegMean-native payload.
            if not gram_cache_save_path:
                inferred_name = "regmean_gram_cache_from_stacked.pt"
                cache_write_target = Path(self.save_path) / inferred_name
                print(
                    f"[RegMean] source cache is {loaded_cache_format}; write redirected to {cache_write_target}"
                )

        if cache_write_target is not None:
            cache_fp = cache_write_target
            cache_fp.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "format": "regmean_gram_cache_v1",
                "tasks": gram_cache,
            }
            tmp_path = cache_fp.with_suffix(cache_fp.suffix + ".tmp")
            torch.save(payload, str(tmp_path))
            os.replace(str(tmp_path), str(cache_fp))
            print(
                f"[RegMean] gram cache updated: {cache_fp} "
                f"(tasks={sorted(gram_cache.keys())})"
            )

        self.ft_ckpts = []
        gc.collect()

        return {
            "all_param_names": all_param_names,
            "ordered_param_names": ordered_param_names,
            "ft_state_dicts": ft_state_dicts,
            "gram_cache": gram_cache,
            "exam_datasets": exam_datasets,
            "skip_closed_form": skip_closed_form,
            "solve_device": solve_device,
            "verbose_merge": verbose_merge,
        }

    def _compute_avg_params(self, reduction, ctx):
        all_param_names = ctx["all_param_names"]
        ordered_param_names = ctx.get("ordered_param_names", sorted(all_param_names))
        ft_state_dicts = ctx["ft_state_dicts"]
        gram_cache = ctx["gram_cache"]
        exam_datasets = ctx["exam_datasets"]
        solve_device = ctx["solve_device"]
        verbose_merge = ctx["verbose_merge"]
        total_params = len(all_param_names)
        total_layers = _count_total_layers(all_param_names)
        seen_layers = set()

        with torch.no_grad():
            avg_params = {}
            merge_units = []
            last_unit = None
            for name in ordered_param_names:
                unit = _merge_progress_unit_name(name)
                if unit != last_unit:
                    merge_units.append(unit)
                    last_unit = unit

            merge_unit_bar = tqdm(total=len(merge_units), desc="RegMean merge layers")
            current_unit = None
            completed_units = 0

            try:
                for param_idx, name in enumerate(
                    tqdm(ordered_param_names, desc=f"Merging reduction={reduction}"),
                    start=1,
                ):
                    unit = _merge_progress_unit_name(name)
                    if unit != current_unit:
                        current_unit = unit
                        completed_units += 1
                        merge_unit_bar.update(1)
                        merge_unit_bar.set_postfix_str(f"{completed_units}/{len(merge_units)} {unit}")
                        tqdm.write(f"[RegMean] merge progress: {completed_units}/{len(merge_units)} ({unit})")

                    layer_idx = _extract_layer_idx(name)
                    if layer_idx is not None and layer_idx not in seen_layers:
                        seen_layers.add(layer_idx)
                        print(
                            f"[RegMean] layer progress {len(seen_layers)}/{total_layers} "
                            f"| param {param_idx}/{total_params} | layer={layer_idx} | {name}",
                            flush=True,
                        )

                    h_avged = False
                    if name.endswith('.weight') and not name.startswith('lm_head'):
                        module_name = name[:-len('.weight')]
                        if module_name in gram_cache[exam_datasets[0]]:
                            if verbose_merge:
                                print(f"[RegMean] solving {name} on {solve_device}")
                            sum_gram = None
                            sum_gram_m_ws = None
                            for model_id, dataset_name in enumerate(exam_datasets):
                                param_grams = gram_cache[dataset_name][module_name].detach().cpu()
                                param_grams = reduce_non_diag(param_grams, a=reduction) # avoid degeneration
                                param = ft_state_dicts[model_id][name].detach().cpu().to(dtype=param_grams.dtype)
                                gram_m_w = torch.matmul(param_grams, param.transpose(0, 1))
                                if sum_gram is None:
                                    sum_gram = param_grams.clone()
                                    sum_gram_m_ws = gram_m_w.clone()
                                else:
                                    sum_gram.add_(param_grams)
                                    sum_gram_m_ws.add_(gram_m_w)
                                del param_grams, param, gram_m_w
                                gc.collect()
                            sum_gram_f32 = sum_gram.to(device=solve_device, dtype=torch.float32)
                            sum_gram_m_ws_dev = sum_gram_m_ws.to(device=solve_device)
                            try:
                                wt = torch.linalg.solve(
                                    sum_gram_f32,
                                    sum_gram_m_ws_dev.to(dtype=sum_gram_f32.dtype),
                                ).to(dtype=sum_gram_m_ws_dev.dtype)
                            except RuntimeError as e:
                                print(
                                    f"[RegMean] solve failed for {name}; fallback to pinv on {solve_device}: {e}",
                                    flush=True,
                                )
                                wt = torch.matmul(
                                    torch.linalg.pinv(sum_gram_f32).to(dtype=sum_gram_m_ws_dev.dtype),
                                    sum_gram_m_ws_dev,
                                )
                            avg_params[name] = wt.transpose(0, 1).cpu()
                            del sum_gram_f32, sum_gram_m_ws_dev, sum_gram, sum_gram_m_ws, wt
                            h_avged = True

                    if not h_avged: # if not averaged with regmean, then do simple avg
                        filtered_model_params = None
                        for model_id in range(len(exam_datasets)):
                            if not name.startswith('model.embed') and not name.startswith('lm_head'): # embed_tokens.weight have incompatible dimensions due to vocab size difference
                                filtered_model_param = ft_state_dicts[model_id][name].detach().cpu()
                                if filtered_model_params is None:
                                    filtered_model_params = filtered_model_param.clone()
                                else:
                                    filtered_model_params.add_(filtered_model_param)
                                del filtered_model_param
                                gc.collect()
                        if filtered_model_params is not None:
                            avg_params[name] = filtered_model_params.div(len(exam_datasets))
                return avg_params
            finally:
                merge_unit_bar.close()

    def merge(self, **kwargs):
        self.merge_many(
            reductions=[kwargs["reduction"]],
            save_paths=[self.save_path],
            task_names=kwargs["task_names"],
        )

    def merge_many(self, reductions, save_paths, task_names):
        if len(reductions) != len(save_paths):
            raise ValueError("reductions and save_paths must have the same length.")

        ctx = self._prepare_merge_context(task_names=task_names)
        exam_datasets = ctx["exam_datasets"]
        skip_closed_form = ctx["skip_closed_form"]

        try:
            for reduction, save_dir in zip(reductions, save_paths):
                reduction = float(reduction)
                print(f"[RegMean] batch merge reduction={reduction} save_dir={save_dir}")
                if skip_closed_form:
                    with torch.no_grad():
                        avg_params = {}
                        ordered_param_names = ctx.get("ordered_param_names", sorted(ctx["all_param_names"]))
                        total_params = len(ordered_param_names)
                        total_layers = _count_total_layers(ordered_param_names)
                        seen_layers = set()
                        for param_idx, name in enumerate(
                            tqdm(ordered_param_names, desc=f"Merging (smoke-shortcut) reduction={reduction}"),
                            start=1,
                        ):
                            layer_idx = _extract_layer_idx(name)
                            if layer_idx is not None and layer_idx not in seen_layers:
                                seen_layers.add(layer_idx)
                                print(
                                    f"[RegMean] layer progress {len(seen_layers)}/{total_layers} "
                                    f"| param {param_idx}/{total_params} | layer={layer_idx} | {name}",
                                    flush=True,
                                )
                            if name.startswith('model.embed') or name.startswith('lm_head'):
                                continue
                            filtered_model_params = None
                            for ft_state_dict in ctx["ft_state_dicts"]:
                                filtered_model_param = ft_state_dict[name].detach().cpu()
                                if filtered_model_params is None:
                                    filtered_model_params = filtered_model_param.clone()
                                else:
                                    filtered_model_params.add_(filtered_model_param)
                                del filtered_model_param
                            if filtered_model_params is not None:
                                avg_params[name] = filtered_model_params.div(len(ctx["ft_state_dicts"]))
                else:
                    avg_params = self._compute_avg_params(reduction=reduction, ctx=ctx)

                self.base_model.load_state_dict(avg_params, strict=False)
                self.base_model.save_pretrained(save_dir)
                self.tokenizer.save_pretrained(save_dir)
                del avg_params
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        finally:
            del ctx
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
