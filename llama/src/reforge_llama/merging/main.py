import os
import hashlib
import re
from pathlib import Path

from .prepare_args import create_parser, prepare_args


def _normalize_task_name(task_name: str) -> str:
    aliases = {
        "code": "coding",
        "coda": "coding",
        "coding": "coding",
        "magicoder": "coding",
        "safe": "safety",
        "safety": "safety",
        "wildguardmix": "safety",
        "multi": "multilingual",
        "multilingual": "multilingual",
        "aya": "multilingual",
        "instruction": "instruction",
        "tulu3if": "instruction",
        "math": "math",
        "dartmath": "math",
    }
    key = task_name.strip().lower()
    if key not in aliases:
        raise ValueError(
            f"Unsupported task name '{task_name}'. "
            f"Supported: instruction, math, coding(code/coda), safety(safe), multilingual(multi)."
        )
    return aliases[key]


def _compact_task_group_label(task_group: str) -> str:
    """Shorten common task-group labels for save path readability."""
    if not task_group:
        return task_group
    raw = re.split(r"[,\-]", task_group)
    normalized = []
    seen = set()
    for t in raw:
        if not t.strip():
            continue
        nt = _normalize_task_name(t)
        if nt not in seen:
            seen.add(nt)
            normalized.append(nt)
    if normalized == ["coding", "safety", "multilingual"]:
        return "csm"
    return task_group


def get_ft_ckpts(base_model, task_names=None):
    from reforge_llama.setup.common import MODEL_REPOS
    model_name = str(base_model).rstrip('/').split('/')[-1]
    for repo in MODEL_REPOS.values():
        candidate = repo.split('/')[-1]
        if candidate.lower() in str(base_model).lower():
            model_name = candidate
            break
    else:
        if Path(base_model).is_dir():
            raise ValueError("Local base path must identify Llama-3.2-3B or Llama-3.1-8B")
    if task_names:
        if isinstance(task_names, str):
            raw = re.split(r"[,\-]", task_names)
        else:
            raw = list(task_names)
        normalized = [_normalize_task_name(t) for t in raw if t.strip()]
        # keep order while deduplicating
        seen = set()
        final_tasks = []
        for t in normalized:
            if t not in seen:
                seen.add(t)
                final_tasks.append(t)
        if not final_tasks:
            raise ValueError("No valid task names parsed from --task_names.")
    else:
        final_tasks = ['instruction', 'math', 'coding', 'safety', 'multilingual']
    return [f'MergeBench/{model_name}_{task_name}' for task_name in final_tasks]


def _safe_path_component(value: str) -> str:
    value = str(value).strip().rstrip("/")
    value = os.path.basename(value) or value.replace("/", "_")
    return re.sub(r"[^a-zA-Z0-9._\-]", "_", value)


def _build_save_path(args, kwargs, task_group, kwargs_str) -> Path:
    base_tag = _safe_path_component(args.base_model)
    save_root = Path(args.save_path).expanduser()
    save_name = args.algo
    if task_group:
        safe_task_group = re.sub(r"[^a-zA-Z0-9._\-]", "_", task_group)
        save_name += f"_task_names_{safe_task_group}"
    if kwargs_str:
        safe_kwargs_str = re.sub(r"[^a-zA-Z0-9._\-]", "_", kwargs_str)
        save_name += f"_{safe_kwargs_str}"

    max_name_len = 220
    if len(save_name) > max_name_len:
        digest_src = f"{args.algo}|{args.base_model}|{task_group}|{kwargs}"
        digest = hashlib.md5(digest_src.encode("utf-8")).hexdigest()[:12]
        save_name = f"{save_name[:max_name_len - len(digest) - 1]}_{digest}"

    return save_root / f"{base_tag}_merged" / save_name

def parse_args():
    parser = create_parser()

    parser.add_argument('--base-model', default='meta-llama/Llama-3.2-3B', type=str)
    parser.add_argument(
        '--algo',
        default='RegMean',
        type=str,
        choices=[
            'TaskArithmetic', 'TIES', 'RegMean', 'WUDI', 'TSV',
            'ISO_CTS', 'ISO-CTS', 'ISOCTS',
        ],
    )
    parser.add_argument('--save-path', default='./merged_models/', type=str)

    return parser.parse_args()

def main(args):
    from . import merging_methods

    kwargs = prepare_args(args)
    ft_ckpts = get_ft_ckpts(args.base_model, args.task_names)

    excluded_keys = ["task_names"]
    kwargs_items = [(key, value) for key, value in kwargs.items() if key not in excluded_keys]
    kwargs_str = "_".join(f"{key}_{value}" for key, value in kwargs_items)
    if args.task_names:
        task_group = _compact_task_group_label(args.task_names)
    else:
        task_group = None

    algo_class_name = args.algo.replace("-", "_")
    save_path = _build_save_path(args, kwargs, task_group, kwargs_str)

    print('merged model save to:', save_path)
    merger = getattr(merging_methods, algo_class_name)(args.base_model, ft_ckpts, str(save_path))
    print(args)
    print(kwargs)
    merger.merge(**kwargs)

if __name__ == "__main__":
    args = parse_args()
    main(args)
