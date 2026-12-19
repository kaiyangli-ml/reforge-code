#!/usr/bin/env python3
"""Generate activation Gram files required by ``reforge_assisted`` runs."""

from __future__ import annotations

import argparse
import fcntl
import gc
import json
import os
import pickle
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .common import MODEL_REPOS, SetupError, cache_root, load_json, resolve_root_arg, write_json


TASK_ALIAS = {
    "code": "coding",
    "coda": "coding",
    "coding": "coding",
    "safe": "safety",
    "safety": "safety",
    "multi": "multilingual",
    "multilingual": "multilingual",
    "math": "math",
    "instruction": "instruction",
    "instr": "instruction",
    "if": "instruction",
}

TASK_TO_LOADER = {
    "instruction": "Tulu3IF",
    "math": "DartMath",
    "coding": "MagiCoder",
    "safety": "WildguardMix",
    "multilingual": "Aya",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=None)
    p.add_argument("--cache-root", default=None)
    p.add_argument("--model-key", choices=tuple(MODEL_REPOS), required=True)
    p.add_argument("--suite", default="5tasks")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--base-model", default="")
    p.add_argument("--task-names", default="instruction-math-coding-safety-multilingual")
    p.add_argument("--shot", "--gram-shot", type=int, default=1000)
    p.add_argument("--shots", default="", help="Comma-separated shot list. Overrides --shot when set.")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--finetune-manifest", type=Path, default=None)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    p.add_argument("--gram-compute-device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--num-threads", type=int, default=0)
    p.add_argument("--max-seq-length", type=int, default=0)
    p.add_argument("--dataset-num-proc", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def parse_task_names(raw: str) -> list[str]:
    tasks: list[str] = []
    for part in re.split(r"[,\-]", raw or ""):
        key = part.strip().lower()
        if not key:
            continue
        if key not in TASK_ALIAS:
            raise SetupError(f"unsupported task name: {part}")
        task = TASK_ALIAS[key]
        if task not in tasks:
            tasks.append(task)
    if not tasks:
        tasks = ["instruction", "math", "coding", "safety", "multilingual"]
    return tasks


def parse_shots(args: argparse.Namespace) -> list[int]:
    raw = args.shots.strip() if args.shots else str(args.shot)
    shots: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        value = int(part)
        if value <= 0:
            raise SetupError(f"shot must be > 0, got {value}")
        if value not in shots:
            shots.append(value)
    if not shots:
        raise SetupError("at least one shot value is required")
    return shots


def configure_runtime(args: argparse.Namespace) -> None:
    if args.num_threads > 0:
        n = str(args.num_threads)
        os.environ["OMP_NUM_THREADS"] = n
        os.environ["MKL_NUM_THREADS"] = n
        os.environ["OPENBLAS_NUM_THREADS"] = n
    if args.max_seq_length > 0:
        os.environ["REFORGE_LLAMA_SFT_MAX_SEQ_LENGTH"] = str(args.max_seq_length)
    if args.dataset_num_proc > 0:
        os.environ["REFORGE_LLAMA_DATASET_NUM_PROC"] = str(args.dataset_num_proc)
    if args.batch_size > 0:
        os.environ["REFORGE_LLAMA_SFT_BATCH_SIZE"] = str(args.batch_size)
    if args.device.strip().lower() == "cpu":
        os.environ["REGMEAN_DEVICE"] = "cpu"
    os.environ["REGMEAN_GRAM_COMPUTE_DEVICE"] = args.gram_compute_device


def default_output_dir(root: Path, raw_cache_root: str | None, model_key: str, suite: str, seed: int) -> Path:
    return cache_root(root, raw_cache_root) / "grams" / model_key / suite / f"seed{seed}"


def default_ft_repo(base_model: str, task: str) -> str:
    model_name = base_model.rstrip("/").split("/")[-1]
    return f"MergeBench/{model_name}_{task}"


def load_finetune_manifest(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    payload = load_json(path.expanduser().resolve())
    models = payload.get("finetuned_models", payload.get("finetunes", payload))
    if not isinstance(models, dict):
        raise SetupError(f"finetune manifest must be a JSON object or contain finetuned_models: {path}")
    out: dict[str, str] = {}
    for task, repo in models.items():
        normalized = TASK_ALIAS.get(str(task).strip().lower())
        if normalized and isinstance(repo, str):
            out[normalized] = repo
    return out


def expected_paths(output_dir: Path, tasks: list[str], shots: list[int]) -> list[Path]:
    return [output_dir / f"{task}_{shot}_shot_gram.pkl" for task in tasks for shot in shots]


def missing_paths(output_dir: Path, tasks: list[str], shots: list[int]) -> list[Path]:
    return [path for path in expected_paths(output_dir, tasks, shots) if not path.exists()]


@contextmanager
def file_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def grams_to_cpu(grams: dict[str, Any]) -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {}
    for key, value in grams.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.detach().cpu()
        else:
            out[key] = value
    return out


def save_pickle(payload: dict[str, Any], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def generate_grams(
    *,
    base_model_name: str,
    tasks: list[str],
    shots: list[int],
    output_dir: Path,
    ft_repos: dict[str, str],
    device: str,
    force: bool,
) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from reforge_llama.merging.merging_methods.regmean_utils import cleanup_task_loader, compute_grams
    from reforge_llama.merging.taskloader import TaskLoader

    if torch.get_num_threads() > 0:
        pass

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    base_model = AutoModelForCausalLM.from_pretrained(base_model_name, torch_dtype="auto")
    force_device = None if device.strip().lower() == "auto" else device

    try:
        for task in tasks:
            needed = [shot for shot in shots if force or not (output_dir / f"{task}_{shot}_shot_gram.pkl").exists()]
            if not needed:
                print(f"[grams] skip task={task}; all requested shots already exist", flush=True)
                continue

            loader_name = TASK_TO_LOADER[task]
            ft_repo = ft_repos.get(task) or default_ft_repo(base_model_name, task)
            print(f"[grams] loading finetuned model task={task}: {ft_repo}", flush=True)
            finetuned_model = AutoModelForCausalLM.from_pretrained(ft_repo, torch_dtype="auto")
            try:
                for shot in needed:
                    out_path = output_dir / f"{task}_{shot}_shot_gram.pkl"
                    print(f"[grams] computing task={task} shot={shot} -> {out_path}", flush=True)
                    task_loader = TaskLoader(loader_name, base_model, tokenizer, sample_size=shot)
                    trainer = task_loader.trainer
                    dataloader = trainer.get_train_dataloader()
                    with torch.no_grad():
                        grams = compute_grams(trainer, finetuned_model, dataloader, force_device=force_device)
                    save_pickle(grams_to_cpu(grams), out_path)
                    print(f"[grams] saved {out_path}", flush=True)
                    cleanup_task_loader(task_loader)
                    del trainer, dataloader, grams
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            finally:
                del finetuned_model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        del base_model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def write_ready(
    path: Path,
    *,
    model_key: str,
    suite: str,
    seed: int,
    base_model: str,
    tasks: list[str],
    shots: list[int],
    output_dir: Path,
    ft_repos: dict[str, str],
) -> None:
    write_json(
        path,
        {
            "status": "ready",
            "format": "reforge_assisted_activation_grams_v1",
            "model_key": model_key,
            "suite": suite,
            "seed": seed,
            "base_model": base_model,
            "tasks": tasks,
            "shots": shots,
            "output_dir": str(output_dir),
            "files": [str(path) for path in expected_paths(output_dir, tasks, shots)],
            "finetuned_models": {task: ft_repos.get(task) or default_ft_repo(base_model, task) for task in tasks},
        },
    )


def main() -> int:
    args = parse_args()
    root = resolve_root_arg(args.root)
    configure_runtime(args)

    tasks = parse_task_names(args.task_names)
    shots = parse_shots(args)
    base_model = args.base_model or MODEL_REPOS[args.model_key]
    out_dir = args.output_dir.expanduser().resolve() if args.output_dir else default_output_dir(
        root,
        args.cache_root,
        args.model_key,
        args.suite,
        args.seed,
    )
    ready_path = out_dir / "READY.json"
    ft_repos = load_finetune_manifest(args.finetune_manifest)

    print(f"[grams] model_key={args.model_key} base_model={base_model}", flush=True)
    print(f"[grams] tasks={tasks} shots={shots}", flush=True)
    print(f"[grams] output_dir={out_dir}", flush=True)

    if args.dry_run:
        payload = {
            "model_key": args.model_key,
            "suite": args.suite,
            "seed": args.seed,
            "base_model": base_model,
            "tasks": tasks,
            "shots": shots,
            "output_dir": str(out_dir),
            "missing": [str(path) for path in missing_paths(out_dir, tasks, shots)],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    with file_lock(out_dir / ".prepare.lock"):
        missing = missing_paths(out_dir, tasks, shots)
        if missing and not args.force:
            generate_grams(
                base_model_name=base_model,
                tasks=tasks,
                shots=shots,
                output_dir=out_dir,
                ft_repos=ft_repos,
                device=args.device,
                force=False,
            )
        elif args.force:
            generate_grams(
                base_model_name=base_model,
                tasks=tasks,
                shots=shots,
                output_dir=out_dir,
                ft_repos=ft_repos,
                device=args.device,
                force=True,
            )
        else:
            print("[grams] all requested gram files already exist", flush=True)

        missing = missing_paths(out_dir, tasks, shots)
        if missing:
            preview = "\n".join(f"  - {path}" for path in missing[:10])
            raise SetupError(f"assisted gram generation did not create all files:\n{preview}")
        write_ready(
            ready_path,
            model_key=args.model_key,
            suite=args.suite,
            seed=args.seed,
            base_model=base_model,
            tasks=tasks,
            shots=shots,
            output_dir=out_dir,
            ft_repos=ft_repos,
        )
        print(f"[grams] ready marker: {ready_path}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SetupError as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(2)
