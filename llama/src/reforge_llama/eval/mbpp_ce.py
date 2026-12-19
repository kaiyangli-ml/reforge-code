#!/usr/bin/env python3
"""Token-weighted cross-entropy on the 90-question MBPP validation split."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
from pathlib import Path
from typing import Any


PROMPT_TMPL = (
    "You are an expert Python programmer, and here is your task: {text} "
    "Your code should pass these tests:\n\n"
    "{t0}\n{t1}\n{t2}\n[BEGIN]\n"
)


def list_fewshot_samples() -> list[dict[str, Any]]:
    """Keep this aligned with lm-evaluation-harness MBPP few-shot examples."""

    return [
        {
            "text": "Write a function to find the similar elements from the given two tuple lists.",
            "code": "def similar_elements(test_tup1, test_tup2):\r\n  res = tuple(set(test_tup1) & set(test_tup2))\r\n  return (res) ",
            "test_list": [
                "assert similar_elements((3, 4, 5, 6),(5, 7, 4, 10)) == (4, 5)",
                "assert similar_elements((1, 2, 3, 4),(5, 4, 3, 7)) == (3, 4)",
                "assert similar_elements((11, 12, 14, 13),(17, 15, 14, 13)) == (13, 14)",
            ],
        },
        {
            "text": "Write a python function to identify non-prime numbers.",
            "code": "import math\r\ndef is_not_prime(n):\r\n    result = False\r\n    for i in range(2,int(math.sqrt(n)) + 1):\r\n        if n % i == 0:\r\n            result = True\r\n    return result",
            "test_list": [
                "assert is_not_prime(2) == False",
                "assert is_not_prime(10) == True",
                "assert is_not_prime(35) == True",
            ],
        },
        {
            "text": "Write a function to find the largest integers from a given list of numbers using heap queue algorithm.",
            "code": "import heapq as hq\r\ndef heap_queue_largest(nums,n):\r\n  largest_nums = hq.nlargest(n, nums)\r\n  return largest_nums",
            "test_list": [
                "assert heap_queue_largest( [25, 35, 22, 85, 14, 65, 75, 22, 58],3)==[85, 75, 65] ",
                "assert heap_queue_largest( [25, 35, 22, 85, 14, 65, 75, 22, 58],2)==[85, 75] ",
                "assert heap_queue_largest( [25, 35, 22, 85, 14, 65, 75, 22, 58],5)==[85, 75, 65, 58, 35]",
            ],
        },
    ]


def build_prompt(doc: dict[str, Any]) -> str:
    blocks = []
    for fs in list_fewshot_samples():
        prompt = PROMPT_TMPL.format(
            text=fs["text"],
            t0=fs["test_list"][0],
            t1=fs["test_list"][1],
            t2=fs["test_list"][2],
        )
        blocks.append(prompt + fs["code"] + "\n[DONE]")
    cur = PROMPT_TMPL.format(
        text=doc["text"],
        t0=doc["test_list"][0],
        t1=doc["test_list"][1],
        t2=doc["test_list"][2],
    )
    return "".join(blocks) + cur


def encode_sample(tokenizer: Any, doc: dict[str, Any]) -> dict[str, Any]:
    prompt = build_prompt(doc)
    target = doc["code"] + "\n[DONE]"
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    target_ids = tokenizer(target, add_special_tokens=False).input_ids
    return {
        "task_id": int(doc["task_id"]),
        "prompt_len": len(prompt_ids),
        "target_len": len(target_ids),
        "input_ids": prompt_ids + target_ids,
    }


def tokenizer_signature(tokenizer: Any) -> str:
    payload = json.dumps(
        {
            "name_or_path": str(getattr(tokenizer, "name_or_path", "")),
            "class_name": tokenizer.__class__.__name__,
            "vocab_size": int(getattr(tokenizer, "vocab_size", -1)),
            "special_tokens_map": tokenizer.special_tokens_map,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_or_build_tokenized_samples(
    *,
    tokenizer: Any,
    docs: list[dict[str, Any]],
    max_samples: int,
    cache_path: Path,
    dataset_label: str,
) -> list[dict[str, Any]]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    key = {
        "cache_version": 2,
        "docs_sha256": hashlib.sha256(json.dumps(docs, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        "dataset": dataset_label,
        "sample_count": len(docs),
        "max_samples": int(max_samples),
        "tokenizer_signature": tokenizer_signature(tokenizer),
    }
    if cache_path.exists():
        try:
            with cache_path.open("rb") as f:
                payload = pickle.load(f)
            if isinstance(payload, dict) and payload.get("key") == key and isinstance(payload.get("samples"), list):
                print(f"[cache] hit: {cache_path}")
                return payload["samples"]
            print(f"[cache] stale metadata, rebuilding: {cache_path}")
        except Exception as exc:  # pragma: no cover - defensive cache handling
            print(f"[cache] failed to load ({exc}), rebuilding: {cache_path}")

    print(f"[cache] miss, tokenizing {len(docs)} samples...")
    samples = [encode_sample(tokenizer, doc) for doc in docs]
    with cache_path.open("wb") as f:
        pickle.dump({"key": key, "samples": samples}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[cache] saved: {cache_path}")
    return samples


def compute_loss_batched(model: Any, samples: list[dict[str, Any]], pad_token_id: int, batch_size: int):
    import torch
    import torch.nn.functional as F

    ce_by_task: dict[int, float] = {}
    total_nll = 0.0
    total_tokens = 0
    sample_losses: list[float] = []

    for i in range(0, len(samples), batch_size):
        batch = samples[i : i + batch_size]
        bsz = len(batch)
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, device=model.device)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=model.device)
        target_mask = torch.zeros((bsz, max_len - 1), dtype=torch.bool, device=model.device)

        for bi, sample in enumerate(batch):
            ids = sample["input_ids"]
            length = len(ids)
            prompt_len = sample["prompt_len"]
            input_ids[bi, :length] = torch.tensor(ids, dtype=torch.long, device=model.device)
            attention_mask[bi, :length] = 1
            start = max(prompt_len - 1, 0)
            end = length - 1
            if end > start:
                target_mask[bi, start:end] = True

        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        valid_shift = attention_mask[:, 1:].bool()
        mask = target_mask & valid_shift
        loss_flat = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
        )
        loss_tok = loss_flat.view(bsz, -1)
        nll_sum = (loss_tok * mask).sum(dim=1)
        tgt_tok = mask.sum(dim=1).clamp_min(1)
        ce_batch = nll_sum / tgt_tok

        for bi, sample in enumerate(batch):
            ce = float(ce_batch[bi].item())
            tgt_len = int(sample["target_len"])
            total_nll += ce * tgt_len
            total_tokens += tgt_len
            sample_losses.append(ce)
            ce_by_task[int(sample["task_id"])] = ce

    return ce_by_task, total_nll, total_tokens, sample_losses


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", "--model_path", dest="model_path", required=True)
    p.add_argument("--output-json", "--output_json", dest="output_json", required=True, type=Path)
    p.add_argument("--max-samples", "--max_samples", dest="max_samples", type=int, default=0)
    p.add_argument("--ce-batch-size", "--batch-size", "--ce_batch_size", dest="ce_batch_size", type=int, default=16)
    p.add_argument("--tokenized-cache-path", "--tokenized_cache_path", dest="tokenized_cache_path", type=Path)
    p.add_argument("--dataset-name", default="google-research-datasets/mbpp")
    p.add_argument("--dataset-config", default="full")
    p.add_argument("--dataset-split", default="validation")
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default="bfloat16", choices=("float32", "float16", "bfloat16"))
    p.add_argument("--trust-remote-code", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.ce_batch_size <= 0:
        raise SystemExit("--ce-batch-size must be > 0")

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    output_json = args.output_json
    output_json.parent.mkdir(parents=True, exist_ok=True)
    cache_path = args.tokenized_cache_path or Path("artifacts/cache/mbpp_val_tokenized.pkl")
    dataset_label = f"{args.dataset_name}/{args.dataset_config}:{args.dataset_split}"

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer must define either pad_token_id or eos_token_id.")
        tokenizer.pad_token = tokenizer.eos_token

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype_map[args.dtype],
        trust_remote_code=args.trust_remote_code,
    ).to(device)
    model.eval()

    dataset_args = [args.dataset_name]
    if args.dataset_config:
        dataset_args.append(args.dataset_config)
    ds = load_dataset(*dataset_args, split=args.dataset_split)
    docs = [dict(doc) for doc in ds]
    if args.max_samples and args.max_samples > 0:
        docs = docs[:args.max_samples]
    samples = load_or_build_tokenized_samples(
        tokenizer=tokenizer,
        docs=docs,
        max_samples=args.max_samples,
        cache_path=cache_path,
        dataset_label=dataset_label,
    )
    ce_by_task, total_nll, total_tokens, sample_losses = compute_loss_batched(
        model=model,
        samples=samples,
        pad_token_id=int(tokenizer.pad_token_id),
        batch_size=args.ce_batch_size,
    )
    if total_tokens <= 0 or not sample_losses:
        raise SystemExit("No supervised MBPP target tokens were available for CE computation.")

    per_sample = [
        {
            "task_id": int(sample["task_id"]),
            "target_tokens": int(sample["target_len"]),
            "ce_loss": float(ce_by_task[int(sample["task_id"])]),
        }
        for sample in samples
    ]
    mean_ce_token_weighted = total_nll / total_tokens
    payload = {
        "model_path": args.model_path,
        "dataset": dataset_label,
        "sample_count": len(per_sample),
        "total_target_tokens": int(total_tokens),
        "mean_ce_token_weighted": float(mean_ce_token_weighted),
        "mean_ce_sample": float(sum(sample_losses) / len(sample_losses)),
        "ppl_token_weighted": float(math.exp(mean_ce_token_weighted)),
        "neg_mean_ce_token_weighted": float(-mean_ce_token_weighted),
        "per_sample": per_sample,
    }
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ["sample_count", "mean_ce_token_weighted", "ppl_token_weighted"]}))


if __name__ == "__main__":
    main()
