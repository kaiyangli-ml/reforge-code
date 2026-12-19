#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from config_utils import asset_root, load_config, task_names


MODEL_FOLDER_IDS = {
    "ViT-B-32": "1YEBusuYj2J9tPyw1tWXHNXZcGpwjmG6f",
    "ViT-L-14": "10DyLk0jvPB0O-ffU2x1_FGQ2DNJ-_-PY",
}

GDRIVE_FILES = {
    "Cars": {
        "finetuned": "1QuauRIS1M9D5hpu3t55T44EJqCdSZQiF",
        "head": "1T1KMNw1acrws0zHdWObUR3_0VGDLaecw",
    },
    "DTD": {
        "finetuned": "1p8BalfHBUB-b-AjN0fkXnIlLmrIQgJZ7",
        "head": "14IEe3Gqjto__StG1Uld4dk47RHaJv9Us",
    },
    "EuroSAT": {
        "finetuned": "1Svwd0xhmPEPzxQAvGw5RSLbNV6AgB26j",
        "head": "1a_49DE8S23wHw6YWlzHBsPyG8rTbLBdO",
    },
    "GTSRB": {
        "finetuned": "18GSQa78ydlNaiPtRGYIdzamZIuKcrhmJ",
        "head": "1AH29moCsPnraybFbHTVVX5WD-vnOIPp3",
    },
    "MNIST": {
        "finetuned": "1IMJG5tIhOM3f12N_ZDyxVTSqhhtX9XCu",
        "head": "1jc3zNKO3A83d2ywGRvqMNfxtYqtf0hnh",
    },
    "RESISC45": {
        "finetuned": "1LXL0OyPreSE8T1C-3DirX08OnbEfunkJ",
        "head": "1T4iupKQFJvQ2ERDJ72Xfkv7Bsb7UHJIr",
    },
    "SVHN": {
        "finetuned": "1xGEWIvKGUDao7J_4a2nU-B1V9wMh8pwO",
        "head": "1vywwbj_0rQ66gVNbYgb0C902CsEa0s8g",
    },
    "SUN397": {
        "finetuned": "1AlvFnP59oVep6yek40i5tydo88QC1Ass",
        "head": "1bEtDcXBsSFaCioU1WmqDl53ObxlJDqYc",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download public TSV checkpoints used by REFORGE.")
    parser.add_argument("--config", default="configs/vit_b_32/8tasks/free_ta.yaml")
    parser.add_argument("--asset-root", default="")
    return parser.parse_args()


def list_folder(folder_id: str) -> list[tuple[str, str, str]]:
    try:
        import requests
    except Exception as exc:
        raise RuntimeError("requests is required for Google Drive folder listings") from exc

    url = f"https://drive.google.com/drive/mobile/folders/{folder_id}?usp=sharing"
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    match = re.search(r"_DRIVE_ivd'\] = '(.*?)';if \(window\['_DRIVE_ivdc'\]\)", response.text)
    if not match:
        raise RuntimeError(f"could not parse Google Drive folder listing for {folder_id}")
    payload = match.group(1).encode("utf-8").decode("unicode_escape")
    data = json.loads(payload)
    return [(item[0], item[2], item[3]) for item in data[0]]


def download_google_drive_file(file_id: str, output_path: Path) -> None:
    try:
        import requests
    except Exception as exc:
        raise RuntimeError("requests is required for Google Drive downloads") from exc

    session = requests.Session()
    base_url = "https://drive.usercontent.google.com/download"
    response = session.get(base_url, params={"id": file_id}, stream=True, timeout=300)
    response.raise_for_status()

    if "text/html" in response.headers.get("content-type", ""):
        html = response.text
        confirm = re.search(r'name="confirm" value="([^"]+)"', html)
        uuid = re.search(r'name="uuid" value="([^"]+)"', html)
        if not confirm:
            raise RuntimeError(f"could not parse Google Drive confirm token for {file_id}")
        params = {"id": file_id, "confirm": confirm.group(1)}
        if uuid:
            params["uuid"] = uuid.group(1)
        response = session.get(base_url, params=params, stream=True, timeout=300)
        response.raise_for_status()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                handle.write(chunk)
        tmp_path.replace(output_path)


def find_dynamic_file_ids(model: str, task: str) -> dict[str, str]:
    model_folder_id = MODEL_FOLDER_IDS.get(model)
    if model_folder_id is None:
        raise ValueError(f"No public TSV Google Drive folder registered for model: {model}")

    model_items = list_folder(model_folder_id)
    folder_id_by_name = {
        name: item_id
        for item_id, name, mime in model_items
        if mime == "application/vnd.google-apps.folder"
    }
    task_val = f"{task}Val"
    task_folder_id = folder_id_by_name.get(task_val)
    if task_folder_id is None:
        raise FileNotFoundError(f"could not find TSV checkpoint folder {task_val} under {model}")

    task_items = list_folder(task_folder_id)
    finetuned_id = next(
        (item_id for item_id, name, _ in task_items if name == "nonlinear_finetuned.pt"),
        None,
    )
    head_id = next(
        (item_id for item_id, name, _ in model_items if name == f"head_{task_val}.pt"),
        None,
    )
    if finetuned_id is None:
        raise FileNotFoundError(f"could not find nonlinear_finetuned.pt for {model}/{task_val}")
    if head_id is None:
        raise FileNotFoundError(f"could not find head_{task_val}.pt for {model}")
    return {"finetuned": finetuned_id, "head": head_id}


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    root = Path(args.asset_root).expanduser().resolve() if args.asset_root else asset_root(config)
    model = config.get("model", {}).get("name", "ViT-B-32")
    checkpoint_root = root / "checkpoints" / model

    failures: list[tuple[str, str]] = []
    for task in task_names(config):
        task_files = GDRIVE_FILES.get(task) if model == "ViT-B-32" else None
        if task_files is None:
            try:
                task_files = find_dynamic_file_ids(model, task)
            except Exception as exc:
                failures.append((task, str(exc)))
                print(f"[gdrive] failed to resolve {task}: {exc}", file=sys.stderr)
                continue

        task_val = f"{task}Val"
        destinations = {
            "finetuned": checkpoint_root / task_val / "nonlinear_finetuned.pt",
            "head": checkpoint_root / f"head_{task_val}.pt",
        }
        for kind, dst in destinations.items():
            if dst.exists():
                print(f"[skip] {task}/{kind}: {dst}")
                continue
            print(f"[gdrive] downloading {task}/{kind} -> {dst}")
            try:
                download_google_drive_file(task_files[kind], dst)
            except Exception as exc:
                failures.append((f"{task}/{kind}", str(exc)))
                print(f"[gdrive] failed {task}/{kind}: {exc}", file=sys.stderr)

    if failures:
        print("\n[gdrive] Failed downloads:", file=sys.stderr)
        for label, message in failures:
            print(f"  - {label}: {message}", file=sys.stderr)
        return 1

    print("[gdrive] TSV checkpoints are ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
