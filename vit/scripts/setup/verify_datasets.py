#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from config_utils import data_root, load_config, print_check, task_names


DATASET_CANDIDATES = {
    "Cars": ["stanford_cars", "cars", "Cars"],
    "DTD": ["dtd", "DTD"],
    "EuroSAT": ["EuroSAT_splits"],
    "GTSRB": ["gtsrb", "GTSRB"],
    "MNIST": ["MNIST"],
    "RESISC45": ["resisc45", "NWPU-RESISC45"],
    "SVHN": ["svhn", "SVHN"],
    "SUN397": ["sun397_partition1", "sun397", "SUN397"],
    "STL10": ["stl10"],
    "OxfordIIITPet": ["OxfordIIITPet"],
    "Flowers102": ["flowers102"],
    "CIFAR100": ["cifar-100-python", "CIFAR100"],
    "PCAM": ["PCAM"],
    "FER2013": ["FER2013"],
    "CIFAR10": ["cifar-10-batches-py", "CIFAR10"],
    "Food101": ["food101"],
    "FashionMNIST": ["FashionMNIST"],
    "RenderedSST2": ["RenderedSST2"],
    "EMNIST": ["EMNIST"],
    "KMNIST": ["KMNIST"],
}


DATASET_MARKERS = {
    "Cars": ["devkit", "cars_train", "cars_test", "cars_test_annos_withlabels.mat"],
    "DTD": ["train", "val"],
    "EuroSAT": ["train", "val", "test"],
    "GTSRB": ["GTSRB/Training", "GTSRB/Final_Test/Images", "GT-final_test.csv"],
    "MNIST": ["raw"],
    "RESISC45": ["NWPU-RESISC45", "resisc45-train.txt", "resisc45-test.txt"],
    "SVHN": ["train_32x32.mat", "test_32x32.mat"],
    "SUN397": ["train", "val"],
    "STL10": ["stl10_binary/train_X.bin", "stl10_binary/test_X.bin"],
    "OxfordIIITPet": ["oxford-iiit-pet/images", "oxford-iiit-pet/annotations"],
    "Flowers102": ["flowers-102"],
    "CIFAR100": ["train", "test", "meta"],
    "PCAM": [
        "pcam/camelyonpatch_level_2_split_train_x.h5",
        "pcam/camelyonpatch_level_2_split_train_y.h5",
        "pcam/camelyonpatch_level_2_split_test_x.h5",
        "pcam/camelyonpatch_level_2_split_test_y.h5",
    ],
    "CIFAR10": ["data_batch_1", "test_batch", "batches.meta"],
    "Food101": ["food-101/images", "food-101/meta"],
    "FashionMNIST": ["FashionMNIST/raw"],
    "RenderedSST2": ["rendered-sst2"],
    "EMNIST": ["EMNIST/raw"],
    "KMNIST": ["KMNIST/raw"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify REFORGE ViT datasets.")
    parser.add_argument("--config", default="configs/vit_b_32/8tasks/free_ta.yaml")
    parser.add_argument("--data-root", default="")
    return parser.parse_args()


def has_required_markers(path: Path, task: str) -> bool:
    markers = DATASET_MARKERS.get(task)
    if not markers:
        return path.exists()
    if task == "RESISC45":
        return has_resisc45_legacy_layout(path)
    if task == "SUN397":
        return has_sun397_split1_layout(path)
    return all((path / marker).exists() for marker in markers)


def count_files(path: Path) -> int:
    return sum(1 for item in path.rglob("*") if item.is_file())


def has_sun397_split1_layout(path: Path) -> bool:
    train_root = path / "train"
    val_root = path / "val"
    if not train_root.exists() or not val_root.exists():
        return False
    train_classes = [item for item in train_root.iterdir() if item.is_dir()]
    val_classes = [item for item in val_root.iterdir() if item.is_dir()]
    if len(train_classes) != 397 or len(val_classes) != 397:
        return False
    return count_files(train_root) == 19850 and count_files(val_root) == 19850


def read_nonempty_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def has_resisc45_legacy_layout(path: Path) -> bool:
    image_root = path / "NWPU-RESISC45"
    train_lines = read_nonempty_lines(path / "resisc45-train.txt")
    test_lines = read_nonempty_lines(path / "resisc45-test.txt")
    if not image_root.exists() or len(train_lines) != 18900 or len(test_lines) != 6300:
        return False
    if train_lines[:3] != [
        "train_airplane_000000.jpg",
        "train_airplane_000001.jpg",
        "train_airplane_000002.jpg",
    ]:
        return False
    if test_lines[:3] != [
        "test_airplane_000000.jpg",
        "test_airplane_000001.jpg",
        "test_airplane_000002.jpg",
    ]:
        return False
    required_images = [
        image_root / "airplane" / "train_airplane_000000.jpg",
        image_root / "airplane" / "test_airplane_000000.jpg",
    ]
    return all(path.exists() for path in required_images) and count_files(image_root) == 25200


def find_dataset(root: Path, task: str) -> Path | None:
    for rel in DATASET_CANDIDATES.get(task, [task]):
        path = root / rel
        if path.exists() and has_required_markers(path, task):
            return path
    return None


HF_FALLBACK_TASKS = {
    "Cars": "tanganke/stanford_cars",
    "FER2013": "Jeneral/fer-2013",
    "EMNIST": "ernestchu/emnist-digits",
    "KMNIST": "tanganke/kmnist",
}


def hf_fallback_available(task: str, repo: str) -> bool:
    try:
        if task == "FER2013":
            from huggingface_hub import hf_hub_download

            hf_hub_download(repo_id=repo, repo_type="dataset", filename="train.pt")
            hf_hub_download(repo_id=repo, repo_type="dataset", filename="test.pt")
        else:
            from datasets import load_dataset_builder

            load_dataset_builder(repo)
    except Exception:
        return False
    return True


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    root = Path(args.data_root).expanduser().resolve() if args.data_root else data_root(config)
    missing = []

    print(f"[Datasets] config={config['_config_path']}")
    print(f"[Datasets] data_root={root}")
    for task in task_names(config):
        found = find_dataset(root, task)
        if found is not None:
            print_check(task, True, str(found))
        elif task in HF_FALLBACK_TASKS and hf_fallback_available(task, HF_FALLBACK_TASKS[task]):
            print_check(task, True, f"Hugging Face fallback: {HF_FALLBACK_TASKS[task]}")
        else:
            print_check(task, False, str(root / DATASET_CANDIDATES.get(task, [task])[0]))
            missing.append(task)

    if missing:
        print("\n[Datasets] Missing datasets:")
        for task in missing:
            print(f"  - {task}")
        print("See scripts/setup/prepare_datasets.md for preparation notes.")
        return 1

    print("[Datasets] all required dataset directories are present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
