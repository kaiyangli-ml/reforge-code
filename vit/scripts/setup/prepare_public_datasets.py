#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import os
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT))

from config_utils import data_root, load_config, task_names  # noqa: E402
from verify_datasets import find_dataset  # noqa: E402


EUROSAT_URLS = [
    "https://madm.dfki.de/files/sentinel/EuroSAT.zip",
    "https://huggingface.co/datasets/torchgeo/eurosat/resolve/main/EuroSAT.zip",
]

DTD_URLS = [
    "https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz",
]

STL10_URLS = [
    "https://rcdata.nau.edu/genomic-ml/cv-same-other-paper/data_Classif/STL10/stl10_binary.tar.gz",
    "https://cs.stanford.edu/~acoates/stl10/stl10_binary.tar.gz",
    "https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz",
    "http://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz",
]
STL10_MD5 = "91f7769df0f17e558f3565bffb0c7dfb"

PCAM_ZENODO_RECORD = "https://zenodo.org/records/2546921/files"
PCAM_FILES = [
    ("camelyonpatch_level_2_split_train_x.h5.gz", "1571f514728f59376b705fc836ff4b63"),
    ("camelyonpatch_level_2_split_train_y.h5.gz", "35c2d7259d906cfc8143347bb8e05be7"),
    ("camelyonpatch_level_2_split_test_x.h5.gz", "d8c2d60d490dbd479f8199bdfa0cf6ec"),
    ("camelyonpatch_level_2_split_test_y.h5.gz", "60a7035772fbdb7f34eb86d4420cf66a"),
]

EMNIST_URLS = [
    "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip",
    "https://www.itl.nist.gov/iaui/vip/cs_links/EMNIST/gzip.zip",
]
EMNIST_MD5 = "58c8d27c78d21e728a6bc7b3cc06412e"
EMNIST_DIGITS_FILES = [
    "emnist-digits-train-images-idx3-ubyte.gz",
    "emnist-digits-train-labels-idx1-ubyte.gz",
    "emnist-digits-test-images-idx3-ubyte.gz",
    "emnist-digits-test-labels-idx1-ubyte.gz",
]

DOWNLOAD_USER_AGENT = "Mozilla/5.0 (REFORGE ViT dataset preparation)"

HF_IMAGE_SOURCES = {
    "RESISC45": {
        "splits": [
            ("train", "timm/resisc45", "train", "train"),
            ("test", "timm/resisc45", "test", "test"),
        ],
        "dest": "resisc45/NWPU-RESISC45",
        "filename": "{split}_{class_name}_{index:06d}{ext}",
        "split_files": True,
    },
}

SUN397_HF_REPO = "tanganke/sun397"
SUN397_DEST = "sun397_partition1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and materialize public datasets for the REFORGE ViT release."
    )
    parser.add_argument("--config", default="configs/vit_b_32/8tasks/free_ta.yaml")
    parser.add_argument("--data-root", default="")
    parser.add_argument(
        "--datasets",
        default="",
        help="Comma-separated subset to prepare. Defaults to tasks.names from the config.",
    )
    parser.add_argument(
        "--spec-root",
        default="configs/vit_b_32/8tasks/dataset_specs",
        help="Directory containing small split/spec files included with the release.",
    )
    parser.add_argument(
        "--hf-spec-repo",
        default="",
        help="Optional HF dataset repo for split/spec fallback downloads.",
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[PublicData] {message}", flush=True)


def import_datasets():
    try:
        from datasets import Image as HFImage
        from datasets import load_dataset
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "Missing dependency: datasets. Install the release environment, then rerun."
        ) from exc
    return load_dataset, HFImage


def import_torchvision():
    try:
        import torchvision.datasets as tv_datasets
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "Missing dependency: torchvision. Install the release environment, then rerun."
        ) from exc
    return tv_datasets


def image_extension(record: Any, default: str = ".jpg") -> str:
    if isinstance(record, dict):
        path = record.get("path")
        if path:
            suffix = Path(path).suffix.lower()
            if suffix:
                return ".jpg" if suffix == ".jpeg" else suffix
        data = record.get("bytes")
        if data:
            if data.startswith(b"\xff\xd8\xff"):
                return ".jpg"
            if data.startswith(b"\x89PNG\r\n\x1a\n"):
                return ".png"
            if data[:4] in (b"II*\x00", b"MM\x00*"):
                return ".tif"
    return default


def write_image(record: Any, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(record, dict):
        path = record.get("path")
        if path and Path(path).exists():
            link_or_copy(Path(path), dst)
            return
        data = record.get("bytes")
        if data:
            dst.write_bytes(data)
            return

    image = record.convert("RGB") if hasattr(record, "convert") else record
    image.save(dst, quality=95)


def class_name_from_label(features: Any, label: int) -> str:
    names = features["label"].names
    return names[int(label)]


def clean_class_name(name: str, *, sun_labels: bool = False) -> str:
    if sun_labels:
        return name.strip("/").replace("/", "_")
    return name.replace(" ", "_")


def clean_sun397_class_name(name: str) -> str:
    cleaned = str(name).strip().replace(" ", "_").replace("/", "_")
    if len(cleaned) >= 2 and cleaned[1] == "_":
        return cleaned
    return f"{cleaned[0].lower()}_{cleaned}" if cleaned else cleaned


def prepare_hf_image_dataset(task: str, data_root_path: Path) -> None:
    load_dataset, HFImage = import_datasets()
    spec = HF_IMAGE_SOURCES[task]
    counters: dict[tuple[str, str], int] = defaultdict(int)
    split_lines: dict[str, list[str]] = defaultdict(list)

    log(f"{task}: downloading from public Hugging Face dataset source(s).")
    if task == "RESISC45":
        dest_root = data_root_path / spec["dest"]
        if dest_root.exists():
            shutil.rmtree(dest_root)
        split_root = data_root_path / "resisc45"
        for split in ("train", "test"):
            split_file = split_root / f"resisc45-{split}.txt"
            if split_file.exists():
                split_file.unlink()

    for logical_split, repo_id, hf_split, out_split in spec["splits"]:
        log(f"{task}: source={repo_id} split={hf_split} -> {out_split}")
        dataset = load_dataset(repo_id, split=hf_split)
        features = dataset.features
        dataset = dataset.cast_column("image", HFImage(decode=False))
        if task == "RESISC45":
            class_order = {
                clean_class_name(name): idx for idx, name in enumerate(features["label"].names)
            }
            rows = []
            for index, example in enumerate(dataset):
                class_name = clean_class_name(class_name_from_label(features, example["label"]))
                image_id = str(example.get("image_id") or example["image"].get("path") or index)
                rows.append((class_order[class_name], class_name, image_id, index))
            rows.sort(key=lambda item: (item[0], item[2]))
        else:
            rows = [(0, "", "", index) for index in range(len(dataset))]

        for seen, (_, row_class_name, _, row_index) in enumerate(rows, start=1):
            example = dataset[row_index]
            class_name = clean_class_name(
                class_name_from_label(features, example["label"]),
                sun_labels=bool(spec.get("sun_labels")),
            )
            if row_class_name:
                class_name = row_class_name
            index = counters[(out_split, class_name)]
            counters[(out_split, class_name)] += 1
            ext = image_extension(example["image"])
            filename = spec["filename"].format(
                split=logical_split,
                class_name=class_name,
                index=index,
                ext=ext,
            )

            if task == "RESISC45":
                dst = data_root_path / spec["dest"] / class_name / filename
                split_lines[logical_split].append(filename)
            else:
                dst = data_root_path / spec["dest"] / out_split / class_name / filename
            write_image(example["image"], dst)
            if seen % 1000 == 0:
                log(f"{task}: {out_split} {seen}/{len(dataset)} images materialized.")

        total = sum(count for (split, _), count in counters.items() if split == out_split)
        log(f"{task}: materialized {total} images for {out_split}.")

    if spec.get("split_files"):
        split_root = data_root_path / "resisc45"
        split_root.mkdir(parents=True, exist_ok=True)
        for split, lines in split_lines.items():
            (split_root / f"resisc45-{split}.txt").write_text(
                "".join(f"{line}\n" for line in lines), encoding="utf-8"
            )


def prepare_sun397_partition1(data_root_path: Path) -> None:
    load_dataset, HFImage = import_datasets()
    split_map = {"train": "train", "test": "val"}
    dest_root = data_root_path / SUN397_DEST
    counters: dict[tuple[str, str], int] = defaultdict(int)

    log(f"SUN397: downloading official split1 mirror from {SUN397_HF_REPO}.")
    for hf_split, out_split in split_map.items():
        out_root = dest_root / out_split
        if out_root.exists():
            shutil.rmtree(out_root)
        log(f"SUN397: source={SUN397_HF_REPO} split={hf_split} -> {SUN397_DEST}/{out_split}")
        dataset = load_dataset(SUN397_HF_REPO, split=hf_split)
        features = dataset.features
        dataset = dataset.cast_column("image", HFImage(decode=False))

        for seen, example in enumerate(dataset, start=1):
            class_name = clean_sun397_class_name(class_name_from_label(features, example["label"]))
            index = counters[(out_split, class_name)]
            counters[(out_split, class_name)] += 1
            ext = image_extension(example["image"])
            filename = f"{class_name}_{index:06d}{ext}"
            dst = out_root / class_name / filename
            write_image(example["image"], dst)
            if seen % 1000 == 0:
                log(f"SUN397: {out_split} {seen}/{len(dataset)} images materialized.")

        total = sum(count for (split, _), count in counters.items() if split == out_split)
        log(f"SUN397: materialized {total} images for {out_split}.")

    marker = dest_root / ".reforge_sun397_partition1"
    marker.write_text(
        "source=tanganke/sun397\ntrain=19850\nval=19850\n",
        encoding="utf-8",
    )


def file_md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def progress_hook(filename: str):
    last_bucket = -1

    def hook(block_count: int, block_size: int, total_size: int) -> None:
        nonlocal last_bucket
        if total_size <= 0:
            return
        downloaded = min(block_count * block_size, total_size)
        bucket = int(downloaded * 20 / total_size)
        if bucket <= last_bucket:
            return
        last_bucket = bucket
        percent = int(downloaded * 100 / total_size)
        downloaded_mib = downloaded / (1024**2)
        total_mib = total_size / (1024**2)
        log(f"{filename}: {percent}% ({downloaded_mib:.0f}/{total_mib:.0f} MiB)")

    return hook


def stream_download(url: str, dst: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": DOWNLOAD_USER_AGENT})
    hook = progress_hook(dst.name)
    with urllib.request.urlopen(request) as response, dst.open("wb") as handle:
        total_size = int(response.headers.get("Content-Length") or 0)
        if total_size > 0:
            hook(0, 1, total_size)
        downloaded = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
            downloaded += len(chunk)
            if total_size > 0:
                hook(downloaded, 1, total_size)


def download_file(urls: list[str], dst: Path, expected_md5: str | None = None) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        if expected_md5 is None:
            return
        digest = file_md5(dst)
        if digest == expected_md5:
            return
        log(f"{dst.name}: existing file failed md5 ({digest}); redownloading.")
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for url in urls:
        try:
            log(f"downloading {url}")
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            if tmp.exists():
                tmp.unlink()
            stream_download(url, tmp)
            if expected_md5 is not None:
                digest = file_md5(tmp)
                if digest != expected_md5:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"md5 mismatch for {url}: expected {expected_md5}, got {digest}"
                    )
            tmp.replace(dst)
            return
        except Exception as exc:
            last_error = exc
            log(f"download failed for {url}: {exc}")
    raise RuntimeError(f"All downloads failed for {dst}") from last_error


def extract_zip_once(zip_path: Path, extract_root: Path) -> None:
    marker = extract_root / ".complete"
    if marker.exists():
        return
    extract_root.mkdir(parents=True, exist_ok=True)
    log(f"extracting {zip_path.name}")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(extract_root)
    marker.write_text("ok\n", encoding="utf-8")


def extract_tar_once(tar_path: Path, extract_root: Path) -> None:
    marker = extract_root / ".complete"
    if marker.exists():
        return
    extract_root.mkdir(parents=True, exist_ok=True)
    log(f"extracting {tar_path.name}")
    with tarfile.open(tar_path) as archive:
        archive.extractall(extract_root)
    marker.write_text("ok\n", encoding="utf-8")


def decompress_gzip_once(gzip_path: Path, output_path: Path) -> None:
    if output_path.exists() and output_path.stat().st_size > 0:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(output_path.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    log(f"decompressing {gzip_path.name}")
    with gzip.open(gzip_path, "rb") as source, tmp.open("wb") as target:
        shutil.copyfileobj(source, target, length=16 * 1024 * 1024)
    tmp.replace(output_path)


def prepare_dtd(data_root_path: Path) -> None:
    download_root = data_root_path / "_downloads"
    tar_path = download_root / "dtd-r1.0.1.tar.gz"
    extract_root = download_root / "dtd-r1.0.1"
    download_file(DTD_URLS, tar_path)
    extract_tar_once(tar_path, extract_root)

    dtd_root = extract_root / "dtd"
    image_root = dtd_root / "images"
    labels_root = dtd_root / "labels"
    if not image_root.exists() or not labels_root.exists():
        raise FileNotFoundError(f"Unexpected DTD archive layout under {extract_root}")

    split_map = {
        "train": ["train1.txt", "val1.txt"],
        "val": ["test1.txt"],
    }
    total = 0
    for out_split, label_files in split_map.items():
        split_total = 0
        for label_file in label_files:
            for rel in (labels_root / label_file).read_text(encoding="utf-8").splitlines():
                rel_path = Path(rel.strip())
                if not rel_path:
                    continue
                src = image_root / rel_path
                dst = data_root_path / "dtd" / out_split / rel_path
                if not src.exists():
                    raise FileNotFoundError(f"DTD source image missing: {src}")
                link_or_copy(src, dst)
                total += 1
                split_total += 1
                if split_total % 1000 == 0:
                    log(f"DTD: {out_split} {split_total} images materialized.")
    log(f"DTD: materialized {total} images from official split1.")


def load_eurosat_spec(spec_root: Path, hf_spec_repo: str) -> list[dict[str, str]]:
    spec_path = spec_root / "eurosat_split.csv"
    if not spec_path.exists() and hf_spec_repo:
        try:
            from huggingface_hub import hf_hub_download
        except Exception as exc:  # pragma: no cover
            raise SystemExit("Missing dependency: huggingface_hub for spec download.") from exc
        downloaded = hf_hub_download(
            repo_id=hf_spec_repo,
            repo_type="dataset",
            filename="eurosat_split.csv",
        )
        spec_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(downloaded, spec_path)

    if not spec_path.exists():
        raise FileNotFoundError(
            f"EuroSAT split spec not found: {spec_path}. "
            "It is included with the release and mirrored in the anonymous HF dataset repo."
        )

    with spec_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def find_eurosat_source_root(extract_root: Path, classes: set[str]) -> Path:
    candidates = [
        extract_root / "2750",
        extract_root / "EuroSAT" / "2750",
        extract_root / "EuroSAT",
    ]
    for candidate in candidates:
        if candidate.exists() and classes.issubset({p.name for p in candidate.iterdir() if p.is_dir()}):
            return candidate
    for candidate in extract_root.rglob("*"):
        if candidate.is_dir() and classes.issubset({p.name for p in candidate.iterdir() if p.is_dir()}):
            return candidate
    raise FileNotFoundError(f"Could not locate EuroSAT class folders under {extract_root}")


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except FileExistsError:
        return
    except OSError:
        try:
            shutil.copy2(src, dst)
        except FileExistsError:
            return


def prepare_eurosat(data_root_path: Path, spec_root: Path, hf_spec_repo: str) -> None:
    rows = load_eurosat_spec(spec_root, hf_spec_repo)
    classes = {row["class"] for row in rows}
    download_root = data_root_path / "_downloads"
    zip_path = download_root / "EuroSAT.zip"
    extract_root = download_root / "EuroSAT"

    download_file(EUROSAT_URLS, zip_path)
    extract_zip_once(zip_path, extract_root)
    source_root = find_eurosat_source_root(extract_root, classes)

    log(f"EuroSAT: materializing split folders from {source_root}")
    for index, row in enumerate(rows, start=1):
        src = source_root / row["class"] / row["filename"]
        dst = data_root_path / "EuroSAT_splits" / row["split"] / row["class"] / row["filename"]
        if not src.exists():
            raise FileNotFoundError(f"EuroSAT source image missing: {src}")
        link_or_copy(src, dst)
        if index % 5000 == 0:
            log(f"EuroSAT: {index}/{len(rows)} images materialized.")
    log(f"EuroSAT: materialized {len(rows)} images.")


def prepare_stl10(data_root_path: Path) -> None:
    stl_root = data_root_path / "stl10"
    tar_path = stl_root / "stl10_binary.tar.gz"
    if find_dataset(data_root_path, "STL10") is not None:
        log("STL10: already present.")
        return

    marker = stl_root / ".complete"
    if marker.exists():
        marker.unlink()
    log("STL10: downloading official binary archive from stable mirror.")
    download_file(STL10_URLS, tar_path, expected_md5=STL10_MD5)
    extract_tar_once(tar_path, stl_root)
    if find_dataset(data_root_path, "STL10") is None:
        raise RuntimeError(f"STL10 extraction finished, but the required layout is missing under {stl_root}.")
    log("STL10: official binary train/test files are ready.")


def prepare_pcam(data_root_path: Path) -> None:
    pcam_root = data_root_path / "PCAM" / "pcam"
    if find_dataset(data_root_path, "PCAM") is not None:
        log("PCAM: already present.")
        return

    log("PCAM: downloading official Zenodo archives.")
    for archive_name, md5 in PCAM_FILES:
        archive_path = pcam_root / archive_name
        url = f"{PCAM_ZENODO_RECORD}/{archive_name}?download=1"
        download_file([url], archive_path, expected_md5=md5)
        output_path = pcam_root / archive_name.removesuffix(".gz")
        decompress_gzip_once(archive_path, output_path)

    if find_dataset(data_root_path, "PCAM") is None:
        raise RuntimeError(f"PCAM preparation finished, but the required layout is missing under {pcam_root}.")
    log("PCAM: official train/test HDF5 files are ready.")


def prepare_emnist(data_root_path: Path) -> None:
    emnist_root = data_root_path / "EMNIST"
    raw_root = emnist_root / "EMNIST" / "raw"
    if find_dataset(data_root_path, "EMNIST") is not None:
        log("EMNIST: already present.")
        return

    zip_path = raw_root / "gzip.zip"
    raw_root.mkdir(parents=True, exist_ok=True)
    log("EMNIST: downloading official NIST gzip archive.")
    download_file(EMNIST_URLS, zip_path, expected_md5=EMNIST_MD5)

    gzip_root = raw_root / "gzip"
    if not gzip_root.exists():
        log(f"EMNIST: extracting {zip_path.name}")
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(raw_root)

    for filename in EMNIST_DIGITS_FILES:
        gzip_path = gzip_root / filename
        if not gzip_path.exists():
            gzip_path = raw_root / filename
        if not gzip_path.exists():
            raise FileNotFoundError(f"EMNIST source file missing after extraction: {filename}")
        decompress_gzip_once(gzip_path, raw_root / filename.removesuffix(".gz"))

    if gzip_root.exists():
        shutil.rmtree(gzip_root)
    if find_dataset(data_root_path, "EMNIST") is None:
        raise RuntimeError(f"EMNIST preparation finished, but the required layout is missing under {raw_root}.")
    log("EMNIST: official digits IDX files are ready.")


def prepare_torchvision_downloads(task: str, data_root_path: Path) -> None:
    tv_datasets = import_torchvision()
    if task == "MNIST":
        log("MNIST: downloading TorchVision files from the stable OSSCI mirror.")
        tv_datasets.MNIST.mirrors = ["https://ossci-datasets.s3.amazonaws.com/mnist/"]
        tv_datasets.MNIST(root=str(data_root_path), train=True, download=True)
        tv_datasets.MNIST(root=str(data_root_path), train=False, download=True)
    elif task == "STL10":
        prepare_stl10(data_root_path)
    elif task == "OxfordIIITPet":
        log("OxfordIIITPet: downloading TorchVision files.")
        pet_root = data_root_path / "OxfordIIITPet"
        tv_datasets.OxfordIIITPet(root=str(pet_root), split="trainval", download=True)
        tv_datasets.OxfordIIITPet(root=str(pet_root), split="test", download=True)
    elif task == "Flowers102":
        log("Flowers102: downloading TorchVision files.")
        flowers_root = data_root_path / "flowers102"
        tv_datasets.Flowers102(root=str(flowers_root), split="train", download=True)
        tv_datasets.Flowers102(root=str(flowers_root), split="test", download=True)
    elif task == "CIFAR100":
        log("CIFAR100: downloading TorchVision files.")
        tv_datasets.CIFAR100(root=str(data_root_path), train=True, download=True)
        tv_datasets.CIFAR100(root=str(data_root_path), train=False, download=True)
    elif task == "CIFAR10":
        log("CIFAR10: downloading TorchVision files.")
        tv_datasets.CIFAR10(root=str(data_root_path), train=True, download=True)
        tv_datasets.CIFAR10(root=str(data_root_path), train=False, download=True)
    elif task == "PCAM":
        prepare_pcam(data_root_path)
    elif task == "Food101":
        log("Food101: downloading TorchVision files.")
        food_root = data_root_path / "food101"
        tv_datasets.Food101(root=str(food_root), split="train", download=True)
        tv_datasets.Food101(root=str(food_root), split="test", download=True)
    elif task == "FashionMNIST":
        log("FashionMNIST: downloading TorchVision files.")
        fashion_root = data_root_path / "FashionMNIST"
        tv_datasets.FashionMNIST(root=str(fashion_root), train=True, download=True)
        tv_datasets.FashionMNIST(root=str(fashion_root), train=False, download=True)
    elif task == "RenderedSST2":
        log("RenderedSST2: downloading TorchVision files.")
        sst_root = data_root_path / "RenderedSST2"
        tv_datasets.RenderedSST2(root=str(sst_root), split="train", download=True)
        tv_datasets.RenderedSST2(root=str(sst_root), split="test", download=True)
    elif task == "EMNIST":
        prepare_emnist(data_root_path)
    elif task == "SVHN":
        log("SVHN: downloading TorchVision files.")
        svhn_root = data_root_path / "svhn"
        tv_datasets.SVHN(root=str(svhn_root), split="train", download=True)
        tv_datasets.SVHN(root=str(svhn_root), split="test", download=True)
    elif task == "GTSRB":
        log("GTSRB: downloading TorchVision-compatible archives.")
        from src.datasets.gtsrb import PyTorchGTSRB

        PyTorchGTSRB(root=str(data_root_path), split="train", download=True)
        PyTorchGTSRB(root=str(data_root_path), split="test", download=True)
    else:  # pragma: no cover
        raise ValueError(f"Unsupported TorchVision task: {task}")


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    data_root_path = Path(args.data_root).expanduser().resolve() if args.data_root else data_root(config)
    spec_root = Path(args.spec_root)
    if not spec_root.is_absolute():
        spec_root = REPO_ROOT / spec_root

    requested = (
        [item.strip() for item in args.datasets.split(",") if item.strip()]
        if args.datasets
        else task_names(config)
    )
    hf_spec_repo = args.hf_spec_repo or config.get("datasets", {}).get("hf_repo", "")
    data_root_path.mkdir(parents=True, exist_ok=True)

    for task in requested:
        if find_dataset(data_root_path, task) is not None:
            log(f"{task}: already present.")
            continue
        if task == "Cars":
            log("Cars: no local staging required; the loader uses a public HF fallback if Stanford Cars is unavailable.")
        elif task == "STL10":
            prepare_stl10(data_root_path)
        elif task == "PCAM":
            prepare_pcam(data_root_path)
        elif task == "EMNIST":
            prepare_emnist(data_root_path)
        elif task in {"FER2013", "KMNIST"}:
            log(f"{task}: no local staging required; the loader uses a public Hugging Face fallback.")
        elif task in {
            "MNIST",
            "SVHN",
            "GTSRB",
            "OxfordIIITPet",
            "Flowers102",
            "CIFAR100",
            "CIFAR10",
            "Food101",
            "FashionMNIST",
            "RenderedSST2",
        }:
            prepare_torchvision_downloads(task, data_root_path)
        elif task == "DTD":
            prepare_dtd(data_root_path)
        elif task == "EuroSAT":
            prepare_eurosat(data_root_path, spec_root, hf_spec_repo)
        elif task == "SUN397":
            prepare_sun397_partition1(data_root_path)
        elif task in HF_IMAGE_SOURCES:
            prepare_hf_image_dataset(task, data_root_path)
        else:
            raise ValueError(f"No public preparation recipe registered for {task}")

        if task not in {"Cars", "FER2013", "KMNIST"} and find_dataset(data_root_path, task) is None:
            raise RuntimeError(f"{task} preparation finished, but the required layout is still missing.")

    log("public dataset preparation finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
