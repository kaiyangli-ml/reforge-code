import os

import torch
import torchvision.datasets as datasets
from datasets import load_dataset
from torch.utils.data import Dataset


def _has_local_emnist(root: str) -> bool:
    raw_root = os.path.join(root, "EMNIST", "raw")
    required = [
        "emnist-digits-train-images-idx3-ubyte",
        "emnist-digits-train-labels-idx1-ubyte",
        "emnist-digits-test-images-idx3-ubyte",
        "emnist-digits-test-labels-idx1-ubyte",
    ]
    return all(os.path.exists(os.path.join(raw_root, name)) for name in required)


class _HFImageDataset(Dataset):
    def __init__(self, hf_dataset, transform):
        self.hf_dataset = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.hf_dataset)

    def __getitem__(self, index):
        example = self.hf_dataset[index]
        image = example["image"]
        label = example["label"]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


class EMNIST:
    def __init__(
        self,
        preprocess,
        location=os.path.expanduser("~/data"),
        batch_size=128,
        num_workers=6,
    ):

        location = os.path.join(location, "EMNIST")

        if not _has_local_emnist(location):
            print("EMNIST local files not found; downloading TorchVision EMNIST digits files")
            try:
                datasets.EMNIST(
                    root=location,
                    download=True,
                    split="digits",
                    transform=preprocess,
                    train=True,
                )
                datasets.EMNIST(
                    root=location,
                    download=True,
                    split="digits",
                    transform=preprocess,
                    train=False,
                )
            except Exception as exc:
                print(f"Falling back to Hugging Face EMNIST digits mirror: {exc}")

        if _has_local_emnist(location):
            self.train_dataset = datasets.EMNIST(
                root=location,
                download=False,
                split="digits",
                transform=preprocess,
                train=True,
            )
            self.test_dataset = datasets.EMNIST(
                root=location,
                download=False,
                split="digits",
                transform=preprocess,
                train=False,
            )
            self.classnames = self.train_dataset.classes
        else:
            print("Falling back to Hugging Face EMNIST digits mirror: local torchvision files not found")
            train_hf = load_dataset(
                "ernestchu/emnist-digits",
                split="train",
            )
            test_hf = load_dataset(
                "ernestchu/emnist-digits",
                split="test",
            )
            self.train_dataset = _HFImageDataset(train_hf, preprocess)
            self.test_dataset = _HFImageDataset(test_hf, preprocess)
            self.classnames = [str(i) for i in range(10)]

        self.train_loader = torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        )

        self.test_loader = torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )
