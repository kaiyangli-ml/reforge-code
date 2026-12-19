import os

import torch
import torchvision.datasets as datasets
from datasets import load_dataset
from torch.utils.data import Dataset


def _has_local_kmnist(root: str) -> bool:
    raw_root = os.path.join(root, "KMNIST", "raw")
    required = [
        "train-images-idx3-ubyte",
        "train-labels-idx1-ubyte",
        "t10k-images-idx3-ubyte",
        "t10k-labels-idx1-ubyte",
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


class KMNIST:
    def __init__(
        self,
        preprocess,
        location=os.path.expanduser("~/data"),
        batch_size=128,
        num_workers=6,
    ):

        location = os.path.join(location, "KMNIST")

        if _has_local_kmnist(location):
            self.train_dataset = datasets.KMNIST(
                root=location, download=False, train=True, transform=preprocess
            )
            self.test_dataset = datasets.KMNIST(
                root=location, download=False, train=False, transform=preprocess
            )
            self.classnames = self.train_dataset.classes
        else:
            print("Falling back to Hugging Face KMNIST mirror: local torchvision files not found")
            train_hf = load_dataset("tanganke/kmnist", split="train")
            test_hf = load_dataset("tanganke/kmnist", split="test")
            self.train_dataset = _HFImageDataset(train_hf, preprocess)
            self.test_dataset = _HFImageDataset(test_hf, preprocess)
            self.classnames = list(train_hf.features["label"].names)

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
