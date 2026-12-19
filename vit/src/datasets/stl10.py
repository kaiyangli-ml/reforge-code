import os
import torch
import torchvision.datasets as datasets
from torchvision.datasets.utils import check_integrity


DEFAULT_STL10_CLASSES = [
    "airplane",
    "bird",
    "car",
    "cat",
    "deer",
    "dog",
    "horse",
    "monkey",
    "ship",
    "truck",
]


def _has_local_stl10_train_test(root: str) -> bool:
    base = os.path.join(root, "stl10_binary")
    required = [
        "train_X.bin",
        "train_y.bin",
        "test_X.bin",
        "test_y.bin",
    ]
    return all(os.path.exists(os.path.join(base, name)) for name in required)


class STL10:
    def __init__(
        self,
        preprocess,
        location=os.path.expanduser("~/data"),
        batch_size=128,
        num_workers=6,
    ):

        location = os.path.join(location, "stl10")
        use_download = not _has_local_stl10_train_test(location)
        self.train_dataset = _LocalSTL10(
            root=location,
            download=use_download,
            split="train",
            transform=preprocess,
        )

        self.train_loader = torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        )

        self.test_dataset = _LocalSTL10(
            root=location,
            download=use_download,
            split="test",
            transform=preprocess,
        )

        self.test_loader = torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )

        self.classnames = getattr(self.train_dataset, "classes", DEFAULT_STL10_CLASSES)


class _LocalSTL10(datasets.STL10):
    def _check_integrity(self) -> bool:
        split_files = []
        if self.split in ("train", "train+unlabeled"):
            split_files.extend(self.train_list[:2])
        if self.split in ("test",):
            split_files.extend(self.test_list)
        if self.split in ("unlabeled", "train+unlabeled"):
            split_files.append(self.train_list[2])

        for filename, md5 in split_files:
            fpath = os.path.join(self.root, self.base_folder, filename)
            if not check_integrity(fpath, md5):
                return False
        return True
