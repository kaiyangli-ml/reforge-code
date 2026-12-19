import os
import torch
import torchvision.datasets as datasets
from pathlib import Path


class SUN397:
    def __init__(
        self,
        preprocess,
        location=os.path.expanduser("~/data"),
        batch_size=32,
        num_workers=6,
    ):
        # Data loading code
        root = Path(location)
        for dirname in ("sun397_partition1", "sun397"):
            candidate = root / dirname
            if (candidate / "train").exists() and (candidate / "val").exists():
                dataset_root = candidate
                break
        else:
            dataset_root = root / "sun397_partition1"

        traindir = os.path.join(dataset_root, "train")
        valdir = os.path.join(dataset_root, "val")

        self.train_dataset = datasets.ImageFolder(traindir, transform=preprocess)
        self.train_loader = torch.utils.data.DataLoader(
            self.train_dataset,
            shuffle=True,
            batch_size=batch_size,
            num_workers=num_workers,
        )

        self.test_dataset = datasets.ImageFolder(valdir, transform=preprocess)
        self.test_loader = torch.utils.data.DataLoader(
            self.test_dataset, batch_size=batch_size, num_workers=num_workers
        )
        idx_to_class = dict((v, k) for k, v in self.train_dataset.class_to_idx.items())
        self.classnames = [
            idx_to_class[i][2:].replace("_", " ") for i in range(len(idx_to_class))
        ]
