import io
import os
import pickle

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torch.utils.data import DataLoader, Dataset

FER2013_REPO = "Jeneral/fer-2013"
# The released fine-tuned checkpoints and classification heads use the
# canonical FER2013 integer encoding.  This order intentionally differs from
# the display-oriented ``classnames`` list below.
FER2013_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
FER2013_LABEL_ALIASES = {
    "disgusted": "disgust",
    "fearful": "fear",
    "surprised": "surprise",
}


def _label_to_index(label):
    if isinstance(label, torch.Tensor):
        return int(label.item())
    if isinstance(label, int):
        return label
    name = str(label).strip().lower()
    name = FER2013_LABEL_ALIASES.get(name, name)
    return FER2013_LABELS.index(name)


def _load_fer2013_split(split: str):
    path = hf_hub_download(
        repo_id=FER2013_REPO,
        repo_type="dataset",
        filename=f"{split}.pt",
    )
    with open(path, "rb") as f:
        return pickle.load(f)


class CustomFER2013Dataset(Dataset):
    def __init__(self, records, transform=None):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        sample = self.records[idx]
        image = Image.open(io.BytesIO(sample["img_bytes"])).convert(
            "L"
        )  # Convert to PIL image
        label = _label_to_index(sample["labels"])

        if self.transform:
            image = self.transform(image)

        return image, label


class FER2013:
    def __init__(
        self,
        preprocess,
        location=os.path.expanduser("~/data"),
        batch_size=128,
        num_workers=6,
    ):

        # location = os.path.join("~/data", "FER2013")

        # Load raw records directly so a cold install does not depend on HF dataset scripts.
        fer2013 = _load_fer2013_split("train")

        # Instantiate the custom PyTorch training dataset
        self.train_dataset = CustomFER2013Dataset(fer2013, transform=preprocess)

        # Use PyTorch DataLoader to create an iterator over training batches
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        )

        # Load the FER2013 test records
        fer2013_test = _load_fer2013_split("test")

        # Instantiate the custom PyTorch test dataset
        self.test_dataset = CustomFER2013Dataset(fer2013_test, transform=preprocess)

        # Use PyTorch DataLoader to create an iterator over test batches
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )

        self.classnames = [
            ["angry"],
            ["disgusted"],
            ["fearful"],
            ["happy", "smiling"],
            ["sad", "depressed"],
            ["surprised", "shocked", "spooked"],
            ["neutral", "bored"],
        ]
