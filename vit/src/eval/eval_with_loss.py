import time

import torch
import torch.nn.functional as F

from src.datasets.common import get_dataloader, maybe_dictionarize
from src.datasets.registry import get_dataset
from src.models.heads import get_classification_head
from src.models.modeling import ImageClassifier
from src.utils import utils


def eval_single_dataset_with_loss(image_encoder, dataset_name, args):
    start_time = time.time()
    classification_head = get_classification_head(args, dataset_name)
    model = ImageClassifier(image_encoder, classification_head)
    model.eval()

    dataset = get_dataset(
        dataset_name,
        model.val_preprocess,
        location=args.data_location,
        batch_size=args.batch_size,
        num_workers=getattr(args, "eval_num_workers", None),
    )
    dataloader = get_dataloader(dataset, is_train=False, args=args, image_encoder=None)
    device = args.device

    total_loss = 0.0
    total_correct = 0.0
    total_examples = 0.0

    with torch.no_grad():
        for batch in dataloader:
            batch = maybe_dictionarize(batch)
            images = batch["images"].to(device)
            labels = batch["labels"].to(device)

            logits = utils.get_logits(images, model)
            loss = F.cross_entropy(logits, labels, reduction="sum")
            pred = logits.argmax(dim=1)

            total_loss += loss.item()
            total_correct += pred.eq(labels).sum().item()
            total_examples += labels.size(0)

    metrics = {
        "top1": total_correct / total_examples,
        "loss": total_loss / total_examples,
    }
    elapsed = time.time() - start_time
    print(
        f"Done evaluating on {dataset_name}.\t "
        f"Accuracy: {100 * metrics['top1']:.2f}%.\t "
        f"Loss: {metrics['loss']:.4f}.\t "
        f"Total time: {elapsed:.2f}s"
    )
    return metrics, {"elapsed_sec": elapsed, "num_examples": int(total_examples)}
