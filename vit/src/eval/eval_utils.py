import json
import os

from omegaconf import open_dict

from src.eval.aggregation import create_task_vector
from src.eval.eval import evaluate_task_vector, evaluate_task_vector_at_coef
from src.utils.tallmask_utils import find_optimal_mask
from src.utils.utils import find_optimal_coef
from src.utils.logging import log_results
from src.utils.variables_and_paths import (
    get_zeroshot_path,
    get_single_task_accuracies_path,
)


def _get_k_grid(args):
    k_grid = getattr(args.method, "k_grid", None)
    if k_grid in [None, "None"]:
        return None
    if isinstance(k_grid, (int, float)):
        return [k_grid]
    return list(k_grid)


def perform_eval_with_merged_vector(args, task_vector, eval_masks=None):
    assert task_vector is not None, "Task vector should not be None."
    if eval_masks is not None:
        assert args.method.name in ["tall_mask", "mag_masking"]

    with open_dict(args):
        args.save_dir = os.path.join(args.model_location, args.model)

    ft_accuracies_path = get_single_task_accuracies_path(args.model)
    pretrained_checkpoint = get_zeroshot_path(args.model_location, "MNIST", args.model)

    with open_dict(args):
        with open(ft_accuracies_path) as f:
            args.finetuning_accuracies = json.load(f)
        args.eval_datasets = args.DATASETS_VAL
        args.control_dataset = None

    k_grid = _get_k_grid(args)
    supports_k_grid = args.method.name in ["ties", "sum"]
    selection = None

    if k_grid and supports_k_grid:
        val_metrics_by_k = {}
        val_best_by_k = {}
        task_vector_by_k = {}

        print("=" * 43, f"Searching over k grid: {k_grid}", "=" * 43)
        for k in k_grid:
            print("\n" * 2)
            print("=" * 43, f"k = {k}", "=" * 43)
            candidate_task_vector, candidate_eval_masks = create_task_vector(
                args, k_override=k
            )
            candidate_val_metrics = evaluate_task_vector(
                candidate_task_vector,
                pretrained_checkpoint,
                args,
                eval_masks=candidate_eval_masks,
            )
            optimal_coef = find_optimal_coef(
                candidate_val_metrics, metric="avg_normalized_top1", minimize=False
            )
            candidate_best_val_metrics = dict(candidate_val_metrics[optimal_coef])
            candidate_best_val_metrics["best_alpha"] = float(optimal_coef)
            candidate_best_val_metrics["best_k"] = k

            val_metrics_by_k[str(k)] = candidate_val_metrics
            val_best_by_k[str(k)] = candidate_best_val_metrics
            task_vector_by_k[str(k)] = (candidate_task_vector, candidate_eval_masks)

        best_k = find_optimal_coef(
            val_best_by_k, metric="avg_normalized_top1", minimize=False
        )
        best_k = float(best_k) if isinstance(best_k, str) and "." in best_k else int(best_k)
        task_vector, eval_masks = task_vector_by_k[str(best_k)]
        val_metrics = val_metrics_by_k[str(best_k)]
        best_val_metrics = val_best_by_k[str(best_k)]
        optimal_coef = best_val_metrics["best_alpha"]
        selection = {
            "best_k": best_k,
            "best_alpha": float(optimal_coef),
            "search_metric": "avg_normalized_top1",
            "k_grid": list(k_grid),
        }
    else:
        # evaluate on validation set
        val_metrics = evaluate_task_vector(
            task_vector,
            pretrained_checkpoint,
            args,
            eval_masks=eval_masks,
        )

    if args.method.name == "tall_mask":
        if args.method.load_mask:
            best_masks_for_test = eval_masks
            best_val_metrics = val_metrics
        else:
            # find the best mask individually for each task based on validation accuracy
            best_masks_for_test, best_val_metrics = find_optimal_mask(
                val_metrics, eval_masks, args, save_masks=True
            )
    elif args.method.name == "mag_masking":
        best_masks_for_test = eval_masks
        best_val_metrics = val_metrics[1.0]
    elif selection is None:
        # find scaling factor alpha based on validation accuracy (for Task Arithmetic, TIES, Consensus Merging)
        optimal_coef = find_optimal_coef(
            val_metrics, metric="avg_normalized_top1", minimize=False
        )
        best_val_metrics = val_metrics[optimal_coef]
        selection = {
            "best_alpha": float(optimal_coef),
            "search_metric": "avg_normalized_top1",
        }
        if supports_k_grid:
            selection["best_k"] = args.method.k

    print("\n" * 2)

    # Evaluate on the test set with the optimal coefficients / masks
    with open_dict(args):
        args.eval_datasets = args.DATASETS

    if args.method.name in ["tall_mask", "mag_masking"]:
        test_metrics = evaluate_task_vector_at_coef(
            task_vector,
            pretrained_checkpoint,
            args,
            1.0,
            eval_masks=best_masks_for_test,
        )
    else:
        test_metrics = evaluate_task_vector_at_coef(
            task_vector,
            pretrained_checkpoint,
            args,
            float(optimal_coef),
            eval_masks=None,
        )

    print("=" * 100)
    print(f"Test normalized accuracy: {test_metrics['avg_normalized_top1']}")
    print(f"Test absolute accuracy: {test_metrics['avg_top1']}")
    final_results = {
        "test": test_metrics,
        "val": val_metrics,
        "val_best": best_val_metrics,
        "selection": selection,
    }
    if k_grid and supports_k_grid:
        final_results["val_by_k"] = val_metrics_by_k
        final_results["val_best_by_k"] = val_best_by_k

    log_results(final_results, args)

    return final_results
