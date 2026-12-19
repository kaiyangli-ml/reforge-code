import argparse


DEFAULT_REGMEAN_TASKS = "instruction-math-coding-safety-multilingual"


def create_parser():
    parser = argparse.ArgumentParser(description="Configuration for REFORGE Llama merging")

    parser.add_argument("--local_rank", type=int, default=0)

    parser.add_argument("--scaling-coef", default=1.0, type=float)

    parser.add_argument("--K", default=0.2, type=float)
    parser.add_argument("--merge_func", default="sum", type=str)

    parser.add_argument("--task_names", "--task-names", dest="task_names", type=str)
    parser.add_argument("--reduction", type=float, default=0.5)

    parser.add_argument("--wudi-iter", type=int, default=100)
    parser.add_argument("--wudi-lr", type=float, default=1e-4)
    parser.add_argument("--wudi-layer-limit", type=int, default=None)

    parser.add_argument("--tsv-k", type=int, default=64)
    parser.add_argument("--tsv-layer-limit", type=int, default=None)

    parser.add_argument("--iso-cts-k", type=int, default=100)
    parser.add_argument("--iso-cts-common-space-fraction", type=float, default=0.8)
    parser.add_argument("--iso-cts-common-merge", choices=["sum", "mean"], default="sum")
    parser.add_argument("--iso-cts-layer-limit", type=int, default=None)
    parser.add_argument("--iso-cts-use-ties", action="store_true")
    parser.add_argument("--iso-cts-ties-k", type=float, default=20.0)
    parser.add_argument("--iso-cts-ties-merge-func", type=str, default="dis-sum")
    parser.add_argument("--iso-cts-non2d-merge", choices=["mean", "sum"], default="mean")
    parser.add_argument("--iso-cts-svd-niter", type=int, default=2)
    parser.add_argument("--iso-cts-jitter-eps", type=float, default=1e-8)

    return parser


def prepare_args(params):
    if params.algo == "TaskArithmetic":
        return {"scaling_coef": params.scaling_coef}

    if params.algo == "TIES":
        return {
            "scaling_coef": params.scaling_coef,
            "merge_func": params.merge_func,
            "K": params.K,
        }

    if params.algo == "RegMean":
        return {
            "task_names": params.task_names or DEFAULT_REGMEAN_TASKS,
            "reduction": params.reduction,
        }

    if params.algo == "WUDI":
        return {
            "iter_num": params.wudi_iter,
            "lr": params.wudi_lr,
            "layer_limit": params.wudi_layer_limit,
        }

    if params.algo == "TSV":
        return {
            "scaling_coef": params.scaling_coef,
            "k": params.tsv_k,
            "layer_limit": params.tsv_layer_limit,
        }

    if params.algo in ("ISO_CTS", "ISO-CTS", "ISOCTS"):
        return {
            "scaling_coef": params.scaling_coef,
            "k": params.iso_cts_k,
            "common_space_fraction": params.iso_cts_common_space_fraction,
            "common_merge": params.iso_cts_common_merge,
            "layer_limit": params.iso_cts_layer_limit,
            "use_ties": params.iso_cts_use_ties,
            "ties_k": params.iso_cts_ties_k,
            "ties_merge_func": params.iso_cts_ties_merge_func,
            "non2d_merge": params.iso_cts_non2d_merge,
            "svd_niter": params.iso_cts_svd_niter,
            "jitter_eps": params.iso_cts_jitter_eps,
        }

    raise ValueError(f"No support merging method {params.algo}")
