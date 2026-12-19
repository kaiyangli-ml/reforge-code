"""REFORGE wrapper around the lm_eval CLI.

Some lm_eval releases pass ``dtype=`` to Transformers'
``from_pretrained``; older Transformers releases in the REFORGE env expect the
same value as ``torch_dtype=`` instead.
"""

from __future__ import annotations

import os


def patch_transformers_dtype_kwarg() -> None:
    if os.environ.get("REFORGE_LLAMA_PATCH_LM_EVAL_DTYPE", "1").strip().lower() in {"0", "false", "no", "off"}:
        return
    try:
        from transformers.models.auto import auto_factory
    except Exception:
        return

    base_cls = auto_factory._BaseAutoModelClass
    raw = base_cls.from_pretrained
    func = getattr(raw, "__func__", raw)
    if getattr(func, "_reforge_llama_dtype_patch", False):
        return

    def patched_from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        if "dtype" in kwargs:
            dtype_value = kwargs.pop("dtype")
            kwargs.setdefault("torch_dtype", dtype_value)
        return func(cls, pretrained_model_name_or_path, *model_args, **kwargs)

    patched_from_pretrained._reforge_llama_dtype_patch = True  # type: ignore[attr-defined]
    base_cls.from_pretrained = classmethod(patched_from_pretrained)


def main() -> int:
    patch_transformers_dtype_kwarg()
    from lm_eval.__main__ import cli_evaluate

    return int(cli_evaluate() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
