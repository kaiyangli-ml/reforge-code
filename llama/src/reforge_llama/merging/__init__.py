__all__ = [
    "Merger",
    "TaskArithmetic",
    "TIES",
    "RegMean",
    "TSV",
    "WUDI",
    "ISO_CTS",
    "ISOCTS",
]


def __getattr__(name):
    if name in __all__:
        from . import merging_methods

        return getattr(merging_methods, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
