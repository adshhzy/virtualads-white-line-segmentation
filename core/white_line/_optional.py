"""Resolve optional backends within this (possibly vendored) package."""
from functools import lru_cache
from importlib import import_module


def optional_module(name, *, required=True):
    try:
        return import_module('.' + name, __package__)
    except ModuleNotFoundError as error:
        if error.name != __package__ + '.' + name:
            raise
        if required:
            raise RuntimeError(
                f'{name} requires the optional white-line extensions. '
                'Install ./extras alongside ./core, or vendor the extras into the same package.'
            ) from error
        return None


@lru_cache(maxsize=1)
def native_evidence_module():
    # Auto mode probes once, including when deployed without any extensions.
    return optional_module('_native_lsd', required=False)
