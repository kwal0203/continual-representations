"""Exact module lookup and scoped, metadata-only forward observation."""

from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from difflib import get_close_matches
from fnmatch import fnmatchcase

import torch
from torch import nn


def root_of(adapter):
    return adapter.capture_root() if hasattr(adapter, "capture_root") else adapter


def module_paths(root):
    return {name: module for name, module in root.named_modules(remove_duplicate=False) if name}


def lookup(paths, name):
    if name not in paths:
        matches = get_close_matches(name, paths, cutoff=0.35)
        raise ValueError(
            f"unknown module {name!r}. Close matches: {matches}. Run cr modules --config CONFIG"
        )
    return paths[name]


@contextmanager
def observing(model):
    """Own only our handles and restore mixed training flags without recursive train()."""
    flags = [(module, module.training) for module in model.modules()]
    try:
        with torch.inference_mode(), ExitStack() as stack:
            model.eval()

            def attach(module, hook):
                stack.callback(module.register_forward_hook(hook).remove)

            yield attach
    finally:
        for module, training in flags:
            module.training = training


def describe(out):
    if torch.is_tensor(out):
        return {"shape": list(out.shape), "dtype": str(out.dtype)}
    if isinstance(out, Mapping):
        return {str(k): describe(v) for k, v in out.items()}
    if isinstance(out, (tuple, list)):
        return {type(out).__name__: [describe(v) for v in out]}
    return type(out).__name__


def discover(root, pattern=None, forward=None, owner=None):
    grouped = {}
    for name, module in module_paths(root).items():
        grouped.setdefault(module, []).append(name)
    entries = {}
    for module, names in grouped.items():
        if pattern is not None and not any(fnmatchcase(n, pattern) for n in names):
            continue
        entries[module] = {"name": names[0], "aliases": names[1:], "class": type(module).__name__}
    if forward is not None:
        with observing(owner if owner is not None else root) as attach:

            def record(module, args, out):
                entries[module]["outputs"].append(describe(out))

            for module, entry in entries.items():
                entry["outputs"] = []
                attach(module, record)
            forward()
        for entry in entries.values():
            entry["calls"] = len(entry["outputs"])
    return list(entries.values())


def list_modules(model: nn.Module, *, filter=None, args=None, kwargs=None) -> list[dict]:
    """Supply args (even an empty tuple) or kwargs to observe a single forward."""
    forward = None
    if args is not None or kwargs is not None:

        def forward():
            model(*(args or ()), **(kwargs or {}))

    return discover(model, filter, forward)
