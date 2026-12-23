"""Capture an arbitrary loaded model without a dataset, adapter or run."""

from collections.abc import Mapping, Sequence

import numpy as np
import torch

from .capture import bind, observe
from .sites import selections


def capture_batch(
    model: torch.nn.Module,
    *,
    args: tuple = (),
    kwargs: Mapping | None = None,
    sample_ids: Sequence[str],
    capture: list[dict],
    masks: Mapping | None = None,
) -> dict[str, np.ndarray]:
    """Capture one inference pass, returning independent float32 CPU arrays in input order."""
    ids = list(sample_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("require nonempty, unique sample IDs")
    if any("module" not in item for item in capture):
        raise ValueError("capture_batch requires module names")
    plan = selections(capture, {})
    targets = bind(model, plan, {})
    outputs = observe(
        model, model, targets, lambda: model(*args, **(kwargs or {})), masks or {}, len(ids)
    )
    return {p.alias or p.module: outputs[p.site, p.reducer] for p in plan}
