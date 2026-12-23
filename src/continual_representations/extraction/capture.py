from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from ..contracts import Selection
from ..registry import reducers
from .discovery import lookup, module_paths, observing, root_of


def regroup(x, tiles):
    if not tiles or any(n <= 0 for n in tiles) or sum(tiles) != len(x):
        raise ValueError("invalid image tile counts")
    groups = x.split(tiles)
    return torch.nn.utils.rnn.pad_sequence([g.flatten(0, 1) for g in groups], batch_first=True)


@dataclass(frozen=True)
class Target:
    selection: Selection
    module: torch.nn.Module
    layout: str
    width: int | None
    tiled: bool
    path: str
    location: str


def bind(root, plan, sites):
    paths = module_paths(root)
    canonical = {module: name for name, module in root.named_modules()}
    targets = []
    for entry in plan:
        if entry.module is not None:
            module = lookup(paths, entry.module)
            tiled = any(
                spec.tiled
                and (
                    module is spec.module or entry.mask == name and module in spec.module.modules()
                )
                for name, spec in sites.items()
            )
            target = Target(entry, module, entry.layout, None, tiled, entry.module, "module output")
        else:
            spec = sites[entry.site]
            target = Target(
                entry,
                spec.module,
                spec.axes,
                spec.width,
                spec.tiled,
                canonical.get(spec.module, entry.site),
                spec.location,
            )
        targets.append(target)
    return targets


def tensor_at(out, entry):
    if entry.module is None and not torch.is_tensor(out):
        out = out[0]
    for key in entry.output_path:
        if isinstance(key, str) and isinstance(out, Mapping) and key in out:
            out = out[key]
        elif type(key) is int and isinstance(out, (tuple, list)) and -len(out) <= key < len(out):
            out = out[key]
        else:
            raise ValueError(
                f"invalid output_path {entry.output_path} at {key!r} on {type(out).__name__}"
            )
    if not torch.is_tensor(out):
        raise ValueError(
            f"expected tensor, got {type(out).__name__}. Select a tensor with output_path"
        )
    return out.detach()


def reduce_tensor(x, target, masks, n):
    entry = target.selection
    rule = entry.reducer
    if x.is_complex() or x.layout != torch.strided:
        raise ValueError("expected a dense real tensor")
    if x.ndim != len(target.layout):
        raise ValueError(f"expected {target.layout}")
    if target.tiled or (target.layout == "BTD" and len(x) != n and "tiles" in masks):
        if "tiles" not in masks:
            raise ValueError("missing tile counts")
        x = regroup(x, masks["tiles"])
    if len(x) != n:
        raise ValueError(f"expected batch length {n}, got {len(x)}")
    key = entry.mask
    if entry.module is None:
        key = next((k for k in (entry.site, rule) if k in masks), None)
    elif not key and rule in ("visual_mean", "text_mean"):
        key = rule
    if key is not None and key not in masks:
        raise ValueError(f"missing mask {key!r}")
    mask = masks.get(key)
    if key is not None:
        expected = x.shape[:2] if target.layout == "BTD" else (n, *x.shape[2:])
        if not torch.is_tensor(mask) or tuple(mask.shape) != tuple(expected):
            raise ValueError(f"mask {key!r} must have shape {tuple(expected)}")
        if mask.dtype != torch.bool and not ((mask == 0) | (mask == 1)).all():
            raise ValueError(f"mask {key!r} must be boolean or binary")
        mask = mask.to(device=x.device, dtype=torch.bool)
    elif target.layout == "BTD":
        if target.tiled or rule in ("visual_mean", "text_mean") or (entry.module and masks):
            raise ValueError(f"specify a valid sequence mask from {list(masks)}")
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
    values = reducers[rule](x, mask)
    if (
        values.ndim != 2
        or values.shape[0] != n
        or not values.shape[1]
        or target.width is not None
        and values.shape[1] != target.width
    ):
        raise ValueError(f"unexpected pooled shape {tuple(values.shape)}")
    return values.float().cpu().numpy().copy(), key


def observe(owner, root, targets, forward, masks, n, metadata=None):
    """One hook per object, regardless of aliases, calls or requested reductions."""
    routes = defaultdict(list)
    for target in targets:
        routes[target.module].append(target)
    counts = defaultdict(int)
    outputs = {}
    observed = {}

    def hook(module, args, out):
        index = counts[module]
        counts[module] += 1
        for target in routes[module]:
            entry = target.selection
            if index != (entry.call or 0):
                continue
            try:
                x = tensor_at(out, entry)
            except ValueError as e:
                raise ValueError(f"{target.path}: {e}") from e
            try:
                array, mask = reduce_tensor(x, target, masks, n)
            except (ValueError, RuntimeError, TypeError) as e:
                raise ValueError(f"{target.path} output {tuple(x.shape)}: {e}") from e
            outputs[entry.site, entry.reducer] = array
            observed[entry.site, entry.reducer] = dict(
                root=type(root).__qualname__,
                path=target.path,
                module_class=type(module).__qualname__,
                location=target.location,
                call=index,
                output_path=list(entry.output_path),
                mask=mask,
                layout=target.layout,
                reducer=entry.reducer,
                dtype=str(x.dtype),
                width=array.shape[1],
            )

    with observing(owner) as attach:
        for module in routes:
            attach(module, hook)
        forward()
    for target in targets:
        entry = target.selection
        calls = counts[target.module]
        if calls <= (entry.call or 0):
            raise ValueError(
                f"{target.path}: missing call {entry.call or 0}, registered module executed {calls} times"
            )
        if entry.call is None and calls != 1:
            raise ValueError(
                f"{target.path}: ambiguous capture, executed {calls} times. Specify zero-based call"
            )
    if metadata is not None:
        if metadata and metadata != observed:
            changed = next(k for k in observed if metadata.get(k) != observed[k])
            raise ValueError(
                f"incompatible capture across batches or snapshots for {changed}: {metadata.get(changed)} vs {observed[changed]}"
            )
        metadata.update(observed)
    return outputs


def capture(model, batch, plan, n, *, metadata=None, targets=None):
    if batch.labels is not None:
        raise ValueError("prompt-only batch required")
    root = root_of(model)
    if targets is None:
        targets = bind(root, plan, model.capture_sites())
    return observe(
        model, root, targets, lambda: model.forward_prompt(batch), batch.masks, n, metadata
    )
