from functools import partial

import torch

from ..registry import reducers


def regroup(x, tiles):
    groups = x.split(tiles)
    return torch.nn.utils.rnn.pad_sequence([g.flatten(0, 1) for g in groups], batch_first=True)


@torch.inference_mode()
def capture(model, batch, plan, n):
    if batch.labels is not None:
        raise ValueError("prompt-only batch required")
    model.eval()
    sites = model.capture_sites()
    handles = []
    outputs = {}
    seen = set()
    requested = {s.site for s in plan}

    def hook(site, module, args, out):
        if site in seen:
            raise ValueError("repeated capture")
        seen.add(site)
        spec = sites[site]
        x = (out if torch.is_tensor(out) else out[0]).detach()
        if spec.tiled:
            x = regroup(x, batch.masks["tiles"])
        if x.ndim != len(spec.axes) or len(x) != n:
            raise ValueError(f"{site} expected {spec.axes} with {n} examples")
        for entry in plan:
            if entry.site != site:
                continue
            rule = entry.reducer
            mask = batch.masks.get(site, batch.masks.get(rule))
            if mask is None and spec.axes == "BTD":
                if rule in ("visual_mean", "text_mean"):
                    raise ValueError(f"{site} missing {rule} mask")
                mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
            values = reducers[rule](x, mask)
            if values.shape != (n, spec.width):
                raise ValueError(f"{site} capture shape mismatch")
            outputs[site, rule] = values.float().cpu().numpy().copy()

    try:
        for site in requested:
            handles.append(sites[site].module.register_forward_hook(partial(hook, site)))
        model.forward_prompt(batch)
        if seen != requested:
            raise ValueError("missing capture")
        return outputs
    finally:
        for handle in handles:
            handle.remove()
