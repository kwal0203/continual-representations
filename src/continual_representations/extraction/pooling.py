import torch


def pool(x, mask, last=False):
    if x.ndim != 3 or x.shape[:2] != mask.shape or not mask.any(1).all():
        raise ValueError("invalid token mask")
    if last:
        idx = (mask.long() * torch.arange(x.size(1), device=x.device)).max(1).values
        return x[torch.arange(len(x), device=x.device), idx]
    return x.masked_fill(~mask[:, :, None], 0).float().sum(1) / mask.sum(1, keepdim=True)


def spatial(x, mask):
    if x.ndim != 4:
        raise ValueError("expected BCHW")
    if mask is None:
        return x.float().mean((2, 3))
    return pool(x.flatten(2).transpose(1, 2), mask.flatten(1))


def install_reducers(registry):
    for name in ["mean", "text_mean", "visual_mean"]:
        registry.register(name, pool)
    registry.register("last", lambda x, m: pool(x, m, True))
    registry.register("spatial_mean", spatial)
    registry.register("identity", lambda x, m: x)
