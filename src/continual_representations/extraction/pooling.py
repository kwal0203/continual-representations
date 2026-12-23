import torch


def pool(x, mask, last=False):
    if x.ndim != 3 or x.shape[:2] != mask.shape or not mask.any(1).all():
        raise ValueError("invalid token mask")
    if last:
        idx = (mask.long() * torch.arange(x.size(1), device=x.device)).max(1).values
        return x[torch.arange(len(x), device=x.device), idx]
    return x.masked_fill(~mask[:, :, None], 0).float().sum(1) / mask.sum(1, keepdim=True)


def rules(site, h):
    if site.startswith("decoder"):
        return ["visual_mean", "text_mean"] + (["last"] if "last" in h["pooling"] else [])
    return ["mean"] if site in ["vision", "projector"] else h["pooling"]
