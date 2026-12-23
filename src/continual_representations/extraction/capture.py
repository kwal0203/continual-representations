from functools import partial

import numpy as np
import torch

from ..contracts import FeatureBatch, FeatureKey
from ..storage import cache, lines
from .pooling import pool, rules


@torch.inference_mode()
def capture(model, batch, h, n):
    if batch.labels is not None:
        raise ValueError("prompt-only batch required")
    model.eval()
    sites = model.capture_sites()
    handles = []
    outputs = {}
    seen = set()

    def hook(site, module, args, out):
        if site in seen:
            raise ValueError("repeated capture")
        seen.add(site)
        x = (out if torch.is_tensor(out) else out[0]).detach()
        if x.shape[-1] != sites[site].width:
            raise ValueError("capture width mismatch")
        if site in ("vision", "projector") and "tiles" in batch.masks:
            groups = x.split(batch.masks["tiles"])
            x = torch.nn.utils.rnn.pad_sequence([g.flatten(0, 1) for g in groups], batch_first=True)
        if len(x) != n:
            raise ValueError("batch mismatch")
        for rule in rules(site, h):
            mask = batch.masks.get(site, batch.masks.get(rule))
            if mask is None:
                mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
            outputs[site, rule] = pool(x, mask, rule == "last").float().cpu().numpy()

    try:
        for site in h["sites"]:
            handles.append(sites[site].module.register_forward_hook(partial(hook, site)))
        model.forward_prompt(batch)
        if seen != set(h["sites"]):
            raise ValueError("missing capture")
        return outputs
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def extract(root, c, model, rows, cps, identity):
    h, d = c["capture"], c["data"]
    size = c["training"]["batch_size"]
    for cp in cps:
        cid = cp.checkpoint_id
        model.load_state(root / "checkpoints" / cid)
        for task in d["tasks"]:
            vocab = d["vocab"][task]
            for split in ["probe_fit", "eval"]:
                group = sorted(
                    [s for s in rows if s.task_id == task and s.split == split],
                    key=lambda s: s.sample_id,
                )
                for cond in ["clean"] if split == "probe_fit" else d["conditions"]:
                    features = {}
                    preds = []
                    for i in range(0, len(group), size):
                        samples = group[i : i + size]
                        batch = model.prepare(samples, cond)
                        for key, x in capture(model, batch, h, len(samples)).items():
                            features.setdefault(key, []).append(x)
                        if split == "eval":
                            scores = model.score_candidates(batch, vocab).float().cpu().numpy()
                            if (
                                scores.shape != (len(samples), len(vocab))
                                or not np.isfinite(scores).all()
                            ):
                                raise ValueError("invalid candidate scores")
                            for s, score in zip(samples, scores):
                                j = vocab.index(s.label)
                                preds.append(
                                    dict(
                                        sample_id=s.sample_id,
                                        scene_id=s.scene_id,
                                        task_id=task,
                                        label=s.label,
                                        prediction=vocab[score.argmax()],
                                        scores=score.tolist(),
                                        margin=float(score[j] - np.delete(score, j).max()),
                                    )
                                )
                    if preds:
                        lines(root / "predictions" / cid / task / (cond + ".jsonl"), preds)
                    for (site, rule), xs in features.items():
                        x = np.concatenate(xs)
                        y = x.astype(h["storage_dtype"])
                        if not np.allclose(x, y, rtol=0.001, atol=1e-7):
                            raise ValueError("storage precision loss")
                        cache(
                            root / "features",
                            FeatureBatch(
                                FeatureKey(cid, task, split, cond, site, rule),
                                [s.sample_id for s in group],
                                y,
                            ),
                            identity,
                        )
