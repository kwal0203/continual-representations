import numpy as np
import torch

from ..contracts import FeatureBatch, FeatureKey
from ..data.conditions import prompt
from ..registry import models
from ..storage import cache, fingerprint, lines
from ..tasks.base import definitions
from .capture import capture
from .sites import selections


def groups(c, rows):
    for task in definitions(c).values():
        for split in ["probe_fit", "eval"]:
            group = sorted(
                [s for s in rows if s.task_id == task.id and s.split == split],
                key=lambda s: s.sample_id,
            )
            if not group:
                continue
            for cond in ["clean"] if split == "probe_fit" else c["data"]["conditions"]:
                yield task, split, cond, group


def plan_for(c, model, rows, count):
    cap = models[c["model"]["adapter"]].configure(c["model"])
    specs = model.capture_sites()
    plan = selections(c["capture"], cap.layouts, specs)
    width = sum(specs[p.site].width for p in plan)
    n = sum(len(group) for *_, group in groups(c, rows))
    storage = c["storage"]
    size = n * count * width * np.dtype(storage["dtype"]).itemsize
    print("Resolved", ", ".join(f"{p.site}/{p.reducer}" for p in plan), flush=True)
    print(f"Pooled cache {size / 2**20:.3f} MiB for {count} snapshots", flush=True)
    if size > storage["max_cache_gib"] * 2**30 and not storage["allow_over_budget"]:
        raise ValueError("cache exceeds budget, set storage.allow_over_budget explicitly")
    return plan, size


@torch.inference_mode()
def inspect_batch(root, c, model, rows, count, snapshot=None):
    plan, _ = plan_for(c, model, rows, count)
    if snapshot is not None:
        model.load_snapshot(snapshot)
    task, _, cond, group = next(groups(c, rows))
    samples = group[: c["batch_size"]]
    batch = model.prepare([prompt(root, s, cond, c["data"], task) for s in samples])
    specs = model.capture_sites()
    for (site, rule), values in capture(model, batch, plan, len(samples)).items():
        print(site, specs[site].axes, rule, values.shape)


@torch.inference_mode()
def extract(root, c, model, rows, meta, snapshots):
    plan, size = plan_for(c, model, rows, len(snapshots))
    specs = model.capture_sites()
    meta["sites"] = {p.site: specs[p.site].describe() for p in plan}
    meta["plan"] = [vars(p) for p in plan]
    meta["cache_bytes"] = size
    meta["identity"] = fingerprint(
        [
            meta[k]
            for k in ["config_hash", "manifest_hash", "data_hash", "versions", "sites", "plan"]
        ]
        + [meta.get("local_hash")]
    )
    for snapshot in snapshots:
        model.load_snapshot(snapshot)
        for task, split, cond, group in groups(c, rows):
            features = {}
            predictions = []
            batch_size = c["batch_size"]
            for i in range(0, len(group), batch_size):
                samples = group[i : i + batch_size]
                batch = model.prepare([prompt(root, s, cond, c["data"], task) for s in samples])
                values = capture(model, batch, plan, len(samples))
                for key, x in values.items():
                    features.setdefault(key, []).append(x)
                if split == "eval" and task.candidates:
                    scores = model.score_candidates(batch, task).float().cpu().numpy()
                    if (
                        scores.shape != (len(samples), len(task.candidates))
                        or not np.isfinite(scores).all()
                    ):
                        raise ValueError("invalid candidate scores")
                    predictions.extend(task.evaluate(s, z) for s, z in zip(samples, scores))
            if predictions:
                lines(root / "predictions" / snapshot.id / task.id / (cond + ".jsonl"), predictions)
            provenance = dict(
                model=c["model"],
                snapshot=vars(snapshot),
                seed=c["seed"],
                data_hash=meta["data_hash"],
                transform=c["data"],
                groups=[s.scene_id for s in group],
                labels=[s.label for s in group],
                site_specs=meta["sites"],
            )
            for (site, rule), xs in features.items():
                x = np.concatenate(xs)
                y = x.astype(c["storage"]["dtype"])
                if not np.allclose(x, y, rtol=0.001, atol=1e-7):
                    raise ValueError("storage precision loss")
                key = FeatureKey(snapshot.id, task.id, split, cond, site, rule)
                cache(
                    root / "features",
                    FeatureBatch(key, [s.sample_id for s in group], y),
                    meta["identity"],
                    provenance,
                )
