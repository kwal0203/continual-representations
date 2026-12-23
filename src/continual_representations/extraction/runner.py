import numpy as np
import torch

from ..contracts import FeatureBatch, FeatureKey
from ..data.conditions import prompt
from ..registry import models
from ..storage import cache, fingerprint, lines
from ..tasks.base import definitions
from .capture import bind, capture
from .discovery import root_of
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


def resolve_plan(c, model):
    cap = models[c["model"]["adapter"]].configure(c["model"])
    specs = model.capture_sites()
    plan = selections(c["capture"], cap.layouts, specs)
    return plan, bind(root_of(model), plan, specs)


def estimate(c, rows, count, width):
    n = sum(len(group) for *_, group in groups(c, rows))
    storage = c["storage"]
    size = n * count * width * np.dtype(storage["dtype"]).itemsize
    print(f"Pooled cache {size / 2**20:.3f} MiB for {count} snapshots", flush=True)
    if size > storage["max_cache_gib"] * 2**30 and not storage["allow_over_budget"]:
        raise ValueError("cache exceeds budget, set storage.allow_over_budget explicitly")
    return size


def representative(root, c, model, rows):
    task, _, cond, group = next(groups(c, rows))
    samples = group[: c["batch_size"]]
    batch = model.prepare([prompt(root, s, cond, c["data"], task) for s in samples])
    return batch, len(samples)


@torch.inference_mode()
def inspect_batch(root, c, model, rows, count, snapshot=None):
    if snapshot is not None:
        model.load_snapshot(snapshot)
    plan, targets = resolve_plan(c, model)
    batch, n = representative(root, c, model, rows)
    metadata = {}
    outputs = capture(model, batch, plan, n, metadata=metadata, targets=targets)
    for key, info in metadata.items():
        print(key[0], info["layout"], key[1], outputs[key].shape, info)
    estimate(c, rows, count, sum(info["width"] for info in metadata.values()))


def check_training_budget(root, c, model, rows, count):
    _, targets = resolve_plan(c, model)
    if any(t.width is None for t in targets):
        inspect_batch(root, c, model, rows, count)
    else:
        estimate(c, rows, count, sum(t.width for t in targets))


@torch.inference_mode()
def extract(root, c, model, rows, meta, snapshots):
    metadata = {}
    for snapshot in snapshots:
        model.load_snapshot(snapshot)
        model.eval()
        plan, targets = resolve_plan(c, model)
        if not metadata:
            print("Resolved", ", ".join(f"{p.site}/{p.reducer}" for p in plan), flush=True)
            meta["plan"] = [vars(p) for p in plan]
        elif [vars(p) for p in plan] != meta["plan"]:
            raise ValueError("capture plan changed across snapshots")
        for task, split, cond, group in groups(c, rows):
            features = {}
            predictions = []
            batch_size = c["batch_size"]
            for i in range(0, len(group), batch_size):
                samples = group[i : i + batch_size]
                batch = model.prepare([prompt(root, s, cond, c["data"], task) for s in samples])
                first = not metadata
                values = capture(
                    model, batch, plan, len(samples), metadata=metadata, targets=targets
                )
                if first:
                    meta["cache_bytes"] = estimate(
                        c, rows, len(snapshots), sum(info["width"] for info in metadata.values())
                    )
                    meta["sites"] = {}
                    for (site, rule), info in metadata.items():
                        meta["sites"].setdefault(site, {})[rule] = info
                    meta["identity"] = fingerprint(
                        [
                            meta[k]
                            for k in [
                                "config_hash",
                                "manifest_hash",
                                "data_hash",
                                "versions",
                                "sites",
                                "plan",
                            ]
                        ]
                        + [meta.get("local_hash")]
                    )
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
                    dict(provenance, capture=metadata[site, rule]),
                )
