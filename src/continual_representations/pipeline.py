import math
import platform
import resource
import shutil
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import yaml
from threadpoolctl import threadpool_limits

from .config import check, resolve, seed
from .contracts import RUN_SCHEMA, Checkpoint, Sample, safe
from .data.manifest import prepare
from .extraction.pooling import rules
from .storage import fingerprint, read, records, save, tree, write


def estimate(c):
    m, h, d, t = c["model"], c["capture"], c["data"], c["training"]
    count = 1 + len(d["tasks"]) * math.ceil(t["steps_per_task"] / t["save_every_steps"])
    rows = d["samples_per_task"]["probe_fit"] + len(d["conditions"]) * d["samples_per_task"]["eval"]
    width = sum(
        m.get("width", 768 if s == "vision" else 576) * len(rules(s, h)) for s in h["sites"]
    )
    size = rows * count * width * (4 if h["storage_dtype"] == "float32" else 2)
    gpu = (
        0
        if c["device"] == "cpu"
        else (1 if m["precision"] == "float32" else 0.5) + 2 * t["batch_size"]
    )
    print(f"Pooled cache {size / 2**20:.2f} MiB, rough GPU estimate {gpu} GiB", flush=True)
    check(size <= h["max_cache_gib"] * 2**30, "cache budget exceeded")
    return size


def execute(stage, root, config=None, resume=False, metrics=None, analysis_id="full"):
    start = time.monotonic()
    path = root / "config.resolved.yaml"
    manifest = root / "run.json"
    full = stage == "run"
    if stage == "inspect":
        from .models.base import build

        c = resolve(config)
        estimate(c)
        seed(c["seed"])
        model = build(root, c)
        print("Trainable parameters", sum(p.numel() for p in model.parameters() if p.requires_grad))
        for k, v in model.capture_sites().items():
            print(k, v.describe())
        return
    if stage == "prepare" or full and not resume:
        check(config is not None, "provide --config")
        c = resolve(config)
        size = estimate(c)
        safe(root.name)
        root.mkdir(parents=True, exist_ok=False)
        check(shutil.disk_usage(root).free > size, "insufficient disk")
        write(path, lambda f: yaml.safe_dump(c, f, sort_keys=False))
        prepare(root, c["data"], c["seed"])
        m = c["model"]
        fixture = m["adapter"] == "tiny"
        rev = m.get("revision", "tiny-v1")
        packages = ["torch", "numpy", "scipy", "scikit-learn", "pillow", "pyyaml", "matplotlib"] + (
            [] if fixture else ["peft", "transformers", "torchvision"]
        )
        meta = dict(
            schema_version=1,
            run_id=safe(root.name),
            fixture=fixture,
            config_hash=fingerprint(c),
            seed=c["seed"],
            tasks=c["data"]["tasks"],
            revision=rev,
            processor_revision=rev,
            preprocessing=dict(data=c["data"], longest_edge=None if fixture else 512),
            hardware=platform.platform() + " " + platform.processor() + " " + c["device"],
            dtype=m.get("precision", "float32"),
            versions={k: version(k) for k in packages},
            python=platform.python_version(),
            code=subprocess.run(
                ["git", "rev-parse", "--verify", "HEAD"], capture_output=True, text=True
            ).stdout.strip()
            or None,
            data_hash=tree(root / "data"),
            created=time.time(),
            cache_bytes=size,
        )
        save(manifest, meta)
        if not full:
            return
    c = resolve(path)
    meta = read(manifest)
    check(
        meta["schema_version"] == 1
        and set(RUN_SCHEMA["required"]) <= meta.keys()
        and meta["fixture"] is (c["model"]["adapter"] == "tiny")
        and meta["seed"] == c["seed"]
        and meta["tasks"] == c["data"]["tasks"]
        and meta["config_hash"] == fingerprint(c)
        and (config is None or resolve(config) == c),
        "incompatible run config",
    )
    out = root / "analyses" / safe(analysis_id)
    if stage != "report":
        check(tree(root / "data") == meta["data_hash"], "sample manifest or image changed")
        rows = [Sample(**r) for r in records(root / "data/samples.jsonl")]
    if stage != "report" and "checkpoint_hash" in meta and (root / "checkpoints").exists():
        check(meta["checkpoint_hash"] == tree(root / "checkpoints"), "changed checkpoints")
    if stage == "extract" and "cache_hash" in meta:
        check(
            meta["cache_hash"] == [tree(root / k) for k in ("features", "predictions")],
            "damaged cache",
        )
    for part in ["train", "extract"]:
        if stage != part and not full:
            continue
        if part == "train" and "checkpoints" in meta:
            continue
        if part == "extract":
            check("checkpoints" in meta, "train first")
            if "cache_hash" in meta:
                continue
            check((root / "checkpoints").exists(), "missing checkpoints for extraction")
        import torch

        from .models.base import build
        from .training.checkpoints import checkpoints

        seed(c["seed"])
        m = c["model"]
        if "local_path" in m:
            local = tree(Path(m["local_path"]))
            check(meta.setdefault("local_hash", local) == local, "local weights changed")
            save(manifest, meta)
        check(
            all(version(k) == v for k, v in meta["versions"].items()),
            "package versions changed since preparation",
        )
        model = build(root, c)
        meta["sites"] = {k: v.describe() for k, v in model.capture_sites().items()}
        meta["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if c["device"] == "cuda":
            meta["gpu"] = torch.cuda.get_device_name()
        if part == "train":
            from .training.sequential import train

            train(root, c, model, rows)
            meta["checkpoints"] = [vars(cp) for cp in checkpoints(root)]
            meta["checkpoint_hash"] = tree(root / "checkpoints")
            meta["identity"] = fingerprint(
                [
                    {k: v for k, v in c.items() if k != "analysis"},
                    meta["data_hash"],
                    meta["checkpoints"],
                    meta.get("local_hash"),
                    meta["versions"],
                    meta["sites"],
                ]
            )
        else:
            from .extraction.capture import extract

            extract(root, c, model, rows, checkpoints(root), meta["identity"])
            meta["cache_hash"] = [tree(root / k) for k in ("features", "predictions")]
        del model
        save(manifest, meta)
        print(part, "complete", flush=True)
    if stage == "analyse" or full:
        from .analysis.compare import analyse

        check(
            meta.get("cache_hash") == [tree(root / k) for k in ("features", "predictions")],
            "missing or damaged cache, complete extraction first",
        )
        with threadpool_limits(1):
            analyse(
                root, out, c, meta, rows, [Checkpoint(**cp) for cp in meta["checkpoints"]], metrics
            )
    if stage == "report" or full:
        from .reporting.report import report

        report(root, out, c, meta)
    meta.setdefault("timings", {})[stage] = dict(
        seconds=time.monotonic() - start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save(manifest, meta)
