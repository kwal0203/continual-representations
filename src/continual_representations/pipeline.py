import importlib.metadata as packages
import math
import platform
import resource
import subprocess
import tempfile
import time
from pathlib import Path

import yaml
from threadpoolctl import threadpool_limits

from .analysis.compare import validate_metrics
from .checkpoints.manifest import external, native, publish, verify
from .config import check, resolve, seed
from .contracts import Sample, Snapshot, safe
from .data.manifest import prepare
from .extraction.runner import check_training_budget, extract, inspect_batch, representative
from .models.base import build
from .registry import models, strategies
from .storage import fingerprint, read, records, save, tree, write


def identity(c):
    return fingerprint({k: v for k, v in c.items() if k != "analysis"})


def cache_hash(root):
    return [tree(root / k) for k in ("features", "predictions")]


def versions():
    result = {}
    for k in [
        "torch",
        "numpy",
        "scipy",
        "scikit-learn",
        "pillow",
        "pyyaml",
        "matplotlib",
        "peft",
        "transformers",
        "torchvision",
        "safetensors",
    ]:
        try:
            result[k] = packages.version(k)
        except packages.PackageNotFoundError:
            pass
    return result


def schedule(c):
    t = c["training"]
    return 1 + len(t["phases"]) * math.ceil(t["steps_per_task"] / t["save_every_steps"])


def metadata(root, c):
    m = c["model"]
    cap = models[m["adapter"]].configure(m)
    return dict(
        schema_version=2,
        run_id=safe(root.name),
        config_hash=identity(c),
        seed=c["seed"],
        tasks=[t["id"] for t in c["tasks"]],
        model=m,
        fixture=cap.fixture,
        scoring=cap.scoring,
        revision=m.get("revision"),
        hardware=platform.platform() + " " + c["device"],
        versions=versions(),
        python=platform.python_version(),
        code=subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip()
        or None,
        data_hash=tree(root / "data"),
        created=time.time(),
    )


def validate_training_metrics(c, rows):
    phases = c["training"]["phases"]
    validate_metrics(c, rows, [None] + [p["task"] for p in phases])


def preflight(stage, config):
    c = resolve(config)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rows = prepare(root, c)
        snapshots = external(c)[0] if c["checkpoints"]["source"] == "external" else None
        if snapshots:
            validate_metrics(c, rows, [s.completed_task for s in snapshots])
        else:
            validate_training_metrics(c, rows)
        if stage == "validate":
            return
        seed(c["seed"])
        model = build(root, c)
        print("Modalities", models[c["model"]["adapter"]].configure(c["model"]).modalities)
        print("Trainable parameters", sum(p.numel() for p in model.parameters() if p.requires_grad))
        inspect_batch(
            root,
            c,
            model,
            rows,
            len(snapshots) if snapshots else schedule(c),
            snapshots[0] if snapshots else None,
        )


def obtain(root, c, rows, meta):
    if c["checkpoints"]["source"] == "external":
        snapshots, description = external(c)
        validate_metrics(c, rows, [s.completed_task for s in snapshots])
    else:
        validate_training_metrics(c, rows)
        seed(c["seed"])
        model = build(root, c)
        check_training_budget(root, c, model, rows, schedule(c))
        meta["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        strategies[c["training"]["strategy"]](root, c, model, rows)
        snapshots, description = native(root, c)
    publish(root, c, meta, snapshots, description)


def execute(stage, root, config=None, resume=False, metrics=None, analysis_id="full"):
    start = time.monotonic()
    if stage in ("validate", "inspect"):
        return preflight(stage, config)
    path = root / "config.resolved.yaml"
    manifest = root / "run.json"
    full = stage == "run"
    if stage == "prepare" or full and not resume:
        check(config is not None, "provide --config")
        c = resolve(config)
        safe(root.name)
        if root.exists():
            raise FileExistsError(f"{root} exists, use --resume or a new path")
        root.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            work = Path(tmp) / root.name
            work.mkdir()
            prepare(work, c)
            write(work / path.name, lambda f: yaml.safe_dump(c, f, sort_keys=False))
            save(work / manifest.name, metadata(work, c))
            work.rename(root)
        if not full:
            return
    offline = stage in ("analyse", "report")
    c = yaml.safe_load(path.read_text()) if offline else resolve(path)
    meta = read(manifest)
    check(
        meta["schema_version"] == 2 and meta["config_hash"] == identity(c),
        "incompatible run config",
    )
    if config and resume:
        check(identity(resolve(config)) == identity(c), "changed resume configuration")
    source = "train" if c["checkpoints"]["source"] == "train" else "import-checkpoints"
    if stage in ("train", "import-checkpoints"):
        check(stage == source, f"this run requires {source}")
    out = root / "analyses" / safe(analysis_id)
    if not offline:
        check(tree(root / "data") == meta["data_hash"], "sample manifest or image changed")
        rows = [Sample(**s) for s in records(root / "data/samples.jsonl")]
        if "local_path" in c["model"]:
            h = tree(Path(c["model"]["local_path"]))
            check(meta.setdefault("local_hash", h) == h, "local weights changed")
            save(manifest, meta)
        if "snapshots" in meta:
            verify(root, c, meta)
        elif full or stage == source:
            obtain(root, c, rows, meta)
            save(manifest, meta)
            print(source, "complete", flush=True)
        else:
            raise ValueError(f"run {source} first")
        if (full or stage == "extract") and "cache_hash" not in meta:
            seed(c["seed"])
            extract(root, c, build(root, c), rows, meta, [Snapshot(**s) for s in meta["snapshots"]])
            meta["cache_hash"] = cache_hash(root)
            save(manifest, meta)
            print("extract complete", flush=True)
    if stage in ("extract", "analyse") or full:
        check(meta.get("cache_hash") == cache_hash(root), "missing or damaged cache")
    if stage == "analyse" or full:
        from .analysis.compare import analyse

        with threadpool_limits(1):
            analyse(root, out, c, meta, [Snapshot(**s) for s in meta["snapshots"]], metrics)
    if stage == "report" or full:
        from .reporting.report import report

        report(root, out, c, meta)
    meta.setdefault("timings", {})[stage] = dict(
        seconds=time.monotonic() - start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save(manifest, meta)


def modules(config, pattern=None, dry_run=False):
    import json

    from .extraction.discovery import discover, root_of

    c = resolve(config, discovery=True)
    seed(c["seed"])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model = build(root, c)
        forward = None
        if dry_run:
            if c["checkpoints"]["source"] == "external":
                model.load_snapshot(external(c)[0][0])
            rows = prepare(root, c)
            batch, _ = representative(root, c, model, rows)

            def forward():
                model.forward_prompt(batch)

        entries = discover(root_of(model), pattern, forward, model)
        if not entries:
            print("No registered modules matched", pattern)
        for entry in entries:
            print(json.dumps(entry))
