import random

import numpy as np
import yaml

from .contracts import safe
from .extraction.sites import selections
from .metrics.registry import select
from .registry import conditions, datasets, models, strategies
from .tasks.base import definitions


def seed(n):
    import torch

    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)
    torch.set_num_threads(2)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def keys(d, required, extra=""):
    missing = set(required.split()) - d.keys()
    unknown = d.keys() - set((required + " " + extra).split())
    check(not missing and not unknown, f"missing {missing}, unknown {unknown}")


def resolve(path, *, discovery=False):
    c = yaml.safe_load(path.read_text())
    if discovery:
        c.setdefault("capture", [])
    keys(
        c,
        "schema_version seed device model data tasks checkpoints capture analysis",
        "training storage batch_size",
    )
    check(c["schema_version"] == 2, "use schema_version 2")
    check(
        type(c["seed"]) is int and 0 <= c["seed"] < 2**32 and c["device"] in ("cpu", "cuda"),
        "invalid seed or device",
    )
    m, d, a, cp = c["model"], c["data"], c["analysis"], c["checkpoints"]
    cap = models[m["adapter"]].configure(m)
    keys(
        d,
        "source conditions",
        "path samples_per_task blur_radius_px image_size paraphrases options",
    )
    datasets[d["source"]]
    for section, key in [(d, "path"), (m, "local_path"), (cp, "manifest")]:
        if key in section:
            section[key] = str((path.parent / section[key]).resolve())
    check(
        "clean" in d["conditions"] and len(set(d["conditions"])) == len(d["conditions"]),
        "require unique conditions including clean",
    )
    for name in d["conditions"]:
        conditions[safe(name)]
    check(
        d.setdefault("image_size", 64) >= 16 and d.setdefault("blur_radius_px", 1.0) > 0,
        "invalid image parameters",
    )
    tasks = definitions(c)
    check(tasks and len(tasks) == len(c["tasks"]), "require distinct tasks")
    for name, task in tasks.items():
        safe(name)
        if task.candidates:
            check(cap.scoring, "adapter does not score candidates")
            if cap.scoring == "class_logits":
                check(
                    task.indices and max(task.indices) < m["num_classes"],
                    "provide class_indices within model output",
                )
            else:
                check(not task.indices, "class_indices require classifier logits")
    if not discovery:
        selections(c["capture"], cap.layouts)
    storage = c.setdefault("storage", {})
    keys(storage, "", "max_cache_gib dtype allow_over_budget")
    check(
        storage.setdefault("dtype", "float32") in ("float32", "float16")
        and storage.setdefault("max_cache_gib", 1) > 0
        and type(storage.setdefault("allow_over_budget", False)) is bool,
        "invalid storage",
    )
    if cp["source"] == "external":
        keys(cp, "source manifest")
        check("training" not in c, "external runs cannot train")
    else:
        keys(cp, "source")
        check(
            cp["source"] == "train" and cap.update and "training" in c,
            "unsupported checkpoint source or training",
        )
        t = c["training"]
        keys(
            t,
            "strategy update steps_per_task batch_size save_every_steps",
            "learning_rate accumulation reset_optimizer_per_task phases",
        )
        strategies[t["strategy"]]
        check(
            t["update"] == cap.update
            and t.setdefault("learning_rate", 0.001) > 0
            and type(t.setdefault("reset_optimizer_per_task", True)) is bool,
            "invalid update or optimizer",
        )
        t.setdefault("accumulation", 1)
        check(
            all(
                type(t[k]) is int and t[k] > 0
                for k in ["accumulation", "steps_per_task", "batch_size", "save_every_steps"]
            ),
            "invalid training sizes",
        )
        phases = t.setdefault("phases", [dict(id=name, task=name) for name in tasks])
        check(
            phases and len({safe(p["id"]) for p in phases}) == len(phases),
            "require unique phase IDs",
        )
        for p in phases:
            keys(p, "id task")
            check(
                p["task"] in tasks and tasks[p["task"]].candidates,
                "training requires a closed-set task",
            )
    batch = c.setdefault("batch_size", c.get("training", {}).get("batch_size", 8))
    check(type(batch) is int and batch > 0, "invalid extraction batch size")
    keys(a, "metrics references", "k_subspace k_neighbors bootstrap_replicates max_pairwise_rows")
    select(a["metrics"])
    check(
        a["references"]
        and len(a["references"]) == len(set(a["references"]))
        and set(a["references"]) <= {"initial", "previous", "task_end"},
        "invalid references",
    )
    for k, v in dict(
        k_subspace=5, k_neighbors=5, bootstrap_replicates=100, max_pairwise_rows=2048
    ).items():
        check(type(a.setdefault(k, v)) is int and a[k] > 0, f"invalid {k}")
    return c
