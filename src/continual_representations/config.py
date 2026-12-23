import random
import re

import numpy as np
import yaml

from .contracts import safe
from .data.shapes import VOCAB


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


def resolve(path):
    c = yaml.safe_load(path.read_text())
    keys(c, "schema_version seed device model data training capture analysis")
    m, d, t, h, a = [c[k] for k in ("model", "data", "training", "capture", "analysis")]
    check(
        c["schema_version"] == 1
        and c["device"] in ("cuda", "cpu")
        and type(c["seed"]) is int
        and 0 <= c["seed"] < 2**32,
        "invalid version, device or seed",
    )
    tiny = m["adapter"] == "tiny"
    if tiny:
        keys(m, "adapter width")
        check(
            type(m["width"]) is int and m["width"] >= 4 and c["device"] == "cpu",
            "tiny requires CPU and width >=4",
        )
        sites = ["vision", "projector", "fusion.0", "fusion.1"]
    else:
        keys(m, "adapter name revision precision rank alpha train_connector", "local_path")
        check(
            m["adapter"] == "smolvlm"
            and re.fullmatch("[a-f0-9]{40}", m["revision"])
            and m["precision"] in ("float32", "bfloat16")
            and min(m["rank"], m["alpha"]) > 0
            and isinstance(m["train_connector"], bool),
            "invalid SmolVLM settings, pin revision by commit SHA",
        )
        sites = ["vision", "projector"] + [f"decoder.{i}" for i in range(30)]
    keys(
        d,
        "source image_size tasks samples_per_task conditions blur_radius_px",
        "manifest vocab paraphrases",
    )
    keys(d["samples_per_task"], "train probe_fit eval")
    check(
        d["image_size"] >= 16
        and d["blur_radius_px"] > 0
        and min(d["samples_per_task"].values()) > 0,
        "invalid scene settings",
    )
    if d["source"] == "shapes":
        check(d["tasks"] == list(VOCAB) and d.get("vocab", VOCAB) == VOCAB, "invalid shapes tasks")
        d["vocab"] = VOCAB
    else:
        check(
            d["source"] == "jsonl"
            and "manifest" in d
            and set(d["tasks"]) == set(d["vocab"])
            and len(d["tasks"]) == len(set(d["tasks"])) == 2,
            "invalid JSONL settings",
        )
        if set(d["conditions"]) & {"paraphrase", "combined"}:
            keys(d["paraphrases"], " ".join(d["tasks"]))
    for task in d["tasks"]:
        v = d["vocab"][safe(task)]
        check(
            len(set(v)) == len(v) >= 2 and all(isinstance(x, str) and x.strip() for x in v),
            "invalid vocabulary",
        )
    keys(
        t,
        "steps_per_task batch_size learning_rate save_every_steps reset_optimizer_per_task",
        "accumulation",
    )
    t.setdefault("accumulation", 1)
    keys(h, "sites pooling storage_dtype max_cache_gib")
    keys(a, "metrics references k_subspace k_neighbors bootstrap_replicates", "max_pairwise_rows")
    a.setdefault("max_pairwise_rows", 2048)
    from .metrics.registry import select

    select(a["metrics"])
    for seq, allowed in [
        (d["conditions"], ["clean", "blur", "paraphrase", "combined"]),
        (h["sites"], sites),
        (h["pooling"], ["mean", "last"]),
        (a["references"], ["initial", "previous", "task_end"]),
    ]:
        check(
            seq and len(seq) == len(set(seq)) and set(seq) <= set(allowed),
            f"invalid selection {seq}",
        )
    check(
        "clean" in d["conditions"]
        and "mean" in h["pooling"]
        and h["storage_dtype"] in ("float32", "float16"),
        "require clean, mean and supported storage dtype",
    )
    check(
        isinstance(t["reset_optimizer_per_task"], bool)
        and t["learning_rate"] > 0
        and h["max_cache_gib"] > 0
        and all(
            type(x) is int and x > 0
            for x in [
                t["steps_per_task"],
                t["batch_size"],
                t["accumulation"],
                t["save_every_steps"],
                a["k_subspace"],
                a["k_neighbors"],
                a["bootstrap_replicates"],
                a["max_pairwise_rows"],
                *d["samples_per_task"].values(),
            ]
        ),
        "invalid budgets or steps",
    )
    return c
