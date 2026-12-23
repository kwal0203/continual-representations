"""Check first clean example per snapshot using independently loaded weights."""

import sys
from pathlib import Path

import numpy as np
import torch

from continual_representations.checkpoints.manifest import verify
from continual_representations.config import resolve, seed
from continual_representations.contracts import Sample, Selection, Snapshot
from continual_representations.data.conditions import prompt
from continual_representations.extraction.capture import capture
from continual_representations.models.base import build
from continual_representations.storage import read, records
from continual_representations.tasks.base import definitions


@torch.inference_mode()
def check(root):
    c = resolve(root / "config.resolved.yaml")
    meta = read(root / "run.json")
    verify(root, c, meta)
    seed(c["seed"])
    model = build(root, c)
    task = next(iter(definitions(c).values()))
    row = min(
        (
            Sample(**r)
            for r in records(root / "data/samples.jsonl")
            if r["task_id"] == task.id and r["split"] == "eval"
        ),
        key=lambda s: s.sample_id,
    )
    plan = [Selection(**p) for p in meta["plan"]]
    for snapshot in meta["snapshots"]:
        model.load_snapshot(Snapshot(**snapshot))
        cid = snapshot["id"]
        batch = model.prepare([prompt(root, row, "clean", c["data"], task)])
        for (site, rule), features in capture(model, batch, plan, 1).items():
            path = root / "features" / cid / task.id / "eval/clean" / site / rule
            expected = np.load(path / "values.npy", mmap_mode="r")[
                read(path / "ids.json").index(row.sample_id)
            ]
            np.testing.assert_allclose(
                features[0],
                expected,
                rtol=0.001 if expected.dtype == np.float16 else 1e-5,
                atol=3e-6,
            )
        if task.candidates:
            pred = records(root / "predictions" / cid / task.id / "clean.jsonl")
            expected = next(r["scores"] for r in pred if r["sample_id"] == row.sample_id)
            np.testing.assert_allclose(
                model.score_candidates(batch, task)[0].float().cpu(), expected, rtol=1e-5, atol=3e-6
            )
        print(cid, "matched")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
