"""Reload each checkpoint and verify one clean example against the on-disk cache."""

import argparse
from pathlib import Path

import numpy as np
import torch

from continual_representations.config import resolve, seed
from continual_representations.contracts import Sample
from continual_representations.extraction.capture import capture
from continual_representations.models.base import build
from continual_representations.storage import read, records
from continual_representations.training.checkpoints import checkpoints


@torch.inference_mode()
def verify(root: Path):
    c = resolve(root / "config.resolved.yaml")
    seed(c["seed"])
    task = c["data"]["tasks"][0]
    samples = sorted(
        (
            Sample(**r)
            for r in records(root / "data/samples.jsonl")
            if r["task_id"] == task and r["split"] == "eval"
        ),
        key=lambda s: s.sample_id,
    )
    model = build(root, c)
    saved = checkpoints(root)
    if not saved or [vars(cp) for cp in saved] != read(root / "run.json")["checkpoints"]:
        raise ValueError("checkpoint inventory mismatch")
    for cp in saved:
        cid = cp.checkpoint_id
        model.load_state(root / "checkpoints" / cid)
        batch = model.prepare(samples[:1], "clean")
        outputs = capture(model, batch, c["capture"], 1)
        for (site, rule), features in outputs.items():
            path = root / "features" / cid / task / "eval/clean" / site / rule
            index = read(path / "ids.json").index(samples[0].sample_id)
            expected = np.load(path / "values.npy", allow_pickle=False, mmap_mode="r")[index]
            np.testing.assert_allclose(
                features[0],
                expected,
                rtol=0.001 if expected.dtype == np.float16 else 1e-5,
                atol=3e-6,
            )
        scores = model.score_candidates(batch, c["data"]["vocab"][task])
        pred = records(root / "predictions" / cid / task / "clean.jsonl")
        expected = next(r["scores"] for r in pred if r["sample_id"] == samples[0].sample_id)
        np.testing.assert_allclose(scores[0].float().cpu().numpy(), expected, rtol=1e-5, atol=3e-6)
        print(cid, len(outputs), "prompt outputs and scores matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    verify(parser.parse_args().root)
