"""Compare deterministic observations, ignoring run identifiers and provenance paths."""

import csv
import sys
from pathlib import Path

import numpy as np

from continual_representations.storage import read, records


def verify(left, right):
    for split in ["train", "probe_fit", "eval"]:

        def ids(root):
            return [
                r["sample_id"] for r in records(root / "data/samples.jsonl") if r["split"] == split
            ]

        assert ids(left) == ids(right)
    assert records(left / "train/history.jsonl") == records(right / "train/history.jsonl")

    def files(root, pattern):
        return {p.relative_to(root) for p in root.glob(pattern)}

    for pattern in ["features/**/values.npy", "predictions/**/*.jsonl"]:
        paths = files(left, pattern)
        assert paths and paths == files(right, pattern)
        for p in paths:
            if p.suffix == ".npy":
                assert read((left / p).with_name("ids.json")) == read(
                    (right / p).with_name("ids.json")
                )
                np.testing.assert_array_equal(np.load(left / p), np.load(right / p))
            else:
                assert records(left / p) == records(right / p)
        print(pattern, len(paths), "matched")

    def rows(p):
        with p.open() as f:
            for row in csv.DictReader(f):
                if (
                    row.get("reference") in ("initial", "task_end")
                    and row["checkpoint"] == row["reference_checkpoint"]
                ):
                    continue
                row.pop("run_id")
                row["scope"] = row["scope"].casefold()
                row.pop("units", None)
                yield row

    a = left / "analyses/full"
    b = right / "analyses/full"
    for path in a.glob("*.csv"):
        x, y = list(rows(path)), list(rows(b / path.name))
        assert len(x) == len(y)
        for i, (r, s) in enumerate(zip(x, y)):
            if r != s:
                raise ValueError(
                    (path.name, i, {k: (v, s.get(k)) for k, v in r.items() if v != s.get(k)})
                )
        print(path.name, len(x), "matching rows")


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
