"""Check two runs for exact reproducibility, ignoring only the run identifier."""

import csv
import sys
from pathlib import Path

from continual_representations.storage import tree


def verify(left, right):
    for folder in ("data", "features", "predictions"):
        if not (left / folder).is_dir() or tree(left / folder) != tree(right / folder):
            raise ValueError(f"Mismatch in {folder}")
    if (left / "train/history.jsonl").read_bytes() != (right / "train/history.jsonl").read_bytes():
        raise ValueError("Training history changed")

    def rows(root, name):
        with (root / "analyses/full" / name).open() as f:
            for row in csv.DictReader(f):
                del row["run_id"]
                yield row

    for name in (
        "behaviour.csv",
        "comparisons.csv",
        "spectrum.csv",
        "probes.csv",
        "trajectories.csv",
    ):
        n = 0
        for n, (a, b) in enumerate(zip(rows(left, name), rows(right, name), strict=True), 1):
            if a != b:
                raise ValueError(f"{name} differs at record {n}")
        print(name, n, "matching rows")


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
