import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .contracts import FeatureBatch


def digest(b):
    return hashlib.sha256(b).hexdigest()


def fingerprint(x):
    return digest(json.dumps(x, sort_keys=True, allow_nan=False).encode())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tree(p):
    return fingerprint(
        {
            str(f.relative_to(p)): sha(f)
            for f in p.rglob("*")
            if f.is_file() and not f.name.startswith(".tmp")
        }
    )


def write(p, writer, binary=False):
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb" if binary else "w", dir=p.parent, prefix=".tmp", delete=False
    ) as f:
        try:
            writer(f)
        except BaseException:
            Path(f.name).unlink(missing_ok=True)
            raise
    os.replace(f.name, p)


def save(p, x):
    write(p, lambda f: json.dump(x, f, indent=2, allow_nan=False))


def read(p):
    return json.loads(p.read_text())


def lines(p, rows):
    write(p, lambda f: f.writelines(json.dumps(r, allow_nan=False) + "\n" for r in rows))


def records(p):
    return [json.loads(s) for s in p.read_text().splitlines()]


def table(p, rows):
    def emit(f):
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

    write(p, emit)


def cache(root, b, identity, provenance=None):
    p = root / b.key.path()
    if not np.isfinite(b.values).all():
        raise ValueError("nonfinite capture")
    write(p / "values.npy", lambda f: np.save(f, b.values, allow_pickle=False), True)
    save(p / "ids.json", b.ids)
    save(
        p / "meta.json",
        dict(
            identity=identity,
            provenance=provenance,
            key=vars(b.key),
            shape=b.values.shape,
            dtype=str(b.values.dtype),
            values=sha(p / "values.npy"),
            ids=sha(p / "ids.json"),
        ),
    )


def load(root, key, identity):
    p = root / key.path()
    m = read(p / "meta.json")
    if (
        m["identity"] != identity
        or m["key"] != vars(key)
        or m["values"] != sha(p / "values.npy")
        or m["ids"] != sha(p / "ids.json")
    ):
        raise ValueError(f"invalid cache {p}")
    x = np.load(p / "values.npy", allow_pickle=False, mmap_mode="r")
    if list(x.shape) != m["shape"] or str(x.dtype) != m["dtype"]:
        raise ValueError(f"shape or dtype mismatch in {p}")
    return FeatureBatch(key, read(p / "ids.json"), x)
