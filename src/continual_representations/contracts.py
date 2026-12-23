import re
from dataclasses import dataclass

import numpy as np


def safe(s):
    if not isinstance(s, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", s):
        raise ValueError(f"unsafe identifier {s}")
    return s


@dataclass(frozen=True)
class Sample:
    sample_id: str
    scene_id: str
    task_id: str
    split: str
    image_path: str
    question: str
    label: str
    sha256: str


@dataclass(frozen=True)
class Checkpoint:
    checkpoint_id: str
    global_step: int
    task_id: str
    task_step: int
    phase: str
    weights_hash: str


@dataclass(frozen=True)
class FeatureKey:
    checkpoint_id: str
    task_id: str
    split: str
    condition: str
    site: str
    pooling: str

    def path(self):
        return "/".join(map(safe, vars(self).values()))


@dataclass
class FeatureBatch:
    key: FeatureKey
    ids: list[str]
    values: np.ndarray

    def aligned(self, ids):
        index = {s: i for i, s in enumerate(self.ids)}
        if (
            self.values.ndim != 2
            or len(index) != len(self.ids)
            or len(index) != len(ids)
            or set(index) != set(ids)
            or len(index) != len(self.values)
        ):
            raise ValueError("feature ID or shape mismatch")
        return self.values[[index[s] for s in ids]].astype(float)


RUN_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {
        "schema_version": {"const": 1},
        "run_id": {"type": "string", "pattern": "^[a-zA-Z0-9][a-zA-Z0-9_.-]*$"},
        "seed": {"type": "integer", "minimum": 0},
        "fixture": {"type": "boolean"},
        "tasks": {"type": "array", "items": {"type": "string"}, "uniqueItems": True},
        "versions": {"type": "object"},
        "data_hash": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "config_hash": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
    },
    "required": [
        "schema_version",
        "run_id",
        "config_hash",
        "fixture",
        "versions",
        "hardware",
        "data_hash",
        "seed",
        "tasks",
        "revision",
    ],
}
