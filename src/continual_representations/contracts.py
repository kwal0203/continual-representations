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
    image_path: str | None = None
    question: str = ""
    label: str | None = None
    sha256: str | None = None
    metadata: dict | None = None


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
    key: FeatureKey | None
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


@dataclass(frozen=True)
class Prompt:
    image: object | None
    text: str


@dataclass(frozen=True)
class Snapshot:
    id: str
    order: int
    path: str
    format: str
    sha256: str
    step: int | None = None
    completed_task: str | None = None
    phase_id: str | None = None

    @property
    def position(self) -> int:
        return self.order if self.step is None else self.step


@dataclass(frozen=True)
class Selection:
    site: str
    reducer: str
    module: str | None = None
    alias: str | None = None
    output_path: tuple[int | str, ...] = ()
    call: int | None = None
    layout: str | None = None
    mask: str | None = None


@dataclass(frozen=True)
class Capabilities:
    modalities: tuple[str, ...]
    scoring: str | None
    update: str | None
    layouts: dict[str, tuple[str, ...]]
    fixture: bool = False
