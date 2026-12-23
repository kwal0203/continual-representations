from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..contracts import Prompt, Sample


class Task(Protocol):
    id: str
    candidates: tuple[str, ...]

    def make_prompt(self, image: object, text: str) -> Prompt: ...


class ScoredTask(Task, Protocol):
    indices: tuple[int, ...]

    def evaluate(self, s: Sample, scores: np.ndarray) -> dict: ...


@dataclass(frozen=True)
class FeaturesOnly:
    id: str
    candidates: tuple[str, ...] = ()

    def make_prompt(self, image, text):
        return Prompt(image, text)


@dataclass(frozen=True)
class Ranking:
    id: str
    candidates: tuple[str, ...] = ()
    indices: tuple[int, ...] = ()
    template: str = "{text}"

    def make_prompt(self, image, text):
        return Prompt(image, self.template.format(text=text))

    def evaluate(self, s, scores):
        pred = self.candidates[scores.argmax()]
        margin = None
        if s.label is not None:
            j = self.candidates.index(s.label)
            margin = float(scores[j] - np.delete(scores, j).max())
        return dict(
            sample_id=s.sample_id,
            scene_id=s.scene_id,
            task_id=s.task_id,
            label=s.label,
            prediction=pred,
            scores=scores.tolist(),
            margin=margin,
        )


def features_only(d):
    if set(d) != {"id", "type"}:
        raise ValueError("features_only takes only id and type")
    return FeaturesOnly(d["id"])


def closed_set(d):
    if set(d) - {"id", "type", "candidates", "class_indices", "prompt"}:
        raise ValueError("unknown task option")
    v = d["candidates"]
    if (
        not isinstance(v, list)
        or len(set(v)) != len(v)
        or len(v) < 2
        or not all(isinstance(a, str) and a.strip() for a in v)
    ):
        raise ValueError("invalid candidates")
    indices = d.get("class_indices", {})
    if indices and (
        set(indices) != set(v)
        or len(set(indices.values())) != len(v)
        or any(type(i) is not int or i < 0 for i in indices.values())
    ):
        raise ValueError("invalid class_indices")
    template = d.get("prompt", "{text}")
    template.format(text="")
    return Ranking(d["id"], tuple(v), tuple(indices[a] for a in v) if indices else (), template)


def definitions(c) -> dict[str, Task]:
    from ..registry import tasks

    return {d["id"]: tasks[d["type"]](d) for d in c["tasks"]}
