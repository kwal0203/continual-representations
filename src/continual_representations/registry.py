"""Explicit extension points. Only trusted Python code registers factories."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Generic, TypeVar

from .contracts import Capabilities, Sample

if TYPE_CHECKING:
    from torch import Tensor

    from .contracts import Prompt
    from .models.base import Adapter
    from .tasks.base import Task

T = TypeVar("T")


class Registry(dict[str, T], Generic[T]):
    def register(self, name: str, value: T) -> None:
        if name in self:
            raise ValueError(f"duplicate registration {name}")
        self[name] = value

    def __missing__(self, key):
        raise ValueError(f"unknown {key!r}, available: {', '.join(self)}")


@dataclass(frozen=True)
class ModelFactory:
    configure: Callable[[dict], Capabilities]
    build: Callable[[Path, dict], "Adapter"]
    extra: str | None = None


models = Registry[ModelFactory]()
datasets = Registry[Callable[[Path, dict, int], Iterator[Sample]]]()
tasks = Registry[Callable[[dict], "Task"]]()
conditions = Registry[Callable[["Prompt", str, dict], "Prompt"]]()
strategies = Registry[Callable[[Path, dict, "Adapter", list[Sample]], None]]()
reducers = Registry[Callable[["Tensor", "Tensor | None"], "Tensor"]]()


def install():
    from .data import conditions as shifts
    from .data import jsonl, shapes
    from .extraction.pooling import install_reducers
    from .models import resnet, smolvlm, tiny
    from .tasks.base import closed_set, features_only

    models.register("tiny", ModelFactory(tiny.configure, tiny.Tiny))
    models.register("smolvlm", ModelFactory(smolvlm.configure, smolvlm.Smol, "vlm"))
    models.register("resnet18", ModelFactory(resnet.configure, resnet.ResNet, "vision"))
    datasets.register("shapes", shapes.generate)
    datasets.register("jsonl", jsonl.generate)
    tasks.register("closed_set", closed_set)
    tasks.register("features_only", features_only)
    for name, fn in shifts.TRANSFORMS.items():
        conditions.register(name, fn)
    install_reducers(reducers)

    def sequential(*args):
        from .training.sequential import train

        return train(*args)

    strategies.register("sequential", sequential)


install()
