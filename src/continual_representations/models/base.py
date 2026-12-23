from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch

from ..contracts import Prompt, Snapshot
from ..storage import write


@dataclass(frozen=True)
class CaptureSpec:
    module: torch.nn.Module
    width: int
    location: str
    axes: str = "BTD"
    tiled: bool = False

    def describe(self):
        return dict(
            width=self.width,
            location=self.location,
            axes=self.axes,
            trainable=any(p.requires_grad for p in self.module.parameters()),
        )


@dataclass
class Batch:
    inputs: dict
    masks: dict
    labels: torch.Tensor | None = None
    projected: torch.Tensor | None = None


class Adapter(Protocol):
    def capture_root(self) -> torch.nn.Module: ...
    def prepare(self, prompts: list[Prompt]) -> Batch: ...
    def capture_sites(self) -> dict[str, CaptureSpec]: ...
    def forward_prompt(self, batch: Batch) -> object: ...
    def load_snapshot(self, snapshot: Snapshot) -> None: ...
    def eval(self) -> None: ...


class Scorer(Protocol):
    def score_candidates(self, batch: Batch, task) -> torch.Tensor: ...


class Trainer(Protocol):
    def prepare(self, prompts: list[Prompt], answers: list[str]) -> Batch: ...
    def training_loss(self, batch: Batch) -> torch.Tensor: ...
    def save_state(self, directory: Path) -> None: ...


def load_weights(path, fmt):
    if fmt == "safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as e:
            raise ValueError("install the vision extra for safetensors") from e
        state = load_file(str(path))
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(
        isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()
    ):
        raise ValueError("expected a flat tensor state dictionary")
    return state


class Trainable(torch.nn.Module):
    def save_state(self, directory):
        params = {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}
        write(directory / "weights.pt", lambda f: torch.save(params, f), True)

    def load_state(self, directory):
        self.restore(load_weights(directory / "weights.pt", "pytorch"))

    def load_snapshot(self, snapshot):
        self.restore(load_weights(snapshot.path, snapshot.format))

    def restore(self, state):
        expected = {k for k, v in self.named_parameters() if v.requires_grad}
        if expected != state.keys():
            raise ValueError(
                f"missing {expected - state.keys()}, unexpected {state.keys() - expected}"
            )
        self.load_state_dict(state, strict=False)


def build(root, c) -> Adapter:
    from ..registry import models

    if c["device"] == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Use a CPU config or CUDA host.")
    factory = models[c["model"]["adapter"]]
    try:
        return factory.build(root, c)
    except ImportError as e:
        raise ImportError(f"Install the {factory.extra} extra: {e}") from e
