from dataclasses import dataclass
from typing import Protocol

import torch

from ..storage import write


@dataclass
class CaptureSpec:
    module: torch.nn.Module
    width: int
    location: str

    def describe(self):
        return dict(
            width=self.width,
            location=self.location,
            trainable=any(p.requires_grad for p in self.module.parameters()),
        )


@dataclass
class Batch:
    inputs: dict
    masks: dict
    labels: torch.Tensor | None = None
    projected: torch.Tensor | None = None


class Adapter(Protocol):
    def prepare(self, samples, condition, include_answers=False) -> Batch: ...
    def training_loss(self, batch) -> torch.Tensor: ...
    def capture_sites(self) -> dict[str, CaptureSpec]: ...
    def forward_prompt(self, batch): ...
    def score_candidates(self, batch, candidates) -> torch.Tensor: ...
    def save_state(self, directory): ...
    def load_state(self, directory): ...


class Trainable(torch.nn.Module):
    def save_state(self, directory):
        params = {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}
        write(directory / "weights.pt", lambda f: torch.save(params, f), True)

    def load_state(self, directory):
        state = torch.load(directory / "weights.pt", map_location="cpu", weights_only=True)
        if state.keys() != {k for k, v in self.named_parameters() if v.requires_grad}:
            raise ValueError("trainable component mismatch")
        self.load_state_dict(state, strict=False)


def build(root, c):
    if c["device"] == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Use a CPU float32 config or CUDA host.")
    if c["model"]["adapter"] == "tiny":
        from .tiny import Tiny

        return Tiny(root, c)
    from .smolvlm import Smol

    return Smol(root, c)
