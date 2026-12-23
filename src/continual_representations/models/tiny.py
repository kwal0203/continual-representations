import numpy as np
import torch
from torch import nn

from ..data.conditions import inputs
from .base import Batch, CaptureSpec, Trainable


class Transpose(nn.Module):
    def forward(self, x):
        return x.transpose(1, 2)


class Tiny(Trainable):
    def __init__(self, root, c):
        super().__init__()
        self.root, self.data = root, c["data"]
        w = c["model"]["width"]
        self.answers = list(
            dict.fromkeys(a for task in self.data["tasks"] for a in self.data["vocab"][task])
        )
        self.vision = nn.Sequential(
            nn.Conv2d(3, w, 5, 4, 2), nn.GELU(), nn.AvgPool2d(4), nn.Flatten(2), Transpose()
        )
        self.projector = nn.Linear(w, w)
        self.text = nn.Embedding(257, w, padding_idx=0)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(w, w), nn.GELU(), nn.LayerNorm(w)) for _ in range(2)
        )
        self.head = nn.Linear(w, len(self.answers))

    def prepare(self, samples, condition, include_answers=False):
        images, qs = zip(*(inputs(self.root, s, condition, self.data) for s in samples))
        n = self.data["image_size"]
        x = (
            torch.tensor(
                np.stack([np.asarray(im.resize((n, n))) for im in images]), dtype=torch.float32
            ).permute(0, 3, 1, 2)
            / 255
        )
        ids = nn.utils.rnn.pad_sequence(
            [torch.tensor(list(q.encode())) + 1 for q in qs], batch_first=True
        )
        labels = (
            torch.tensor([self.answers.index(s.label) for s in samples])
            if include_answers
            else None
        )
        return Batch(dict(x=x, ids=ids), {}, labels)

    def capture_sites(self):
        w = self.head.in_features
        return {
            k: CaptureSpec(v, w, "post LayerNorm" if k.startswith("fusion") else "unnormalised")
            for k, v in [
                ("vision", self.vision),
                ("projector", self.projector),
                *[(f"fusion.{i}", b) for i, b in enumerate(self.blocks)],
            ]
        }

    def forward_prompt(self, batch):
        x, ids = batch.inputs.values()
        visual = self.projector(self.vision(x))
        z = visual.mean(1) + self.text(ids).sum(1) / (ids != 0).sum(1, keepdim=True)
        for b in self.blocks:
            z = b(z[:, None, :]).squeeze(1)
        return self.head(z)

    def training_loss(self, batch):
        return nn.functional.cross_entropy(self.forward_prompt(batch), batch.labels)

    def score_candidates(self, batch, candidates):
        return self.forward_prompt(batch)[:, [self.answers.index(a) for a in candidates]]
