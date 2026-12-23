import numpy as np
import torch
from torch import nn

from ..contracts import Capabilities
from .base import Batch, CaptureSpec, Trainable


class Transpose(nn.Module):
    def forward(self, x):
        return x.transpose(1, 2)


class Tiny(Trainable):
    def __init__(self, root, c):
        super().__init__()
        if c["device"] != "cpu":
            raise ValueError("Tiny is a CPU fixture")
        self.size = c["data"]["image_size"]
        w = c["model"]["width"]
        self.answers = list(
            dict.fromkeys(a for t in c["tasks"] for a in t.get("candidates", []))
        ) or c["model"].get("vocabulary", [])
        if not self.answers:
            raise ValueError("provide model.vocabulary for feature-only tiny snapshots")
        self.vision = nn.Sequential(
            nn.Conv2d(3, w, 5, 4, 2), nn.GELU(), nn.AvgPool2d(4), nn.Flatten(2), Transpose()
        )
        self.projector = nn.Linear(w, w)
        self.text = nn.Embedding(257, w, padding_idx=0)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(w, w), nn.GELU(), nn.LayerNorm(w)) for _ in range(2)
        )
        self.last = nn.Identity()
        self.head = nn.Linear(w, len(self.answers))

    def prepare(self, prompts, answers=None):
        images, qs = zip(*[(p.image, p.text) for p in prompts])
        n = self.size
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
            torch.tensor([self.answers.index(a) for a in answers]) if answers is not None else None
        )
        # Conv stride 4 with symmetric padding, then non-overlapping 4x4 pooling.
        side = ((n + 3) // 4) // 4
        masks = {
            "attention_mask": ids.ne(0),
            "patch_tokens": torch.ones(len(ids), side**2, dtype=torch.bool),
            "fusion_tokens": torch.ones(len(ids), 1, dtype=torch.bool),
        }
        return Batch(dict(x=x, ids=ids), masks, labels)

    def capture_root(self):
        return self

    def capture_sites(self):
        w = self.head.in_features
        return {
            k: CaptureSpec(v, w, "post LayerNorm" if k.startswith("fusion") else "unnormalised")
            for k, v in [
                ("vision", self.vision),
                ("projector", self.projector),
                *[(f"fusion.{i}", b) for i, b in enumerate(self.blocks)],
            ]
        } | {"fusion.last": CaptureSpec(self.last, w, "post LayerNorm", "BD")}

    def forward_prompt(self, batch):
        x, ids = batch.inputs.values()
        visual = self.projector(self.vision(x))
        z = visual.mean(1) + self.text(ids).sum(1) / (ids != 0).sum(1, keepdim=True)
        for b in self.blocks:
            z = b(z[:, None, :]).squeeze(1)
        return self.head(self.last(z))

    def training_loss(self, batch):
        return nn.functional.cross_entropy(self.forward_prompt(batch), batch.labels)

    def score_candidates(self, batch, task):
        return self.forward_prompt(batch)[:, [self.answers.index(a) for a in task.candidates]]


def configure(m):
    if (
        set(m) - {"adapter", "width", "vocabulary"}
        or type(m.setdefault("width", 32)) is not int
        or m["width"] < 4
    ):
        raise ValueError("invalid tiny model settings")
    return Capabilities(
        ("image", "text"),
        "candidate_logits",
        "full",
        {k: ("mean", "last") for k in ["vision", "projector", "fusion.0", "fusion.1"]}
        | {"fusion.last": ("identity",)},
        True,
    )
