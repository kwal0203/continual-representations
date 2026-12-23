import shutil

import torch

from continual_representations.config import seed
from continual_representations.models.base import build
from continual_representations.training.checkpoints import checkpoints
from continual_representations.training.sequential import train


def test_resume(prepared):
    root, c, rows = prepared
    m = build(root, c)
    initial = m.head.weight.detach().clone()
    train(root, c, m, rows)
    saved = checkpoints(root)
    assert [p.global_step for p in saved if p.phase == "end"] == [2, 4]
    assert not torch.equal(initial, m.head.weight)
    for p in saved[3:]:
        shutil.rmtree(root / "checkpoints" / p.checkpoint_id)
    seed(92)
    resumed = build(root, c)
    train(root, c, resumed, rows)
    assert checkpoints(root) == saved
    for a, b in zip(m.parameters(), resumed.parameters()):
        assert torch.equal(a, b)
