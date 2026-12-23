from dataclasses import replace

import numpy as np
import pytest
import torch

from continual_representations.contracts import FeatureBatch, FeatureKey
from continual_representations.extraction.capture import capture
from continual_representations.extraction.pooling import pool
from continual_representations.models.base import build
from continual_representations.storage import cache, load


def test_pool():
    x = torch.arange(6.0).reshape(2, 3, 1)
    mask = torch.tensor([[1, 1, 0], [0, 1, 1]], dtype=torch.bool)
    assert pool(x, mask).tolist() == [[0.5], [4.5]]
    assert pool(x, mask, True).tolist() == [[1], [5]]
    with pytest.raises(ValueError):
        pool(x, ~torch.ones_like(mask))


def test_hooks(prepared, monkeypatch):
    root, c, rows = prepared
    model = build(root, c)
    from continual_representations.contracts import Selection
    from continual_representations.data.conditions import prompt
    from continual_representations.tasks.base import definitions

    def prepare(group, training=False):
        return model.prepare(
            [prompt(root, s, "clean", c["data"], definitions(c)[s.task_id]) for s in group],
            [s.label for s in group] if training else None,
        )

    h = [Selection(**p) for p in c["capture"]]
    b = prepare(rows[:2])
    a = capture(model, b, h, 2)
    z = capture(model, prepare([replace(rows[0], label="wrong")]), h, 1)
    for k in a:
        np.testing.assert_allclose(a[k][0], z[k][0], atol=2e-6)
    with pytest.raises(ValueError):
        capture(model, prepare(rows[:2], True), h, 2)
    with pytest.raises(KeyError):
        capture(model, b, h + [Selection("missing", "mean")], 2)
    monkeypatch.setattr(model, "forward_prompt", lambda b: None)
    with pytest.raises(ValueError, match="missing"):
        capture(model, b, h, 2)
    assert not any(m._forward_hooks for m in model.modules())


def test_cache(tmp_path):
    key = FeatureKey("step", "colour", "eval", "clean", "vision", "mean")
    cache(tmp_path, FeatureBatch(key, ["a"], np.ones((1, 3))), "id")
    assert load(tmp_path, key, "id").values.sum() == 3
    with pytest.raises(ValueError):
        load(tmp_path, key, "changed")
    (tmp_path / key.path() / "values.npy").write_bytes(b"bad")
    with pytest.raises(ValueError):
        load(tmp_path, key, "id")
