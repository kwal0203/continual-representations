import numpy as np
import pytest

from continual_representations.analysis.behaviour import paired
from continual_representations.analysis.trajectories import trajectory
from continual_representations.contracts import FeatureBatch
from continual_representations.metrics.probes import fit


def test_alignment():
    b = FeatureBatch(None, ["b", "a"], np.array([[2], [1]]))
    assert b.aligned(["a", "b"]).tolist() == [[1], [2]]
    for ids in [["b", "c"], ["a"], ["a", "a"]]:
        with pytest.raises(ValueError):
            b.aligned(ids)


def test_return():
    a = np.array([[0.0]])
    t = list(trajectory([0, 2, 5], [a, a + 2, a]))
    assert (
        t[1]["speed"] == 1
        and t[2]["path"] == 4
        and t[2]["efficiency"] == 0
        and t[0]["efficiency"] is None
    )
    with pytest.raises(ValueError):
        list(trajectory([0, 0], [a, a]))


def test_changes():
    p = paired(np.array([True, True, False, True]), np.array([False, False, True, True]), 17, 100)
    assert p["gap_pp"] == 25 and p["lost"] == 2 and p["gained"] == 1


def test_probe():
    x = np.array([[-2], [-1], [1], [2]])
    for centroid in [True, False]:
        predict = fit(x, np.array(["a", "a", "b", "b"]), 17, centroid)
        assert predict(np.array([[3], [-4]])).tolist() == ["b", "a"]


def test_forgetting(tmp_path):
    from types import SimpleNamespace

    from continual_representations.analysis.behaviour import behaviour
    from continual_representations.storage import lines

    c = {"seed": 17, "data": {"conditions": ["clean"]}, "analysis": {"bootstrap_replicates": 10}}
    samples = [
        SimpleNamespace(sample_id=str(i), scene_id=str(i), task_id="a", label="x") for i in range(4)
    ]
    cps = []
    for i, num in enumerate([1, 2, 4, 1]):
        cp = SimpleNamespace(
            checkpoint_id=str(i),
            global_step=i,
            task_id="a" if i < 2 else "b",
            phase="end" if i in (1, 3) else "intermediate",
        )
        cps.append(cp)
        lines(
            tmp_path / "predictions" / str(i) / "a/clean.jsonl",
            [
                dict(vars(s), margin=1, prediction="x" if j < num else "y")
                for j, s in enumerate(samples)
            ],
        )
    result = list(behaviour(tmp_path, c, cps, "a", samples))
    assert result[0]["forgetting_pp"] is None
    assert result[2]["forgetting_pp"] == -50
    assert result[-1]["best_prior_pp"] == result[-1]["forgetting_pp"] == 25
