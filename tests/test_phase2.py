import csv
import runpy
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from continual_representations import pipeline, registry
from continual_representations.config import resolve
from continual_representations.contracts import Capabilities, Sample
from continual_representations.extraction.capture import regroup
from continual_representations.extraction.sites import selections
from continual_representations.metrics import compare_arrays
from continual_representations.models.base import Batch, CaptureSpec
from continual_representations.storage import read, records, tree


def dump(path, config):
    path.write_text(yaml.safe_dump(config))
    return path


def test_array_api():
    ids = ["b", "a", "c", "d"]
    x = np.arange(12).reshape(4, 3)
    y = np.column_stack([x, x])[::-1]
    scores = compare_arrays(x, ids, y, ids[::-1])
    assert scores["linear_cka"].value == pytest.approx(1)
    assert scores["rsa"].value == pytest.approx(1)
    with pytest.raises(ValueError):
        compare_arrays(x, ids, y, ids, ["relative_l2"])
    with pytest.raises(ValueError):
        compare_arrays(x, ids, y, ids[:-1] + ["a"])
    assert compare_arrays(x, ids, x * 0, ids)["linear_cka"].reason


def test_selectors_and_tiles():
    layout = {"decoder.*": ("text_mean",)}
    plan = selections(
        [dict(site="decoder.all", reducer="text_mean")], layout, ["decoder.10", "decoder.2"]
    )
    assert [p.site for p in plan] == ["decoder.2", "decoder.10"]
    assert (
        selections([dict(site="decoder.last", reducer="text_mean")], layout, ["decoder.2"])[0].site
        == "decoder.2"
    )
    with pytest.raises(ValueError, match="valid reducers"):
        selections([dict(site="decoder.0", reducer="spatial_mean")], layout)
    x = torch.arange(6).reshape(3, 2, 1)
    assert regroup(x, [2, 1]).squeeze(-1).tolist() == [[0, 1, 2, 3], [4, 5, 0, 0]]


def test_export_and_reimport(prepared, tmp_path):
    root, c, _ = prepared
    pipeline.execute("run", root, resume=True)
    del c["training"]
    c["checkpoints"] = dict(source="external", manifest=str(root / "snapshots.yaml"))
    target = tmp_path / "reimport"
    pipeline.execute("run", target, dump(tmp_path / "ext.yaml", c))
    assert tree(root / "predictions") == tree(target / "predictions")
    for path in (root / "features").rglob("values.npy"):
        assert path.read_bytes() == (target / path.relative_to(root)).read_bytes()


def test_custom_text(tmp_path, monkeypatch):
    class Encoder(torch.nn.Module):
        def __init__(self, root, c):
            super().__init__()
            self.layer = torch.nn.Identity()

        def prepare(self, prompts):
            ids = torch.tensor([[int(p.text), 10] for p in prompts])
            return Batch({"x": ids.float()[..., None]}, {"tokens": ids != 10})

        def capture_sites(self):
            return {"tokens": CaptureSpec(self.layer, 1, "raw")}

        def forward_prompt(self, batch):
            return self.layer(batch.inputs["x"] * self.factor)

        def load_snapshot(self, snapshot):
            self.factor = torch.load(snapshot.path, weights_only=True)["factor"]

    def data(root, c, seed):
        for i in range(4):
            yield Sample(str(i), str(i), "sentences", "eval", question=str(i))

    for catalog, name, fn in [
        (
            registry.models,
            "encoder",
            registry.ModelFactory(
                lambda m: Capabilities(("text",), None, None, {"tokens": ("mean",)}), Encoder
            ),
        ),
        (registry.datasets, "sentences", data),
    ]:
        monkeypatch.setitem(catalog, name, fn)
        with pytest.raises(ValueError):
            catalog.register(name, fn)
    snapshots = []
    for i in [1, 0]:
        torch.save({"factor": torch.tensor(i + 1)}, tmp_path / f"{i}.pt")
        snapshots.append(dict(id=f"s{i}", format="pytorch", path=f"{i}.pt", order=i))
    dump(tmp_path / "snap.yaml", dict(schema_version=1, snapshots=snapshots))
    c = dict(
        schema_version=2,
        seed=1,
        device="cpu",
        model=dict(adapter="encoder"),
        data=dict(source="sentences", conditions=["clean"]),
        tasks=[dict(id="sentences", type="features_only")],
        checkpoints=dict(source="external", manifest="snap.yaml"),
        capture=[dict(site="tokens", reducer="mean")],
        analysis=dict(metrics="all", references=["initial"]),
    )
    root = tmp_path / "demo"
    pipeline.execute("run", root, dump(tmp_path / "config.yaml", c))
    assert np.load(next((root / "features/s0").rglob("values.npy"))).ravel().tolist() == [
        0,
        1,
        2,
        3,
    ]
    with (root / "analyses/full/comparisons.csv").open() as f:
        assert float(
            next(r for r in csv.DictReader(f) if r["metric"] == "linear_cka")["value"]
        ) == pytest.approx(1)
    assert "probe_fixed" in (root / "analyses/full/report.md").read_text()
    (tmp_path / "0.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed external"):
        pipeline.execute("extract", root)


@pytest.fixture(scope="module")
def examples(tmp_path_factory):
    pytest.importorskip("torchvision")
    pytest.importorskip("safetensors")
    path = tmp_path_factory.mktemp("fixtures")
    runpy.run_path("scripts/make_phase2_fixtures.py")["make"](path / "examples")
    shutil.copytree("configs/v2", path / "configs/v2")
    return path


def test_three(examples, tmp_path):
    path = examples / "configs/v2/tiny-three-tasks.yaml"
    root = tmp_path / "sequence"
    pipeline.execute("run", root, path)
    snaps = read(root / "run.json")["snapshots"]
    assert [s["step"] for s in snaps] == list(range(0, 31, 5))
    assert [(s["step"], s["completed_task"]) for s in snaps if s["completed_task"]] == [
        (10, "shape"),
        (20, "count"),
        (30, "colour"),
    ]
    c = yaml.safe_load(path.read_text())
    c["tasks"].reverse()
    c["data"]["path"] = str(examples / "examples/three_tasks/samples.jsonl")
    config = dump(tmp_path / "reversed.yaml", c)
    assert resolve(config)["training"]["phases"][0]["task"] == "colour"
    rows = records(Path(c["data"]["path"]))
    rows[0]["split"] = "eval"
    from continual_representations.storage import lines

    lines(Path(c["data"]["path"]), rows)
    with pytest.raises(ValueError, match="leakage"):
        pipeline.execute("validate", root, config)


def test_external(examples, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("forbidden call")

    monkeypatch.setitem(registry.strategies, "sequential", forbidden)
    monkeypatch.setattr(torch.optim, "AdamW", forbidden)
    path = examples / "configs/v2/resnet-external.yaml"
    root = tmp_path / "external"
    pipeline.execute("prepare", root, path)
    before = tree(root)
    with pytest.raises(ValueError):
        pipeline.execute("train", root)
    assert before == tree(root)
    for stage in ["import-checkpoints", "extract", "analyse", "report"]:
        pipeline.execute(stage, root)
    assert len(list((root / "features").rglob("values.npy"))) == 6
    for site in ["layer2", "layer4"]:
        x, y = [
            np.load(next((root / "features" / k).rglob(f"{site}/spatial_mean/values.npy")))
            for k in ["base", "adapted"]
        ]
        assert np.array_equal(x, y) == (site == "layer2")
    with (root / "analyses/full/comparisons.csv").open() as f:
        results = list(csv.DictReader(f))
    assert len(results) == 6 and all(
        r["reference_checkpoint"] == "base" and r["checkpoint"] == "adapted" for r in results
    )
    assert not (root / "train").exists() and not (root / "predictions").exists()
    before = tree(root / "analyses/full")
    monkeypatch.setattr(pipeline, "build", forbidden)
    weights = examples / "examples/external"
    hidden = examples / "hidden"
    weights.rename(hidden)
    shutil.rmtree(root / "data")
    try:
        pipeline.execute(
            "analyse", root, metrics=["linear_cka", "rsa", "stable_rank"], analysis_id="extra"
        )
        shutil.rmtree(root / "features")
        pipeline.execute("report", root, analysis_id="extra")
    finally:
        hidden.rename(weights)
    assert before == tree(root / "analyses/full")


def test_invalid_state(examples, tmp_path):
    from continual_representations.contracts import Snapshot
    from continual_representations.models.base import build

    c = resolve(examples / "configs/v2/resnet-external.yaml")
    p = tmp_path / "bad.pt"
    torch.save({"unexpected": torch.ones(1)}, p)
    with pytest.raises(RuntimeError, match="Missing key"):
        build(tmp_path, c).load_snapshot(Snapshot("bad", 0, str(p), "pytorch", ""))


def test_single_classifier(examples, tmp_path):
    c = resolve(examples / "configs/v2/resnet-external.yaml")
    ext = examples / "examples/external"
    manifest = dict(
        schema_version=1,
        snapshots=[
            dict(id="only", order=7, format="safetensors", path=str(ext / "base.safetensors"))
        ],
    )
    c["checkpoints"]["manifest"] = str(dump(tmp_path / "snap.yaml", manifest))
    c["tasks"] = [
        dict(
            id="objects",
            type="closed_set",
            candidates=["two", "zero"],
            class_indices={"two": 2, "zero": 0},
        )
    ]
    c["analysis"]["metrics"] = ["stable_rank"]
    root = tmp_path / "single"
    pipeline.execute("run", root, dump(tmp_path / "config.yaml", c))
    assert not (root / "analyses/full/behaviour.csv").exists()
    assert (root / "analyses/full/spectrum.csv").exists()
    assert not (root / "analyses/full/comparisons.csv").exists()
    scores = records(root / "predictions/only/objects/clean.jsonl")
    assert len(scores[0]["scores"]) == 2 and scores[0]["margin"] is None
    with pytest.raises(ValueError, match="new --analysis-id"):
        pipeline.execute("analyse", root, metrics=["effective_rank"])
    with pytest.raises(ValueError, match="distinct reference"):
        pipeline.execute("analyse", root, metrics=["linear_cka"], analysis_id="invalid")


def test_repeated_phase_and_cross_task(prepared, tmp_path):
    from continual_representations.contracts import FeatureKey
    from continual_representations.metrics import compare_blocks

    _, c, _ = prepared
    c["training"]["phases"] += [dict(id="again", task="colour")]
    root = tmp_path / "revisit"
    pipeline.execute("run", root, dump(tmp_path / "again.yaml", c))
    snaps = read(root / "run.json")["snapshots"]
    assert [s["phase_id"] for s in snaps if s["completed_task"]] == ["colour", "count", "again"]

    def key(task):
        return FeatureKey(snaps[0]["id"], task, "eval", "clean", "vision", "mean")

    a, b = key("colour"), key("count")
    with pytest.raises(ValueError, match="mapping"):
        compare_blocks(root, a, root, b)
    mapping = {
        sid: sid.replace("colour", "count")
        for sid in read(root / "features" / a.path() / "ids.json")
    }
    result = compare_blocks(root, a, root, b, mapping=mapping)
    assert result["mapping"] == mapping and result["results"]["linear_cka"][
        "value"
    ] == pytest.approx(1)
