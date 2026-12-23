import csv
import json
import runpy
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch import nn

from continual_representations import capture_batch, list_modules, pipeline
from continual_representations.config import resolve
from continual_representations.extraction.sites import selections
from continual_representations.models.base import build
from continual_representations.storage import read, tree


def test_arbitrary_model_and_inplace():
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(inplace=True), nn.Linear(16, 3))
    with torch.no_grad():
        model[0].bias[0] = -100
    x = torch.randn(4, 8)
    before = model[0](x).detach()
    expected = model[2](before.relu()).detach()
    result = capture_batch(
        model,
        args=(x,),
        sample_ids=list("abcd"),
        capture=[{"module": k, "reducer": "identity"} for k in ("0", "2")],
    )
    np.testing.assert_array_equal(result["0"], before)
    np.testing.assert_array_equal(result["2"], expected)
    assert result["0"][0, 0] < 0
    assert [m["name"] for m in list_modules(model)] == ["0", "1", "2"]


class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(nn.Identity())
        self.other = self.block[0]
        self.unused = nn.Identity()
        self.calls = 0

    def forward(self, x, *, offset=1, fail=False):
        self.calls += 1
        y = self.block(x)
        if fail:
            raise RuntimeError("forward failed")
        return self.other(y + offset)


def test_discovery_and_calls():
    m = Shared()
    x = torch.tensor([[-2.0, 1.0]])
    entries = list_modules(m, args=(x,))
    assert [e["name"] for e in entries] == ["block", "block.0", "unused"]
    assert entries[1]["aliases"] == ["other"] and entries[1]["calls"] == 2
    assert entries[1]["outputs"][0] == {"shape": [1, 2], "dtype": "torch.float32"}
    assert entries[-1]["calls"] == 0
    assert list_modules(m, filter="other")[0]["name"] == "block.0"
    item = dict(module="block.0", reducer="identity")
    for override, reason in [
        ({}, "ambiguous"),
        ({"call": 2}, "missing call"),
        ({"module": "unused"}, "executed 0"),
        ({"module": "blok.0"}, "block.0.*cr modules"),
    ]:
        with pytest.raises(ValueError, match=reason):
            capture_batch(m, args=(x,), sample_ids=["x"], capture=[item | override])
    for i in [2, 4]:
        count = m.calls
        results = capture_batch(
            m,
            args=(x,),
            kwargs=dict(offset=i),
            sample_ids=["x"],
            capture=[
                item | dict(call=0, alias="first"),
                item | dict(module="other", call=1, alias="second"),
            ],
        )
        assert m.calls == count + 1
        np.testing.assert_array_equal(results["first"], x)
        np.testing.assert_array_equal(results["second"], x + i)


def test_cleanup_and_modes(monkeypatch):
    m = Shared().train()
    m.other.eval()
    flags = [s.training for s in m.modules()]
    seen = []

    def owned(module, args, out):
        seen.append(
            (module.training, torch.is_inference_mode_enabled(), len(module._forward_hooks))
        )

    handle = m.other.register_forward_hook(owned)
    x = torch.ones(1, 1)
    item = dict(module="other", call=0, reducer="identity")
    with pytest.raises(RuntimeError, match="forward failed"):
        capture_batch(
            m,
            args=(x,),
            kwargs=dict(fail=True),
            sample_ids=["a"],
            capture=[item, dict(item, alias="again")],
        )
    assert seen == [(False, True, 2)]
    assert [s.training for s in m.modules()] == flags and len(m.other._forward_hooks) == 1
    with monkeypatch.context() as mp:

        def broken(*args):
            raise RuntimeError("registration failed")

        mp.setattr(m.unused, "register_forward_hook", broken)
        with pytest.raises(RuntimeError, match="registration"):
            capture_batch(
                m, args=(x,), sample_ids=["a"], capture=[item, dict(item, module="unused")]
            )
    assert [s.training for s in m.modules()] == flags and len(m.other._forward_hooks) == 1
    torch.testing.assert_close(m(x), x + 1)
    handle.remove()


class Nested(nn.Module):
    def forward(self, x):
        return ({"states": [x + 2, "metadata"]}, x)


def test_structured_and_invalid_inputs():
    m = nn.Sequential(Nested())
    x = torch.ones(2, 3)
    entry = dict(module="0", reducer="identity", output_path=[0, "states", 0])

    def run(entries, ids=("a", "b")):
        return capture_batch(m, args=(x,), sample_ids=ids, capture=entries)

    np.testing.assert_array_equal(run([entry])["0"], x + 2)
    for path in ([], [2], [0, "bad"], [0, "states", 1], [0, "states", True]):
        with pytest.raises(ValueError, match="output_path"):
            run([dict(entry, output_path=path)])
        assert not m[0]._forward_hooks
    with pytest.raises(ValueError, match="duplicate"):
        run([entry, entry])
    with pytest.raises(ValueError, match="unique"):
        run([entry], ["a", "a"])
    with pytest.raises(ValueError, match="batch length"):
        run([entry], ["a"])
    for bad in [
        dict(site="layer4"),
        dict(layout="BTD"),
        dict(call=-1),
        dict(call=True),
        dict(foo=1),
    ]:
        with pytest.raises(ValueError):
            selections([entry | bad], {})


def test_sequence_masks():
    m = nn.Sequential(nn.Identity())
    plan = [dict(module="0", alias=r, reducer=r, mask="valid") for r in ("mean", "last")]
    for n, t in [(2, 4), (1, 3)]:
        x = torch.arange(n * t, dtype=torch.float32).reshape(n, t, 1)
        mask = torch.tensor([[False] + [True] * (t - 1), [True] * (t - 1) + [False]])[:n]
        args = dict(model=m, args=(x,), capture=plan, sample_ids=list(range(n)))
        result = capture_batch(**args, masks={"valid": mask})
        for i in range(n):
            np.testing.assert_array_equal(result["mean"][i], x[i, mask[i]].mean(0))
            np.testing.assert_array_equal(result["last"][i], x[i, mask[i]][-1])
        for masks in ({}, {"valid": mask[:, :-1]}, {"valid": torch.zeros_like(mask)}):
            with pytest.raises(ValueError, match="mask"):
                capture_batch(**args, masks=masks)
            assert not m[0]._forward_hooks


def test_resnet_named(tmp_path, capsys):
    pytest.importorskip("torchvision")
    pytest.importorskip("safetensors")
    runpy.run_path("scripts/make_phase2_fixtures.py")["make"](tmp_path / "examples")
    template = Path("configs/v2/resnet-named.yaml")
    config = tmp_path / template
    config.parent.mkdir(parents=True)
    c = yaml.safe_load(template.read_text())
    config.write_text(yaml.safe_dump(dict(c, capture=[{"site": "unknown"}])))
    pipeline.modules(config, "layer1.0.conv1", True)
    line = json.loads(capsys.readouterr().out.strip())
    assert line["calls"] == 1 and line["outputs"][0]["shape"] == [8, 64, 16, 16]
    c["capture"].append(dict(site="layer4", reducer="spatial_mean"))
    config.write_text(yaml.safe_dump(c))
    root = tmp_path / "named"
    pipeline.execute("run", root, config)
    cfg = resolve(config)
    model = build(root, cfg).eval()
    from continual_representations.contracts import Sample, Snapshot
    from continual_representations.extraction.runner import representative
    from continual_representations.storage import records

    rows = [Sample(**s) for s in records(root / "data/samples.jsonl")]
    batch, n = representative(root, cfg, model, rows)
    ids = sorted(s.sample_id for s in rows)
    assert len(list((root / "features").rglob("module.*/spatial_mean/values.npy"))) == 6
    for snap in read(root / "run.json")["snapshots"]:
        model.load_snapshot(Snapshot(**snap))
        expected = []

        def reference(module, args, out):
            expected.append(out.detach().clone().mean((2, 3)).numpy())

        h = model.model.layer1[0].conv1.register_forward_hook(reference)
        with torch.inference_mode():
            model.forward_prompt(batch)
        h.remove()

        def block(site):
            folder = root / "features" / snap["id"] / "objects/eval/clean" / site / "spatial_mean"
            assert read(folder / "ids.json") == ids
            return np.load(folder / "values.npy")

        for site, width in zip(["layer1.0.conv1", "layer2.1.conv2", "layer4"], [64, 128, 512]):
            assert block("module." + site).shape == (n, width)
        np.testing.assert_array_equal(expected[0], block("module.layer1.0.conv1"))
        np.testing.assert_array_equal(block("layer4"), block("module.layer4"))
    original = tree(root / "analyses/full")
    for override in [dict(call=0), dict(output_path=[0])]:
        changed = dict(c, capture=[c["capture"][0] | override, *c["capture"][1:]])
        config.write_text(yaml.safe_dump(changed))
        with pytest.raises(ValueError, match="resume"):
            pipeline.execute("run", root, config, resume=True)
    (tmp_path / "examples").rename(tmp_path / "hidden")
    pipeline.execute("analyse", root, metrics=["linear_cka"], analysis_id="offline")
    pipeline.execute("report", root, analysis_id="offline")
    with (root / "analyses/offline/comparisons.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 4
    assert tree(root / "analyses/full") == original


def test_tiled_and_inconsistent_captures():
    from continual_representations.extraction.capture import bind, observe

    model = nn.Sequential(nn.Identity())
    x = torch.arange(6.0).reshape(3, 2, 1)
    capture = [dict(module="0", reducer="mean", mask="patch")]
    masks = {"tiles": [2, 1], "patch": torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])}
    result = capture_batch(
        model, args=(x,), sample_ids=["left", "right"], capture=capture, masks=masks
    )
    np.testing.assert_array_equal(result["0"], [[1.5], [4.5]])
    targets = bind(model, selections([dict(module="0", reducer="identity")], {}), {})
    schema = {}
    observe(model, model, targets, lambda: model(torch.ones(2, 4)), {}, 2, schema)
    with pytest.raises(ValueError, match="incompatible capture"):
        observe(model, model, targets, lambda: model(torch.ones(1, 3)), {}, 1, schema)


def test_named_tiny_masks(prepared):
    from continual_representations.extraction.capture import capture
    from continual_representations.extraction.runner import representative

    root, c, rows = prepared
    model = build(root, c)
    batch, n = representative(root, c, model, rows)
    plan = selections(
        [
            dict(module="text", mask="attention_mask", reducer="mean"),
            dict(module="projector", mask="patch_tokens", reducer="mean"),
            dict(site="projector", reducer="mean"),
        ],
        {"projector": ("mean",)},
    )
    result = capture(model, batch, plan, n)
    np.testing.assert_array_equal(result["module.projector", "mean"], result["projector", "mean"])
    assert result["module.text", "mean"].shape == (n, c["model"]["width"])
