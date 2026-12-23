import pytest
import yaml

from continual_representations.config import resolve
from continual_representations.data.conditions import inputs
from continual_representations.data.manifest import prepare
from continual_representations.storage import tree


def test_data(prepared, tmp_path):
    root, c, rows = prepared
    other = tmp_path / "other"
    other.mkdir()
    prepare(other, c["data"], 17)
    assert tree(root / "data") == tree(other / "data")
    scenes = {}
    for s in rows:
        assert scenes.setdefault(s.scene_id, s.split) == s.split
        label = s.label
        for cond in c["data"]["conditions"]:
            inputs(root, s, cond, c["data"])
            assert s.label == label and label in c["data"]["vocab"][s.task_id]


def test_local(prepared, tmp_path):
    root, c, rows = prepared
    other = tmp_path / "local"
    other.mkdir()
    c["data"].update(source="jsonl", manifest=str(root / "import.jsonl"), conditions=["clean"])
    (root / "import.jsonl").write_bytes((root / "data/samples.jsonl").read_bytes())
    prepare(other, c["data"], 17)
    assert (other / "data/samples.jsonl").exists()


def test_config(prepared, tmp_path):
    _, c, _ = prepared
    c["capture"]["typo"] = 0
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(c))
    with pytest.raises(ValueError, match="unknown"):
        resolve(p)
