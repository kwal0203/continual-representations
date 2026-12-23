import pytest
import yaml

from continual_representations.config import resolve
from continual_representations.data.conditions import prompt
from continual_representations.data.manifest import prepare
from continual_representations.storage import tree
from continual_representations.tasks.base import definitions


def test_data(prepared, tmp_path):
    root, c, rows = prepared
    other = tmp_path / "other"
    other.mkdir()
    prepare(other, c)
    assert tree(root / "data") == tree(other / "data")
    scenes = {}
    for s in rows:
        assert scenes.setdefault(s.scene_id, s.split) == s.split
        label = s.label
        for cond in c["data"]["conditions"]:
            prompt(root, s, cond, c["data"], definitions(c)[s.task_id])
            assert s.label == label and label in definitions(c)[s.task_id].candidates


def test_local(prepared, tmp_path):
    root, c, rows = prepared
    other = tmp_path / "local"
    other.mkdir()
    from continual_representations.storage import lines

    path = root / "import.jsonl"
    lines(
        path,
        [
            dict(
                id=s.sample_id,
                group_id=s.scene_id,
                split=s.split,
                task=s.task_id,
                image=s.image_path,
                text=s.question,
                label=s.label,
            )
            for s in rows
        ],
    )
    c["data"].update(source="jsonl", path=str(path), conditions=["clean"])
    prepare(other, c)
    assert (other / "data/samples.jsonl").exists()


def test_config(prepared, tmp_path):
    _, c, _ = prepared
    c["capture"][0]["typo"] = 0
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(c))
    with pytest.raises(ValueError, match="unknown"):
        resolve(p)
