import shutil
from dataclasses import replace
from pathlib import Path

from ..contracts import Sample, safe
from ..storage import lines, records, sha
from .conditions import sheet
from .shapes import generate


def prepare(root, c, seed):
    (root / "data").mkdir()
    if c["source"] == "shapes":
        rows = list(generate(root, c, seed))
    else:
        path = Path(c["manifest"]).resolve()
        rows = []
        for row in records(path):
            s = Sample(**row)
            src = (path.parent / s.image_path).resolve()
            if (
                Path(s.image_path).is_absolute()
                or not src.is_relative_to(path.parent)
                or sha(src) != s.sha256
            ):
                raise ValueError("bad image path or hash")
            dst = "data/" + s.sha256 + ".img"
            shutil.copyfile(src, root / dst)
            rows.append(replace(s, image_path=dst))
    scenes = {}
    ids = set()
    images = {}
    for s in rows:
        if safe(s.sample_id) in ids or s.label not in c["vocab"][s.task_id] or not s.question:
            raise ValueError("duplicate ID or invalid question/label")
        ids.add(s.sample_id)
        if (
            scenes.setdefault(safe(s.scene_id), (s.split, s.sha256)) != (s.split, s.sha256)
            or images.setdefault(s.sha256, s.split) != s.split
        ):
            raise ValueError("scene leakage or inconsistent image")
    for t in c["tasks"]:
        for split, n in c["samples_per_task"].items():
            group = [s for s in rows if s.split == split and s.task_id == t]
            if (
                len(group) != n
                or len({s.scene_id for s in group}) != n
                or (split == "probe_fit" and {s.label for s in group} != set(c["vocab"][t]))
            ):
                raise ValueError(f"invalid sample counts or coverage for {t}/{split}")
    if len(rows) != sum(c["samples_per_task"].values()) * len(c["tasks"]):
        raise ValueError("unexpected samples")
    lines(root / "data/samples.jsonl", map(vars, rows))
    sheet(root, rows, c)
