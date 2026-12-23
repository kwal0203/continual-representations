from ..contracts import safe
from ..registry import datasets, models
from ..storage import lines, sha
from ..tasks.base import definitions
from .conditions import prompt, sheet


def prepare(root, c):
    (root / "data").mkdir()
    d = c["data"]
    tasks = definitions(c)
    cap = models[c["model"]["adapter"]].configure(c["model"])
    rows = list(datasets[d["source"]](root, dict(d, tasks=list(tasks)), c["seed"]))
    scenes = {}
    ids = set()
    images = {}
    pairs = set()
    for s in rows:
        if (
            safe(s.sample_id) in ids
            or s.task_id not in tasks
            or s.split not in ("train", "probe_fit", "eval")
        ):
            raise ValueError(f"duplicate ID or invalid task/split {s.sample_id}")
        ids.add(s.sample_id)
        task = tasks[s.task_id]
        if not s.image_path and not s.question:
            raise ValueError("missing input")
        if s.image_path and (
            not (root / s.image_path).resolve().is_relative_to((root / "data").resolve())
            or sha(root / s.image_path) != s.sha256
        ):
            raise ValueError("bad image")
        if scenes.setdefault(safe(s.scene_id), s.split) != s.split or (
            s.sha256 and images.setdefault(s.sha256, s.split) != s.split
        ):
            raise ValueError("scene leakage")
        if (s.scene_id, s.task_id) in pairs:
            raise ValueError("duplicate scene for task")
        pairs.add((s.scene_id, s.task_id))
        if task.candidates and s.label is not None and s.label not in task.candidates:
            raise ValueError("invalid label")
        for cond in d["conditions"] if s.split == "eval" else ["clean"]:
            p = prompt(root, s, cond, d, task)
            if (
                "image" in cap.modalities
                and p.image is None
                or "text" in cap.modalities
                and not p.text
            ):
                raise ValueError(f"{s.sample_id} requires {cap.modalities}")
    for name, task in tasks.items():
        for split in ["eval", "train", "probe_fit"]:
            group = [s for s in rows if s.task_id == name and s.split == split]
            if split == "eval" and not group:
                raise ValueError(f"missing eval for {name}")
            labels = {s.label for s in group}
            if None in labels and len(labels) > 1:
                raise ValueError("partly labelled split")
            if (
                split == "train"
                and name in [p["task"] for p in c.get("training", {}).get("phases", [])]
                and (not group or None in labels)
            ):
                raise ValueError(f"missing labelled train for {name}")
            if (
                split == "probe_fit"
                and group
                and (
                    None in labels
                    or len(labels) < 2
                    or task.candidates
                    and labels != set(task.candidates)
                )
            ):
                raise ValueError("invalid probe label coverage")
    lines(root / "data/samples.jsonl", map(vars, rows))
    sheet(root, rows, d, tasks)
    return rows
