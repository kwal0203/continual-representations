"""Produce local validation inputs without network access."""

import shutil
from pathlib import Path

import torch
import yaml

from continual_representations.data.shapes import generate
from continual_representations.storage import lines


def make(base):
    root = base / "three_tasks"
    (root / "data").mkdir(parents=True, exist_ok=True)
    ext = base / "external"
    (ext / "images").mkdir(parents=True, exist_ok=True)
    c = dict(
        image_size=64,
        samples_per_task=dict(train=54, probe_fit=27, eval=27),
        tasks=["shape", "count", "colour"],
    )
    rows = []
    images = []
    for s in generate(root, c, 17):
        label = {"1": "one", "2": "two", "3": "three"}.get(s.label, s.label)
        rows.append(
            dict(
                id=s.sample_id,
                group_id=s.scene_id,
                split=s.split,
                task=s.task_id,
                image=s.image_path,
                text=s.question,
                label=label,
            )
        )
        if s.split == "eval" and s.task_id == "shape" and len(images) < 8:
            path = "images/" + s.scene_id + ".png"
            shutil.copyfile(root / s.image_path, ext / path)
            images.append(
                dict(id=s.scene_id, group_id=s.scene_id, split="eval", task="objects", image=path)
            )
    lines(root / "samples.jsonl", rows)
    lines(ext / "eval.jsonl", images)
    from safetensors.torch import save_file
    from torchvision.models import resnet18

    torch.manual_seed(17)
    net = resnet18(weights=None, num_classes=3)
    snapshots = []
    for i, name in enumerate(["base", "adapted"]):
        if i:
            with torch.no_grad():
                net.layer4[1].conv2.weight.add_(torch.randn_like(net.layer4[1].conv2.weight) * 0.04)
        filename = name + ".safetensors"
        save_file(net.state_dict(), str(ext / filename))
        snapshots.append(dict(id=name, order=i, format="safetensors", path=filename))
    doc = dict(
        schema_version=1,
        description="Synthetic snapshots for correctness testing only. No learned behaviour.",
        snapshots=snapshots,
    )
    (ext / "snapshots.yaml").write_text(yaml.safe_dump(doc))


if __name__ == "__main__":
    make(Path("examples"))
