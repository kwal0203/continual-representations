from pathlib import Path

import pytest
import yaml

from continual_representations.config import resolve, seed
from continual_representations.contracts import Sample
from continual_representations.pipeline import execute
from continual_representations.storage import records


@pytest.fixture
def prepared(tmp_path):
    c = resolve(Path("configs/v2/smoke.yaml"))
    c["training"].update(steps_per_task=2, save_every_steps=1)
    c["data"]["samples_per_task"] = dict(train=27, probe_fit=27, eval=9)
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump(c))
    root = tmp_path / "demo"
    execute("prepare", root, config)
    seed(17)
    return root, c, [Sample(**r) for r in records(root / "data/samples.jsonl")]
