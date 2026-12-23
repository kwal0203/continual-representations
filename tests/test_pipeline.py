import csv
import shutil
import subprocess

import pytest

from continual_representations.models import base
from continual_representations.pipeline import execute
from continual_representations.storage import read, tree, write


def test_pipeline(prepared, monkeypatch):
    root, c, _ = prepared
    execute("train", root)
    with pytest.raises(RuntimeError):
        write(root / "features/broken", lambda f: (_ for _ in ()).throw(RuntimeError()))
    assert not (root / "features/broken").exists()
    execute("run", root, resume=True)
    assert len(read(root / "run.json")["checkpoints"]) == 5
    out = root / "analyses/full"
    for name in ["accuracy", "cka", "probes", "drift"]:
        for ext in ["png", "svg"]:
            assert (out / "figures" / f"{name}.{ext}").stat().st_size > 100
    with (out / "comparisons.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert any(r["metric"] == "linear_cka" and float(r["value"]) > 0 for r in rows)
    assert all(r["status"] == "ok" or r["reason"] for r in rows)
    hashes = [tree(root / k) for k in ("features", "predictions")]
    meta = read(root / "run.json")
    del meta["cache_hash"]
    from continual_representations.storage import save

    save(root / "run.json", meta)
    subprocess.run(["cr", "extract", "--run", str(root)], check=True)
    assert hashes == [tree(root / k) for k in ("features", "predictions")]
    monkeypatch.setattr(base, "build", lambda *args: pytest.fail("model loaded"))
    shutil.rmtree(root / "checkpoints")
    execute("analyse", root, metrics=["linear_cka", "rsa"], analysis_id="geometry")
    execute("report", root, analysis_id="geometry")
    assert tree(root / "features") == hashes[0]
    assert "pipeline validation only" in (root / "analyses/geometry/report.md").read_text()
    next((root / "features").rglob("ids.json")).unlink()
    with pytest.raises(ValueError, match="cache"):
        execute("analyse", root)


def test_resume_checks(prepared):
    root, _, _ = prepared
    execute("train", root)
    with pytest.raises(FileExistsError):
        execute("run", root, root / "config.resolved.yaml")
    next((root / "checkpoints").glob("*/weights.pt")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed checkpoints"):
        execute("run", root, resume=True)
