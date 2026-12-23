from pathlib import Path

import pytest
import torch
import yaml

from continual_representations.config import resolve, seed
from continual_representations.data.manifest import prepare
from continual_representations.extraction.capture import capture
from continual_representations.models.base import build
from continual_representations.pipeline import execute


@pytest.mark.integration
def test_real(tmp_path):
    pytest.importorskip("peft")
    c = resolve(Path("configs/v2/smolvlm-cpu.yaml"))
    if not Path(c["model"]["local_path"], "model.safetensors").exists():
        pytest.skip("place the pinned SmolVLM snapshot in weights/smol")
    c["data"]["conditions"] = ["clean"]
    c["data"]["samples_per_task"]["eval"] = 2
    c["training"]["batch_size"] = 2
    seed(17)
    root = tmp_path / "data_test"
    root.mkdir()
    prepare(root, c)
    from continual_representations.contracts import Sample
    from continual_representations.storage import records

    samples = [Sample(**r) for r in records(root / "data/samples.jsonl")[:4:2]]
    model = build(root, c)
    from continual_representations.contracts import Selection
    from continual_representations.data.conditions import prompt
    from continual_representations.tasks.base import definitions

    task = definitions(c)["colour"]
    prompts = [prompt(root, s, "clean", c["data"], task) for s in samples]
    b = model.prepare(prompts, [s.label for s in samples])
    assert (b.labels != -100).sum() >= 2 and (b.labels[:, :-2] == -100).all()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0001)
    frozen = next(model.core.vision_model.parameters())
    before = frozen.detach().clone()
    loss = model.training_loss(b)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(
        "lora_" in k and p.grad is not None and p.grad.abs().max() > 0
        for k, p in model.named_parameters()
    )
    opt.step()
    assert torch.equal(before, frozen) and frozen.grad is None
    model.save_state(root)

    @torch.inference_mode()
    def score(model):
        batch = model.prepare(prompts)
        assert not (batch.masks["visual_mean"] & batch.masks["text_mean"]).any()
        x = capture(model, batch, [Selection(**p) for p in c["capture"]], 2)
        assert (x["vision", "mean"][0] != x["vision", "mean"][1]).any()
        return model.score_candidates(batch, task)

    scores = score(model)
    del opt, loss, model
    model = build(root, c)
    model.load_state(root)
    torch.testing.assert_close(scores, score(model))
    del model
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(c))
    execute("run", tmp_path / "real", path)
    assert (tmp_path / "real/analyses/full/report.md").exists()
