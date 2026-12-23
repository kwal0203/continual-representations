import numpy as np
import torch

from ..storage import lines
from .checkpoints import checkpoints, restore, snapshot


def train(root, c, model, rows):
    t = c["training"]
    from ..data.conditions import prompt
    from ..tasks.base import definitions

    tasks = definitions(c)
    phases = t["phases"]

    def optimizer():
        return torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=t["learning_rate"]
        )

    opt = optimizer()
    saved = checkpoints(root)
    history = []
    if saved:
        history = restore(root / "checkpoints" / saved[-1].checkpoint_id, model, opt)
    else:
        snapshot(root, model, opt, history, phases[0]["task"], 0, False)
    model.train()
    steps = t["steps_per_task"]
    for i, phase in enumerate(phases):
        task = phase["task"]
        samples = [r for r in rows if r.task_id == task and r.split == "train"]
        for step in range(1, steps + 1):
            g = i * steps + step
            if g <= len(history):
                continue
            if step == 1 and t["reset_optimizer_per_task"]:
                opt = optimizer()
            opt.zero_grad(set_to_none=True)
            total = 0.0
            rng = np.random.default_rng([c["seed"], g])
            for _ in range(t["accumulation"]):
                group = [samples[j] for j in rng.integers(len(samples), size=t["batch_size"])]
                batch = model.prepare(
                    [prompt(root, s, "clean", c["data"], tasks[task]) for s in group],
                    [s.label for s in group],
                )
                loss = model.training_loss(batch) / t["accumulation"]
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite loss")
                loss.backward()
                total += loss.item()
            if not any(
                p.grad is not None and p.grad.abs().max() > 0
                for p in model.parameters()
                if p.requires_grad
            ):
                raise ValueError("no gradient")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            history.append(dict(global_step=g, task_id=task, task_step=step, loss=total))
            if step % t["save_every_steps"] == 0 or step == steps:
                snapshot(root, model, opt, history, task, step, step == steps)
    lines(root / "train/history.jsonl", history)
