import json
import random

import numpy as np
import torch

from ..contracts import Checkpoint
from ..storage import read, save, sha, write


def checkpoints(root):
    result = []
    for p in sorted((root / "checkpoints").glob("*/checkpoint.json")):
        meta = read(p)
        cp = Checkpoint(**meta["record"])
        if (
            cp.checkpoint_id != p.parent.name
            or cp.weights_hash != sha(p.parent / "weights.pt")
            or meta["state"] != sha(p.parent / "state.pt")
            or meta["identity"] != read(root / "run.json")["config_hash"]
        ):
            raise ValueError(f"corrupt checkpoint {p}")
        result.append(cp)
    return sorted(result, key=lambda cp: cp.global_step)


def snapshot(root, model, opt, history, task, step, end):
    cid = f"step-{len(history):08}"
    p = root / "checkpoints" / cid
    model.save_state(p)
    cp = Checkpoint(
        cid,
        len(history),
        task,
        step,
        "end" if end else ("intermediate" if step else "initial"),
        sha(p / "weights.pt"),
    )
    state = dict(
        optimizer=opt.state_dict(),
        history=history,
        rng=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else [],
        python=random.getstate(),
        numpy=json.dumps(np.random.get_state(), default=lambda a: a.tolist()),
    )
    write(p / "state.pt", lambda f: torch.save(state, f), True)
    meta = read(root / "run.json")
    save(
        p / "checkpoint.json",
        dict(
            record=vars(cp),
            identity=meta["config_hash"],
            revision=meta["revision"],
            state=sha(p / "state.pt"),
        ),
    )


def restore(p, model, opt):
    model.load_state(p)
    state = torch.load(p / "state.pt", weights_only=True, map_location="cpu")
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    random.setstate(state["python"])
    np.random.set_state(tuple(json.loads(state["numpy"])))
    return state["history"]
