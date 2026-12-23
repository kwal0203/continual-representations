from pathlib import Path

import yaml

from ..config import check, keys
from ..contracts import Snapshot, safe
from ..storage import fingerprint, read, save, sha


def contract(c):
    return dict(
        model={k: v for k, v in c["model"].items() if k != "local_path"},
        image_size=c["data"]["image_size"],
        tasks=c["tasks"],
    )


def validate(items, c):
    check(
        items and len({safe(s.id) for s in items}) == len(items),
        "missing or duplicate snapshot IDs",
    )
    check(
        all(type(s.order) is int and s.order >= 0 for s in items)
        and len({s.order for s in items}) == len(items),
        "invalid or duplicate snapshot order",
    )
    items.sort(key=lambda s: s.order)
    steps = [s.step for s in items]
    if any(t is not None for t in steps):
        check(
            all(type(t) is int and t >= 0 for t in steps) and steps == sorted(set(steps)),
            "require increasing steps for every snapshot or none",
        )
    phases = set()
    for s in items:
        check(s.format in ("pytorch", "safetensors"), "expected pytorch or safetensors")
        if s.completed_task is not None:
            check(s.completed_task in {t["id"] for t in c["tasks"]}, "invalid completed_task")
            phase = safe(s.phase_id or s.completed_task)
            check(phase not in phases, "duplicate phase, supply unique phase_id")
            phases.add(phase)
        elif s.phase_id:
            raise ValueError("phase_id requires completed_task")
    return items


def external(c):
    path = Path(c["checkpoints"]["manifest"])
    doc = yaml.safe_load(path.read_text())
    keys(doc, "schema_version snapshots", "contract description")
    check(doc["schema_version"] == 1, "invalid snapshot schema")
    if "contract" in doc:
        check(doc["contract"] == contract(c), "snapshot contract mismatch")
    elif c["model"].get("revision"):
        raise ValueError("pinned adapters require a manifest contract")
    items = []
    for row in doc["snapshots"]:
        keys(row, "id order format path", "step completed_task phase_id sha256")
        source = (path.parent / row["path"]).resolve()
        checksum = sha(source)
        check(row.get("sha256", checksum) == checksum, f"changed snapshot {source}")
        items.append(Snapshot(**dict(row, path=str(source), sha256=checksum)))
    return validate(items, c), doc.get("description", "External snapshots")


def native(root, c):
    from ..training.checkpoints import checkpoints

    result = []
    phases = c["training"]["phases"]
    for i, cp in enumerate(checkpoints(root)):
        end = cp.phase == "end"
        phase = phases[cp.global_step // c["training"]["steps_per_task"] - 1]["id"] if end else None
        result.append(
            Snapshot(
                cp.checkpoint_id,
                i,
                str((root / "checkpoints" / cp.checkpoint_id / "weights.pt").resolve()),
                "pytorch",
                cp.weights_hash,
                cp.global_step,
                cp.task_id if end else None,
                phase,
            )
        )
    return validate(result, c), "Sequential training"


def publish(root, c, meta, items, description):
    doc = dict(
        schema_version=1,
        contract=contract(c),
        description=description,
        snapshots=[vars(s) for s in items],
    )
    save(root / "snapshots.yaml", doc)
    meta["snapshots"] = doc["snapshots"]
    meta["description"] = description
    meta["manifest_hash"] = fingerprint(doc)


def verify(root, c, meta):
    doc = read(root / "snapshots.yaml")
    check(
        fingerprint(doc) == meta["manifest_hash"] and doc["snapshots"] == meta["snapshots"],
        "changed snapshot manifest",
    )
    if c["checkpoints"]["source"] == "external":
        items, _ = external(c)
        check([vars(s) for s in items] == doc["snapshots"], "changed external weights or order")
    else:
        items, _ = native(root, c)
        check([vars(s) for s in items] == doc["snapshots"], "changed checkpoints")
