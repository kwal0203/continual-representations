import shutil
from pathlib import Path

from ..contracts import Sample
from ..storage import records, sha


def generate(root, c, seed):
    path = Path(c["path"])
    for row in records(path):
        if set(row) - set("id group_id split task image text label metadata sha256".split()):
            raise ValueError("unknown JSONL field")
        image = checksum = None
        if row.get("image"):
            src = (path.parent / row["image"]).resolve()
            if Path(row["image"]).is_absolute() or not src.is_relative_to(path.parent):
                raise ValueError("image must be local and relative")
            checksum = sha(src)
            if row.get("sha256", checksum) != checksum:
                raise ValueError("image hash mismatch")
            image = f"data/{checksum}.img"
            if not (root / image).exists():
                shutil.copyfile(src, root / image)
        yield Sample(
            row["id"],
            row["group_id"],
            row["task"],
            row["split"],
            image,
            row.get("text", ""),
            row.get("label"),
            checksum,
            row.get("metadata"),
        )
