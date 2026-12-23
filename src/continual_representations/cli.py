import argparse
from pathlib import Path

from .pipeline import execute


def main():
    p = argparse.ArgumentParser(prog="cr")
    commands = p.add_subparsers(dest="stage", required=True)
    for name in ("inspect", "prepare", "run", "train", "extract", "analyse", "report"):
        sub = commands.add_parser(name)
        if name in ("prepare", "run", "inspect"):
            sub.add_argument("--config", type=Path, required=name != "run")
        if name != "inspect":
            sub.add_argument(
                "--out" if name in ("run", "prepare") else "--run",
                dest="root",
                type=Path,
                required=True,
            )
        else:
            sub.set_defaults(root=Path("."))
        if name == "run":
            sub.add_argument("--resume", action="store_true")
        if name in ("analyse", "report"):
            sub.add_argument("--analysis-id", default="full")
        if name == "analyse":
            sub.add_argument("--metrics", type=lambda s: s.split(",") if s != "all" else s)
    args = p.parse_args()
    try:
        execute(**vars(args))
    except Exception as e:
        hint = " Try a smaller batch or fewer sites." if "memory" in str(e).lower() else ""
        p.error(f"{type(e).__name__} {e}.{hint}")
    print(args.root, args.stage, "complete")
