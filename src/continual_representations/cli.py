import argparse
from pathlib import Path

from .pipeline import execute, modules


def main():
    p = argparse.ArgumentParser(prog="cr")
    commands = p.add_subparsers(dest="stage", required=True)
    listing = commands.add_parser("modules")
    listing.add_argument("--config", type=Path, required=True)
    listing.add_argument("--filter")
    listing.add_argument("--dry-run", action="store_true")
    for name in (
        "list",
        "validate",
        "inspect",
        "prepare",
        "run",
        "train",
        "import-checkpoints",
        "extract",
        "analyse",
        "report",
    ):
        sub = commands.add_parser(name)
        if name in ("prepare", "run", "inspect", "validate"):
            sub.add_argument("--config", type=Path, required=name != "run")
        if name not in ("inspect", "validate", "list"):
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
    if args.stage == "list":
        from . import registry
        from .metrics.registry import select

        for key in ("models", "datasets", "tasks", "conditions", "reducers", "strategies"):
            print(key, *getattr(registry, key))
        print("metrics", *select("all"))
        return
    try:
        if args.stage == "modules":
            return modules(args.config, args.filter, args.dry_run)
        execute(**vars(args))
    except Exception as e:
        hint = " Try a smaller batch or fewer sites." if "memory" in str(e).lower() else ""
        p.error(f"{type(e).__name__} {e}.{hint}")
    print(args.root, args.stage, "complete")
