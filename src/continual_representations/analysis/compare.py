import json

import numpy as np

from ..contracts import FeatureKey, Sample
from ..metrics.probes import fit
from ..metrics.registry import METRICS, Matrix, evaluate, select
from ..storage import fingerprint, load, read, save, sha, table
from .behaviour import behaviour
from .trajectories import trajectory


def applicable(requested, task, train, test, boundaries, conditions, refs):
    names = select(requested)
    selected = {"pair": [], "single": [], "supervised": []}
    skips = []
    for name in names:
        spec = METRICS[name][1]
        reason = ""
        if spec["requires_labels"] and (
            not train
            or test[0].label is None
            or not {s.label for s in test} <= {s.label for s in train}
        ):
            reason = "need labelled eval and probe-fit coverage"
        elif spec["requires_boundary"] and task not in boundaries:
            reason = "missing task-end annotation"
        elif (
            spec["kind"] == "pair"
            and len(conditions) == 1
            and (len(boundaries) < 2 or refs == ["task_end"] and task not in boundaries[:-1])
        ):
            reason = "no distinct reference available"
        if reason:
            if requested != "all":
                raise ValueError(f"{task}/{name}: {reason}")
            skips.append(f"{task}/{name} — {reason}")
        else:
            selected[spec["kind"]].append(name)
    return selected, skips


def references(i, ends, refs, cond):
    for ref in refs:
        candidates = {"initial": [0], "previous": [i - 1], "task_end": ends}[ref]
        for j in candidates:
            if 0 <= j < i:
                yield ref, j, cond
    if cond != "clean":
        yield "condition", i, "clean"


def cached_groups(root, meta, task):
    """Read observation identity and supervision from the first clean feature sidecars."""
    first = meta["plan"][0]
    groups = {}
    for split in ("eval", "probe_fit"):
        key = FeatureKey(
            meta["snapshots"][0]["id"], task, split, "clean", first["site"], first["reducer"]
        )
        folder = root / "features" / key.path()
        groups[split] = []
        if split == "probe_fit" and not folder.exists():
            continue
        provenance = read(folder / "meta.json")["provenance"]
        for sid, gid, label in zip(
            read(folder / "ids.json"), provenance["groups"], provenance["labels"], strict=True
        ):
            groups[split].append(Sample(sid, gid, task, split, label=label))
        groups[split].sort(key=lambda s: s.sample_id)
    return groups


def validate_metrics(c, rows, boundaries):
    for task in (t["id"] for t in c["tasks"]):
        train = [s for s in rows if s.task_id == task and s.split == "probe_fit"]
        test = [s for s in rows if s.task_id == task and s.split == "eval"]
        applicable(
            c["analysis"]["metrics"],
            task,
            train,
            test,
            boundaries,
            c["data"]["conditions"],
            c["analysis"]["references"],
        )


def analyse(root, out, c, meta, cps, metrics):
    a = c["analysis"]
    requested = metrics or a["metrics"]
    names = select(requested)
    options = dict(a, metrics=names, automatic=requested == "all")
    identity = fingerprint([meta["identity"], options])
    if (out / "analysis.json").exists() and read(out / "analysis.json")["identity"] != identity:
        raise ValueError("choose a new --analysis-id for different metrics")
    tables = {k: [] for k in ["comparisons", "spectrum", "probes", "trajectories", "behaviour"]}
    scope = "pipeline validation only" if meta["fixture"] else c["model"]["adapter"]
    base = dict(run_id=meta["run_id"], analysis_id=out.name, scope=scope)
    conditions = c["data"]["conditions"]
    skips = []
    samples_used = {}
    for definition in c["tasks"]:
        task = definition["id"]
        groups = cached_groups(root, meta, task)
        test, train = groups["eval"], groups["probe_fit"]
        selected, reasons = applicable(
            requested,
            task,
            train,
            test,
            [s.completed_task for s in cps],
            conditions,
            a["references"],
        )
        skips.extend(reasons)
        if (root / "predictions" / cps[0].id / task / "clean.jsonl").is_file() and test[
            0
        ].label is not None:
            tables["behaviour"].extend(dict(base, **r) for r in behaviour(root, c, cps, task, test))
        else:
            skips.append(f"{task} accuracy — no labelled scores")
        labels = np.array([s.label for s in test])
        y = np.array([s.label for s in train])
        idx = np.arange(len(test))
        if len(idx) > a["max_pairwise_rows"]:
            idx = np.sort(
                np.random.default_rng(c["seed"]).choice(idx, a["max_pairwise_rows"], replace=False)
            )
            samples_used[task] = [test[i].sample_id for i in idx]
        ends = [i for i, p in enumerate(cps) if p.completed_task == task]
        for selection in meta["plan"]:
            site, rule = selection["site"], selection["reducer"]

            def matrix(i, cond, split="eval"):
                key = FeatureKey(cps[i].id, task, split, cond, site, rule)
                return load(root / "features", key, meta["identity"]).aligned(
                    [s.sample_id for s in groups[split]]
                )

            classifiers = {}
            if selected["supervised"]:
                for i in range(len(cps)):
                    data = matrix(i, "clean", "probe_fit")
                    for centroid in {
                        METRICS[name][1]["centroid"] for name in selected["supervised"]
                    }:
                        classifiers[i, centroid] = fit(data, y, c["seed"], centroid)
            for cond in sorted(conditions, key=lambda name: name != "clean"):
                context = dict(
                    base, task=task, site=site, pooling=rule, condition=cond, split="eval"
                )
                matrices = [Matrix(matrix(i, cond)) for i in range(len(cps))]
                pairs = (
                    matrices if len(idx) == len(test) else [Matrix(m.raw[idx]) for m in matrices]
                )
                if cond == "clean":
                    clean = pairs
                for i, tr in enumerate(
                    trajectory(
                        [p.position for p in cps],
                        [m.raw for m in matrices],
                        cps[0].step is not None,
                    )
                ):
                    tables["trajectories"].append(dict(context, checkpoint=cps[i].id, **tr))
                for i, (cp, m) in enumerate(zip(cps, matrices)):
                    current = dict(context, checkpoint=cp.id, step=cp.step)

                    def emit(dest, name, x, z=None, ref="", j=None, rc=""):
                        result = evaluate(name, x, z, **a)
                        tables[dest].append(
                            dict(
                                current,
                                reference=ref,
                                reference_checkpoint=cps[j].id if j is not None else "",
                                reference_step=cps[j].step if j is not None else "",
                                reference_condition=rc,
                                metric=name,
                                units=METRICS[name][1]["units"],
                                value=result.value,
                                status=result.status,
                                reason=result.reason,
                                n=result.n,
                                options=json.dumps(result.options),
                            )
                        )

                    for name in selected["single"]:
                        emit("spectrum", name, m)
                    for name in selected["supervised"]:
                        for j in ends if METRICS[name][1]["requires_boundary"] else [i]:
                            if j <= i:
                                emit(
                                    "probes",
                                    name,
                                    m,
                                    (classifiers[j, METRICS[name][1]["centroid"]], labels),
                                    "fit",
                                    j,
                                    "clean",
                                )
                    for ref, j, rc in references(i, ends, a["references"], cond):
                        for name in selected["pair"]:
                            emit(
                                "comparisons",
                                name,
                                clean[j] if ref == "condition" else pairs[j],
                                pairs[i],
                                ref,
                                j,
                                rc,
                            )
    hashes = {}
    for name, results in tables.items():
        if results:
            p = out / (name + ".csv")
            table(p, results)
            hashes[p.name] = sha(p)
    save(
        out / "analysis.json",
        dict(
            base,
            identity=identity,
            cache_identity=meta["identity"],
            metrics={n: METRICS[n][1] for n in names},
            options=options,
            subsample=samples_used,
            hashes=hashes,
            skips=skips,
        ),
    )
