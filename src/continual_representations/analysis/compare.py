import json

import numpy as np

from ..contracts import FeatureKey
from ..extraction.pooling import rules
from ..metrics.probes import fit
from ..metrics.registry import METRICS, Matrix, evaluate, select
from ..storage import load, save, sha, table, write
from .behaviour import behaviour
from .trajectories import trajectory


def analyse(root, out, c, meta, rows, cps, metrics):
    a = c["analysis"]
    names = select(metrics or a["metrics"])

    def kind(k):
        return [n for n in names if METRICS[n][1]["kind"] == k]

    tables = {k: [] for k in ["comparisons", "spectrum", "probes", "trajectories", "behaviour"]}
    base = dict(
        run_id=meta["run_id"],
        analysis_id=out.name,
        scope="pipeline validation only" if meta["fixture"] else "SmolVLM",
    )
    steps = [cp.global_step for cp in cps]
    samples_used = {}
    for task in c["data"]["tasks"]:
        end = next(i for i, p in enumerate(cps) if p.phase == "end" and p.task_id == task)

        def group(split):
            return sorted(
                [s for s in rows if s.task_id == task and s.split == split],
                key=lambda s: s.sample_id,
            )

        test, train = group("eval"), group("probe_fit")
        tables["behaviour"].extend(dict(base, **r) for r in behaviour(root, c, cps, task, test))
        labels = np.array([s.label for s in test])
        y = np.array([s.label for s in train])
        idx = np.arange(len(test))
        if len(idx) > a["max_pairwise_rows"]:
            idx = np.sort(
                np.random.default_rng(c["seed"]).choice(idx, a["max_pairwise_rows"], replace=False)
            )
            samples_used[task] = [test[i].sample_id for i in idx]
        for site in c["capture"]["sites"]:
            for rule in rules(site, c["capture"]):

                def matrix(i, cond, split="eval"):
                    key = FeatureKey(cps[i].checkpoint_id, task, split, cond, site, rule)
                    return load(root / "features", key, meta["identity"]).aligned(
                        [s.sample_id for s in (train if split == "probe_fit" else test)]
                    )

                classifiers = {}
                if kind("supervised"):
                    for i in range(len(cps)):
                        data = matrix(i, "clean", "probe_fit")
                        for centroid in {name == "nearest_centroid" for name in kind("supervised")}:
                            classifiers[i, centroid] = fit(data, y, c["seed"], centroid)
                for cond in sorted(c["data"]["conditions"], key=lambda s: s != "clean"):
                    context = dict(
                        base, task=task, site=site, pooling=rule, condition=cond, split="eval"
                    )
                    matrices = [Matrix(matrix(i, cond)) for i in range(len(cps))]
                    pairs = (
                        matrices
                        if len(idx) == len(test)
                        else [Matrix(m.raw[idx]) for m in matrices]
                    )
                    if cond == "clean":
                        clean = pairs
                    for i, tr in enumerate(trajectory(steps, [m.raw for m in matrices])):
                        tables["trajectories"].append(
                            dict(context, checkpoint=cps[i].checkpoint_id, **tr)
                        )
                    for i, (cp, m) in enumerate(zip(cps, matrices)):
                        current = dict(context, checkpoint=cp.checkpoint_id, step=cp.global_step)

                        def emit(dest, name, x, z=None, ref="", j=None, rc=""):
                            result = evaluate(name, x, z, **a)
                            tables[dest].append(
                                dict(
                                    current,
                                    reference=ref,
                                    reference_checkpoint=cps[j].checkpoint_id
                                    if j is not None
                                    else "",
                                    reference_step=steps[j] if j is not None else "",
                                    reference_condition=rc,
                                    metric=name,
                                    value=result.value,
                                    status=result.status,
                                    reason=result.reason,
                                    n=result.n,
                                    options=json.dumps(result.options),
                                )
                            )

                        for name in kind("single"):
                            emit("spectrum", name, m)
                        for name in kind("supervised"):
                            if name == "probe_fixed" and i < end:
                                continue
                            j = end if name == "probe_fixed" else i
                            emit(
                                "probes",
                                name,
                                m,
                                (classifiers[j, name == "nearest_centroid"], labels),
                                "fit",
                                j,
                                "clean",
                            )
                        refs = {"initial": 0, "previous": i - 1, "task_end": end}
                        for ref in a["references"]:
                            j = refs[ref]
                            if 0 <= j <= i:
                                for name in kind("pair"):
                                    emit("comparisons", name, pairs[j], pairs[i], ref, j, cond)
                        if cond != "clean":
                            for name in kind("pair"):
                                emit(
                                    "comparisons", name, clean[i], pairs[i], "condition", i, "clean"
                                )
    hashes = {}
    for name, results in tables.items():
        p = out / (name + ".csv")
        if results:
            table(p, results)
        else:
            write(
                p,
                lambda f: f.write(
                    "run_id,analysis_id,scope,task,site,pooling,condition,split,checkpoint,step,reference,reference_checkpoint,reference_step,reference_condition,metric,value,status,reason,n,options\n"
                ),
            )
        hashes[p.name] = sha(p)
    save(
        out / "analysis.json",
        dict(
            base,
            identity=meta["identity"],
            metrics={n: METRICS[n][1] for n in names},
            options=dict(a, metrics=names),
            subsample=samples_used,
            hashes=hashes,
        ),
    )
