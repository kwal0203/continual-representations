import numpy as np

from ..storage import records


def paired(clean, current, seed, reps):
    delta = 100 * (clean.astype(float) - current)
    rng = np.random.default_rng(seed)
    boot = [rng.choice(delta, len(delta)).mean() for _ in range(reps)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(
        gap_pp=delta.mean(),
        gap_low=lo,
        gap_high=hi,
        lost=int((delta > 0).sum()),
        gained=int((delta < 0).sum()),
    )


def behaviour(root, c, cps, task, samples):
    history = {cond: [] for cond in c["data"]["conditions"]}
    baseline = {}
    values_initial = {}
    for cp in cps:
        values = {}
        for cond in history:
            rows = sorted(
                records(root / "predictions" / cp.checkpoint_id / task / (cond + ".jsonl")),
                key=lambda r: r["sample_id"],
            )
            fields = ["sample_id", "scene_id", "task_id", "label"]
            if [[r[k] for k in fields] for r in rows] != [
                [vars(s)[k] for k in fields] for s in samples
            ]:
                raise ValueError("prediction ID, scene or label mismatch")
            values[cond] = (
                np.array([r["prediction"] == r["label"] for r in rows]),
                np.mean([r["margin"] for r in rows]),
            )
        for cond, (correct, margin) in values.items():
            acc = 100 * correct.mean()
            if cp.phase == "end" and cp.task_id == task:
                baseline[cond] = acc
            prior = history[cond]
            yield dict(
                task=task,
                checkpoint=cp.checkpoint_id,
                step=cp.global_step,
                condition=cond,
                n=len(correct),
                accuracy_pct=acc,
                margin=margin,
                change_pp=acc - values_initial[cond] if cp.global_step else 0,
                forgetting_pp=baseline.get(cond, acc) - acc if cond in baseline else None,
                best_prior_pp=max(prior) - acc if prior else None,
                **paired(
                    values["clean"][0], correct, c["seed"], c["analysis"]["bootstrap_replicates"]
                ),
            )
            if cp.phase == "end" and cond in baseline:
                prior.append(acc)
        if not cp.global_step:
            values_initial = {k: 100 * v[0].mean() for k, v in values.items()}
