import csv
from collections import Counter

from ..storage import read, sha, write
from .plots import plots


def report(root, out, c, meta):
    a = read(out / "analysis.json")
    if a["identity"] != meta["identity"]:
        raise ValueError("stale analysis")
    tables = {}
    for name, h in a["hashes"].items():
        p = out / name
        if sha(p) != h:
            raise ValueError(f"changed table {name}")
        with p.open() as f:
            tables[p.stem] = list(csv.DictReader(f))
    names = plots(out, c, meta, tables, a["scope"])
    method = (
        "task-restricted classifier logits"
        if meta["fixture"]
        else "mean teacher-forced answer token log probability"
    )
    counts = c["data"]["samples_per_task"]
    first = c["data"]["tasks"][0]
    first_end, final = [p["global_step"] for p in meta["checkpoints"] if p["phase"] == "end"]
    clean = {
        int(r["step"]): float(r["accuracy_pct"])
        for r in tables["behaviour"]
        if r["task"] == first and r["condition"] == "clean"
    }
    site = c["capture"]["sites"][-1]
    rule = "text_mean" if site.startswith("decoder") else "mean"
    endpoint = next(
        r
        for r in tables["trajectories"]
        if int(r["step"]) == final
        and r["task"] == first
        and r["condition"] == "clean"
        and r["site"] == site
        and r["pooling"] == rule
    )
    text = f"""# {root.name} / {out.name} — {a["scope"]}

How did closed-set accuracy, robustness and hidden representations change during sequential training?

The model chose between fixed candidates using {method}. Each task used {counts["train"]} training scenes, {counts["probe_fit"]} probe-fit scenes and {counts["eval"]} evaluation scenes. Source {c["data"]["source"]}, seed {c["seed"]}, revision {meta["revision"]}. Data SHA-256 `{meta["data_hash"]}`.

## Retention of the first task

Clean {first} accuracy was {clean[0]:.2f}% initially, {clean[first_end]:.2f}% at step {first_end} and {clean[final]:.2f}% after the second task. Signed forgetting was {clean[first_end] - clean[final]:+.2f} percentage points. Positive values indicate a decline.

At `{site}` ({rule}), clean {first} features travelled {float(endpoint["path"]):.4g} Frobenius units over training and finished {float(endpoint["displacement"]):.4g} units from their starting point. Magnitudes depend on feature scale and sample count.

## Initial and task-end scores

| Step | Task | Condition | Accuracy (%) | Clean gap (pp) | Paired 95% interval (pp) | Lost / gained |
|---:|---|---|---:|---:|---:|---:|
"""
    for r in tables["behaviour"]:
        if int(r["step"]) % c["training"]["steps_per_task"] == 0:
            text += f"| {r['step']} | {r['task']} | {r['condition']} | {float(r['accuracy_pct']):.2f} | {float(r['gap_pp']):.2f} | {float(r['gap_low']):.2f} to {float(r['gap_high']):.2f} | {r['lost']} / {r['gained']} |\n"
    captions = dict(
        accuracy="Dashed lines mark the last update on each task. Coincident curves can hide one another.",
        cka="Higher similarity means better preserved centred sample geometry. Grey marks unavailable comparisons.",
        probes="Fixed probes start at task end. A gap may reflect changed readout compatibility, with multiple possible causes.",
        drift="Points follow training order. Numbers mark initial and task-end steps. Displacement measures raw coordinate change.",
    )
    for name in names:
        text += f"\n![{name}](figures/{name}.png)\n\n{captions[name]} [SVG](figures/{name}.svg)\n"
    text += (
        "\n## Tables and limitations\n\n" + " · ".join(f"[{k}]({k}.csv)" for k in tables) + "\n\n"
    )
    skips = Counter(
        (r["metric"], r["reason"])
        for rows in tables.values()
        for r in rows
        if r.get("status") == "undefined"
    )
    text += (
        "".join(f"- {k} omitted {n} times due to {why}\n" for (k, why), n in skips.items())
        or "No undefined metric rows.\n"
    )
    text += f"""
Intervals measure example variability within this run. Synthetic transformations test specific sensitivities. These results cannot establish adversarial security, a causal mechanism or predictive early warning. Validate across unseen runs and task orders.

## Reproduce from the repository root

```bash
uv run {"--extra vlm " if not meta["fixture"] else ""}cr run --config {root}/config.resolved.yaml --out runs/reproduction
uv run cr analyse --run {root} --metrics {",".join(a["metrics"])} --analysis-id {out.name}
uv run cr report --run {root} --analysis-id {out.name}
```

## Resolved configuration

```yaml
{(root / "config.resolved.yaml").read_text()}```
"""
    write(out / "report.md", lambda f: f.write(text))
