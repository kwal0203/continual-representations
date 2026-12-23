import csv
from collections import Counter

from ..storage import read, sha, write
from .plots import plots


def report(root, out, c, meta):
    a = read(out / "analysis.json")
    if a["cache_identity"] != meta["identity"]:
        raise ValueError("stale analysis")
    tables = {}
    for name, h in a["hashes"].items():
        p = out / name
        if sha(p) != h:
            raise ValueError(f"changed table {name}")
        with p.open() as f:
            tables[p.stem] = list(csv.DictReader(f))
    names = plots(out, c, meta, tables, a["scope"])
    snaps = meta["snapshots"]
    text = [
        f"# {root.name} / {out.name} — {a['scope']}",
        meta["description"],
        f"Model `{c['model']['adapter']}` · Source `{c['data']['source']}` · Seed {c['seed']} · Data SHA-256 `{meta['data_hash']}`",
        "## Snapshot order",
        " → ".join(
            f"`{s['id']}`"
            + (f" (step {s['step']})" if s["step"] is not None else "")
            + (f" · end of {s['phase_id'] or s['completed_task']}" if s["completed_task"] else "")
            for s in snaps
        ),
    ]
    if snaps[0]["step"] is None:
        text.append(
            "No optimiser steps supplied. Snapshot order sets the time axis. Speed per update is unavailable."
        )
    if not any(s["completed_task"] for s in snaps):
        text.append("No annotated task ends. Forgetting and fixed probes are unavailable.")
    if "behaviour" in tables:
        text.extend(
            [
                "## Closed-set evaluation",
                f"Candidates ranked using `{meta['scoring']}`. Positive forgetting means lower accuracy since the latest end of that task. Gaps compare matched clean and shifted examples.",
                "| Snapshot | Task | Condition | N | Accuracy (%) | Forgetting (pp) | Gap (pp) | Paired 95% interval (pp) | Lost / gained |\n|---|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in tables["behaviour"]:
            if r["checkpoint"] not in {
                snaps[0]["id"],
                snaps[-1]["id"],
                *(s["id"] for s in snaps if s["completed_task"]),
            }:
                continue
            forgetting = f"{float(r['forgetting_pp']):+.2f}" if r["forgetting_pp"] else "—"
            text[-1] += (
                f"\n| {r['checkpoint']} | {r['task']} | {r['condition']} | {r['n']} | {float(r['accuracy_pct']):.2f} | {forgetting} | {float(r['gap_pp']):.2f} | {float(r['gap_low']):.2f} to {float(r['gap_high']):.2f} | {r['lost']} / {r['gained']} |"
            )
    comparisons = tables.get("comparisons", [])
    if comparisons:
        text.extend(
            [
                "## Clean comparisons at the final snapshot",
                "| Task | Site | Reducer | Reference | Target | Metric | N | Value |\n|---|---|---|---|---|---|---:|---:|",
            ]
        )
        seen = set()
        for r in comparisons:
            if (
                r["checkpoint"] != snaps[-1]["id"]
                or r["condition"] != "clean"
                or r["metric"] not in ("linear_cka", "rsa")
            ):
                continue
            value = f"{float(r['value']):.6g}" if r["value"] else "—"
            line = f"\n| {r['task']} | {r['site']} | {r['pooling']} | {r['reference_checkpoint']} | {r['checkpoint']} | {r['metric']} | {r['n']} | {value} |"
            if line not in seen:
                text[-1] += line
            seen.add(line)
        if not seen:
            del text[-2:]
    if "spectrum" in tables:
        text.extend(
            [
                "## Clean spectrum at the final snapshot",
                "| Task | Site | Reducer | Metric | N | Value |\n|---|---|---|---|---:|---:|",
            ]
        )
        for r in tables["spectrum"]:
            if r["checkpoint"] == snaps[-1]["id"] and r["condition"] == "clean":
                value = f"{float(r['value']):.6g}" if r["value"] else "—"
                text[-1] += (
                    f"\n| {r['task']} | {r['site']} | {r['pooling']} | {r['metric']} | {r['n']} | {value} |"
                )
    for name in names:
        text.append(f"![{name}](figures/{name}.png) [SVG](figures/{name}.svg)")
    text.extend(
        [
            "## Results and limitations",
            " · ".join(f"[{k}]({k}.csv)" for k in tables),
            "Grey cells mark missing or undefined comparisons. Self-comparisons are omitted. Shift tests describe sensitivity to specific transformations. Paired intervals measure example variability within one run. Readout changes do not establish mechanism or predict future forgetting.",
        ]
    )
    text.extend(a["skips"])
    skips = Counter(
        (r["metric"], r["reason"])
        for rows in tables.values()
        for r in rows
        if r.get("status") == "undefined"
    )
    text.extend(f"{k} undefined {n} times due to {why}" for (k, why), n in skips.items())
    text.extend(
        [
            "## Reproduce offline",
            f"```bash\ncr analyse --run {root} --metrics {','.join(a['metrics']) if a['options'].get('automatic') is False else 'all'} --analysis-id {out.name}\ncr report --run {root} --analysis-id {out.name}\n```",
            "## Resolved experiment",
            f"```yaml\n{(root / 'config.resolved.yaml').read_text()}```",
        ]
    )
    write(out / "report.md", lambda f: f.write("\n\n".join(text) + "\n"))
