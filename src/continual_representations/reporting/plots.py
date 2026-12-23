import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..storage import write


def plots(out, c, meta, tables, scope):
    names = []
    snaps = meta["snapshots"]
    ids = [s["id"] for s in snaps]
    timed = snaps[0]["step"] is not None
    xs = [s["step"] if timed else i for i, s in enumerate(snaps)]
    ticks = xs if timed else ids
    ends = {
        i: s["phase_id"] or s["completed_task"] for i, s in enumerate(snaps) if s["completed_task"]
    }
    last = meta["plan"][-1]

    def at_site(r):
        return r["site"] == last["site"] and r["pooling"] == last["reducer"]

    def panels(name, title, rows, render):
        if not rows:
            return
        tasks = list(dict.fromkeys(r["task"] for r in rows))
        cols = min(2, len(tasks))
        n = (len(tasks) + cols - 1) // cols
        fig, axes = plt.subplots(
            n, cols, figsize=(6.6 * cols, 4.4 * n), squeeze=False, layout="constrained"
        )
        fig.suptitle(title + " · " + scope, weight="bold")
        for j, ax in enumerate(axes.flat):
            if j >= len(tasks):
                ax.remove()
                continue
            task = tasks[j]
            ax.set_title(task, pad=20)
            if name != "drift":
                ax.set_xlabel("Optimiser step" if timed else "Snapshot")
                ax.set_xticks(xs, ticks, rotation=30 if not timed else 0)
                for i, label in ends.items():
                    ax.axvline(xs[i], ls="--", color="#a84355", lw=1)
                    ax.text(
                        xs[i],
                        1.01,
                        label + " end",
                        transform=ax.get_xaxis_transform(),
                        ha="right",
                        size=8,
                    )
            render(ax, [r for r in rows if r["task"] == task])
        for fmt in ("png", "svg"):
            write(
                out / "figures" / f"{name}.{fmt}",
                lambda f: fig.savefig(f, format=fmt, dpi=145),
                True,
            )
        plt.close(fig)
        names.append(name)

    def lines(ax, rows):
        series = {}
        for r in rows:
            key = r.get("metric", r["condition"])
            if key == "probe_fixed":
                key += " @ " + r["reference_checkpoint"]
            series.setdefault(key, {})[r["checkpoint"]] = float(
                r.get("accuracy_pct", r.get("value")) or "nan"
            )
        for label, points in series.items():
            ax.plot(xs, [points.get(k, np.nan) for k in ids], ".-", label=label)
        ax.set(ylabel="Accuracy (%)", ylim=(-2, 102))
        ax.legend(fontsize=8)

    behaviour = tables.get("behaviour", [])
    panels("accuracy", "Closed-set accuracy", behaviour, lines)
    probes = [r for r in tables.get("probes", []) if at_site(r) and r["condition"] == "clean"]
    panels("probes", f"Clean probes at {last['site']} / {last['reducer']}", probes, lines)
    for metric in ("linear_cka", "rsa"):
        rows = [
            r
            for r in tables.get("comparisons", [])
            if r["metric"] == metric and r["condition"] == "clean"
        ]
        if not rows:
            continue
        ref = rows[0]["reference"]

        def heat(ax, data):
            by_site = {}
            for r in data:
                label = r["site"] + " " + r["pooling"]
                if ref == "task_end":
                    label += " vs " + r["reference_checkpoint"]
                by_site.setdefault(label, {})[r["checkpoint"]] = float(r["value"] or "nan")
            grid = [[points.get(k, np.nan) for k in ids] for points in by_site.values()]
            ax.set_facecolor("#ddd")
            im = ax.pcolormesh(
                xs,
                np.arange(len(grid)),
                grid,
                shading="nearest",
                vmin=0 if metric == "linear_cka" else -1,
                vmax=1,
                cmap="viridis",
            )
            ax.set_yticks(range(len(grid)), list(by_site), fontsize=8)
            ax.invert_yaxis()
            ax.figure.colorbar(im, ax=ax)

        panels(
            "cka" if metric == "linear_cka" else metric,
            f"Clean {metric} vs {ref}",
            [r for r in rows if r["reference"] == ref],
            heat,
        )

    def drift(ax, rows):
        task = rows[0]["task"]
        d = {
            r["checkpoint"]: float(r["displacement"])
            for r in tables["trajectories"]
            if at_site(r) and r["task"] == task and r["condition"] == "clean"
        }
        for cond in dict.fromkeys(r["condition"] for r in rows):
            gaps = {r["checkpoint"]: float(r["gap_pp"]) for r in rows if r["condition"] == cond}
            ax.plot([d[k] for k in ids], [gaps[k] for k in ids], ".-", label=cond)
            for i in {0, *ends}:
                ax.annotate(
                    str(ticks[i]),
                    (d[ids[i]], gaps[ids[i]]),
                    xytext=(2, 4),
                    textcoords="offset points",
                    fontsize=8,
                )
        ax.set(xlabel="Frobenius displacement from initial", ylabel="Clean − altered accuracy (pp)")
        ax.legend()

    panels(
        "drift",
        f"Robustness at {last['site']} / {last['reducer']}",
        [r for r in behaviour if r["condition"] != "clean"],
        drift,
    )
    return names
