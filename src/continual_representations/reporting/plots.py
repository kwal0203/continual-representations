import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..storage import write


def plots(out, c, meta, tables, scope):
    tasks = c["data"]["tasks"]
    conditions = c["data"]["conditions"]
    steps = [p["global_step"] for p in meta["checkpoints"]]
    ends = [p["global_step"] for p in meta["checkpoints"] if p["phase"] == "end"]
    last = c["capture"]["sites"][-1]
    rule = "text_mean" if last.startswith("decoder") else "mean"
    names = []

    def figure(title):
        fig, axs = plt.subplots(1, len(tasks), figsize=(12, 4.5), layout="constrained")
        fig.suptitle(title + "  ·  " + scope, weight="bold")
        for ax, task in zip(axs, tasks):
            ax.set_title(task.capitalize(), pad=20)
            ax.set_xlabel("Optimiser step")
            ax.set_xticks(steps)
            for end, t in zip(ends, tasks):
                ax.axvline(end, ls="--", color="#ac5363", lw=1)
                ax.text(
                    end, 1.01, t + " end", transform=ax.get_xaxis_transform(), ha="right", size=8
                )
        return fig, axs

    def finish(fig, name):
        for fmt in ["png", "svg"]:
            write(
                out / "figures" / f"{name}.{fmt}",
                lambda f, fmt=fmt: fig.savefig(f, format=fmt, dpi=145),
                True,
            )
        names.append(name)
        plt.close(fig)

    fig, axs = figure("Closed-set accuracy")
    for ax, task in zip(axs, tasks):
        for cond in conditions:
            rows = [r for r in tables["behaviour"] if r["task"] == task and r["condition"] == cond]
            ax.plot(steps, [float(r["accuracy_pct"]) for r in rows], ".-", label=cond)
        ax.set(ylabel="Accuracy (%)", ylim=(-2, 102))
        ax.legend(fontsize=8)
    finish(fig, "accuracy")
    rows = [
        r
        for r in tables["comparisons"]
        if r["metric"] == "linear_cka"
        and r["condition"] == "clean"
        and r["reference"] != "condition"
    ]
    if rows:
        ref = rows[0]["reference"]
        fig, axs = figure("Clean linear CKA vs " + ref)
        for ax, task in zip(axs, tasks):
            data = {
                (r["site"] + " " + r["pooling"], int(r["step"])): float(r["value"] or "nan")
                for r in rows
                if r["task"] == task and r["reference"] == ref
            }
            sites = list(dict.fromkeys(k[0] for k in data))
            grid = [[data.get((s, t), np.nan) for t in steps] for s in sites]
            ax.set_facecolor("#ddd")
            im = ax.pcolormesh(
                steps,
                np.arange(len(sites)),
                grid,
                shading="nearest",
                vmin=0,
                vmax=1,
                cmap="viridis",
            )
            ax.set_yticks(range(len(sites)), sites, fontsize=8)
            ax.invert_yaxis()
        fig.colorbar(im, ax=axs, label="CKA")
        finish(fig, "cka")
    if tables["probes"]:
        fig, axs = figure(f"Clean probes at {last} {rule}")
        for ax, task in zip(axs, tasks):
            for metric in dict.fromkeys(r["metric"] for r in tables["probes"]):
                data = {
                    int(r["step"]): float(r["value"] or "nan")
                    for r in tables["probes"]
                    if r["task"] == task
                    and r["site"] == last
                    and r["pooling"] == rule
                    and r["metric"] == metric
                    and r["condition"] == "clean"
                }
                ax.plot(steps, [data.get(t, np.nan) for t in steps], ".-", label=metric)
            ax.set(ylabel="Accuracy (%)", ylim=(-2, 102))
            ax.legend(fontsize=8)
        finish(fig, "probes")
    if len(conditions) > 1:
        fig, axs = figure(f"Clean displacement and robustness at {last} {rule}")
        for ax, task in zip(axs, tasks):
            ax.clear()
            ax.set(
                title=task.capitalize(),
                xlabel="Frobenius displacement from step 0",
                ylabel="Clean − altered accuracy (pp)",
            )
            drift = [
                float(r["displacement"])
                for r in tables["trajectories"]
                if r["task"] == task
                and r["site"] == last
                and r["pooling"] == rule
                and r["condition"] == "clean"
            ]
            for cond in conditions:
                if cond == "clean":
                    continue
                gaps = [
                    float(r["gap_pp"])
                    for r in tables["behaviour"]
                    if r["task"] == task and r["condition"] == cond
                ]
                ax.plot(drift, gaps, ".-", label=cond, alpha=0.8)
                for i, t in enumerate(steps):
                    if t in [0, *ends]:
                        ax.annotate(
                            str(t),
                            (drift[i], gaps[i]),
                            xytext=(2, 4),
                            textcoords="offset points",
                            fontsize=8,
                        )
            ax.legend(fontsize=8)
        finish(fig, "drift")
    return names
