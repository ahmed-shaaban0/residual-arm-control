"""Statistics, figures, tables and hypothesis checks from results/experiments.csv.

Each value is a mean over the 20 random test motions, after averaging over training
seeds. The intervals are 95 % bootstrap intervals over the motions; differences
between controllers are paired by motion. After a change the error is that of the
last 5 s. Writes results/summary.csv, results/hypotheses.csv and the figures of the README
and the report, and prints the tables of the README.
"""

import csv
from collections import defaultdict

import matplotlib
import numpy as np
from common import RESULTS, ROOT, write_csv
from experiments import CHANGES, SWITCH

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# name: (label, colour, marker, line)
STYLES = {
    "pd": ("PD with gravity compensation", "#8a8a8a", "v", "-"),
    "computed_torque": ("Computed torque", "#2a78d6", "o", "-."),
    "adaptive": ("Load estimation", "#1baa7a", "^", "-."),
    "observer": ("Disturbance observer", "#111111", "D", ":"),
    "residual": ("Residual network", "#4a3aa7", "o", "-"),
    "gated": ("Gated residual", "#eda100", "s", "--"),
    "online": ("Online last layer", "#e34948", "^", "-"),
    "online_untrained": ("Online, untrained features", "#e87ba4", "x", ":"),
}
FIXED = ["pd", "computed_torque", "adaptive", "observer"]
LEARNED = ["residual", "gated", "online"]
SECONDS = [5, 10, 20, 40, 80, 160]
CONDITIONS = {
    "load 0": "0 kg",
    "load 0.5": "0.5 kg",
    "load 1": "1 kg (trained)",
    "load 2": "2 kg",
    "load 3": "3 kg",
    "picked up": "2 kg picked up",
    "dropped": "2 kg dropped",
    "friction doubles": "friction doubles",
    "faster": "faster motion",
    "new region": "new region",
}


def bootstrap(values, samples=10000):
    """Mean and 95 % bootstrap interval. The fixed seed resamples the motions in pairs."""
    rng = np.random.default_rng(0)
    means = values[rng.integers(0, len(values), (samples, len(values)))].mean(axis=1)
    return (float(values.mean()), *map(float, np.percentile(means, [2.5, 97.5])))


class Results:
    """Values per test motion, averaged over training seeds."""

    def __init__(self, path):
        self.rows = defaultdict(list)
        with path.open() as file:
            for r in csv.DictReader(file):
                if r["motion"].isdigit():
                    size = int(r["seconds"] or 0)
                    self.rows[r["controller"], size, r["condition"]].append(r)

    def __call__(self, controller, seconds, condition, key=None):
        if key is None:
            key = "after_rms_mm" if condition in CHANGES else "hand_rms_mm"
        size = seconds if controller in LEARNED else 0
        values = defaultdict(list)
        for r in self.rows[controller, size, condition]:
            values[int(r["motion"])].append(float(r[key]))
        assert len(values) == 20, (controller, seconds, condition)
        return np.array([np.mean(values[motion]) for motion in sorted(values)])


def sizes_of(name):
    return SECONDS if name in LEARNED else [0]


def summary(results):
    """Every controller, data size and condition, with its difference from three baselines."""
    table = []
    conditions = [*CONDITIONS, "friction doubled"]
    conditions += [f"no friction {load}" for load in (0, 1, 2, 3)]
    for name in STYLES:
        for seconds in sizes_of(name):
            for condition in conditions:
                if condition.startswith("no friction") and name not in FIXED:
                    continue
                ours = results(name, seconds, condition)
                mean, low, high = bootstrap(ours)
                row = {
                    "controller": name,
                    "seconds": seconds if name in LEARNED else "",
                    "condition": condition,
                    "rms_mm": mean,
                    "low": low,
                    "high": high,
                }
                for base in ["computed_torque", "adaptive", "observer"]:
                    difference = bootstrap(ours - results(base, 0, condition))
                    for suffix, value in zip(["", "_low", "_high"], difference, strict=True):
                        row[f"minus_{base}{suffix}"] = value
                for key in ["hand_max_mm", "joint_rms_deg", "torque_rms_nm", "saturated"]:
                    row[key] = float(results(name, seconds, condition, key).mean())
                for key in ["mean_gate", "after_max_mm", "recovery_s"]:
                    has = (key == "mean_gate" and name == "gated") or (
                        key != "mean_gate" and condition in CHANGES
                    )
                    row[key] = float(results(name, seconds, condition, key).mean()) if has else ""
                table.append(
                    {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
                )
    write_csv(RESULTS / "summary.csv", table)


def verdict(low, high):
    return "lower" if high < 0 else "higher" if low > 0 else "no clear difference"


def hypotheses(results):
    """The checks fixed in docs/plan.md, one row per case."""
    table = []

    def add(name, seconds, condition, first, second, extra=""):
        a, b = results(first, seconds, condition), results(second, seconds, condition)
        mean, low, high = bootstrap(a - b)
        holds = {"H1": high < 0, "H2 harm": low > 0, "H3": high < 0}.get(name)
        if name == "H3" and condition != "friction doubles":
            holds = low <= 0  # "as good as" is enough for a changed load
        table.append(
            {
                "check": name,
                "seconds": seconds,
                "condition": condition,
                "first": first,
                "second": second,
                "first_mm": round(float(a.mean()), 4),
                "second_mm": round(float(b.mean()), 4),
                "difference_mm": round(mean, 4),
                "low": round(low, 4),
                "high": round(high, 4),
                "result": verdict(low, high),
                "share_removed": extra,
                "holds": "" if holds is None else "yes" if holds else "no",
            }
        )

    loads = ["load 0", "load 0.5", "load 1", "load 2", "load 3"]
    for seconds in [5, 10, 20]:
        for condition in loads:
            add("H1", seconds, condition, "residual", "computed_torque")
    for seconds in [20, 160]:
        for condition in ["load 0", "load 0.5", "load 2", "load 3"]:
            add("H2 harm", seconds, condition, "residual", "adaptive")
            plain, gated, base = (
                results(n, seconds, condition).mean() for n in ["residual", "gated", "adaptive"]
            )
            share = float((plain - gated) / (plain - base)) if plain > base else 0.0
            add("H2 gate", seconds, condition, "gated", "residual", round(share, 4))
            table[-1]["holds"] = "yes" if share > 0.5 else "no"
        for condition in [*loads, "picked up", "dropped", "friction doubles"]:
            add("H3", seconds, condition, "online", "adaptive")
    write_csv(RESULTS / "hypotheses.csv", table)


def readme_tables(results):
    """Rows are conditions; learned controllers at 20 s and, after a slash, at 160 s."""
    names = [n for n in STYLES if n != "pd"]
    print("| Condition | " + " | ".join(STYLES[n][0] for n in names) + " |")
    print("|---|" + "---|" * len(names))
    for condition, label in CONDITIONS.items():
        cells = []
        for name in names:
            cell = f"{results(name, 20, condition).mean():.2f}"
            if name in LEARNED:
                cell += f" / {results(name, 160, condition).mean():.2f}"
            cells.append(cell)
        print(f"| {label} | " + " | ".join(cells) + " |")


def decorate(axis, ticks):
    axis.set_yscale("log")
    axis.set_yticks(ticks, [f"{t:g}" for t in ticks])
    axis.minorticks_off()
    axis.grid(alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)


def main_figure(results, path, size):
    """Error against seconds of training motion, one panel per condition."""
    panels = ["load 1", "load 3", "friction doubles", "new region"]
    titles = ["1 kg (the trained load)", "3 kg", "Friction doubles", "New region, 1 kg"]
    figure, axes = plt.subplots(2, 2, figsize=size, dpi=200, sharex=True, sharey=True)
    for axis, condition, title in zip(axes.flat, panels, titles, strict=True):
        for name, (label, color, marker, line) in STYLES.items():
            if name in LEARNED:
                stats = [bootstrap(results(name, s, condition)) for s in SECONDS]
                mean, low, high = np.array(stats).T
                axis.errorbar(
                    SECONDS,
                    mean,
                    yerr=[mean - low, high - mean],
                    label=label,
                    color=color,
                    marker=marker,
                    linestyle=line,
                    linewidth=2,
                    markersize=5,
                    capsize=2,
                )
            elif name != "pd":
                value = results(name, 0, condition).mean()
                axis.axhline(value, color=color, linestyle=line, linewidth=1.6, label=label)
        decorate(axis, [0.1, 0.3, 1, 3, 10])
        axis.set_xscale("log")
        axis.set_xticks(SECONDS, [str(s) for s in SECONDS])
        axis.minorticks_off()
        axis.set_title(title, fontsize=11)
    for axis in axes[1]:
        axis.set_xlabel("Training motion (s)")
    for axis in axes[:, 0]:
        axis.set_ylabel("Hand error, RMS (mm)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    save(figure, path, bottom=0.13)


def change_figure(path, size):
    """Error over time around the three changes."""
    curves = defaultdict(list)
    with (RESULTS / "change_curves.csv").open() as file:
        for r in csv.DictReader(file):
            if r["seconds"] in ("", "20"):
                key = r["controller"], r["condition"]
                curves[key].append((float(r["time_s"]), float(r["error_mm"])))
    titles = ["2 kg picked up", "2 kg dropped", "Friction doubles"]
    figure, axes = plt.subplots(1, 3, figsize=size, dpi=200, sharey=True)
    for axis, condition, title in zip(axes, CHANGES, titles, strict=True):
        for name in ["computed_torque", "adaptive", "observer", "residual", "online"]:
            label, color, *_ = STYLES[name]
            time, error = np.array(curves[name, condition]).T
            keep = time >= 1.0  # the start from rest is left out
            axis.plot(time[keep], error[keep], color=color, linewidth=1.4, label=label)
        axis.axvline(SWITCH, color="#666666", linewidth=0.8, linestyle="--")
        decorate(axis, [0.1, 0.3, 1, 3, 10])
        axis.set_xlabel("Time (s)")
        axis.set_title(title, fontsize=11)
    axes[0].set_ylabel("Hand error, RMS over 0.1 s (mm)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
    save(figure, path, bottom=0.09)


def save(figure, path, bottom=0.0):
    figure.tight_layout(rect=(0, bottom, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def main():
    results = Results(RESULTS / "experiments.csv")
    summary(results)
    hypotheses(results)
    docs, paper = ROOT / "docs" / "figures", ROOT / "paper" / "figures"
    main_figure(results, docs / "main.png", (8.4, 7.0))
    change_figure(docs / "changes.png", (10, 3.8))
    # Smaller, so that the text stays readable in the report, across both columns.
    main_figure(results, paper / "main.png", (7.6, 5.6))
    change_figure(paper / "changes.png", (9.0, 3.0))
    readme_tables(results)


if __name__ == "__main__":
    main()
