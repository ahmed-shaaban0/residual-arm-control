"""Draw the figures and print the tables from results/classical.csv and learned.csv.

Each value is a mean over the 20 test motions, after averaging over training seeds.
The intervals are 95 % bootstrap intervals over the motions.
"""

import csv

import matplotlib
import numpy as np
from common import RESULTS, ROOT, write_csv

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STYLES = {
    "pd": ("PD with gravity compensation", "#eb6834", "s"),
    "computed_torque": ("Computed torque", "#2a78d6", "o"),
    "adaptive": ("Computed torque with load estimation", "#1baa7a", "^"),
}
LEARNED = {
    "residual": ("Residual network", "#4a3aa7", "o", "-"),
    "gated": ("Gated residual", "#eda100", "s", "--"),
    "online": ("Online last layer", "#e34948", "^", "-"),
}
PANELS = [0.0, 1.0, 3.0]  # kg


def bootstrap(values, samples=10000):
    """Mean and 95 % bootstrap interval. The fixed seed resamples the motions in pairs."""
    rng = np.random.default_rng(0)
    means = values[rng.integers(0, len(values), (samples, len(values)))].mean(axis=1)
    return values.mean(), *np.percentile(means, [2.5, 97.5])


def read(name):
    """Rows of the random test motions; the circle and figure eight are left out."""
    with (RESULTS / name).open() as file:
        return [r for r in csv.DictReader(file) if r["motion"].isdigit()]


def per_motion(rows, load, key="hand_rms_mm", **match):
    """One value per test motion, in the order of the motions."""
    values = {}
    for r in rows:
        if float(r["load_kg"]) == load and all(r[k] == str(v) for k, v in match.items()):
            values.setdefault(int(r["motion"]), []).append(float(r[key]))
    return np.array([np.mean(values[motion]) for motion in sorted(values)])


def style(axis, ticks):
    axis.set_yscale("log")
    axis.set_yticks(ticks, [f"{t:g}" for t in ticks])
    axis.minorticks_off()
    axis.grid(alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)


def classical(rows):
    loads = sorted({float(r["load_kg"]) for r in rows})
    figure, axis = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    print("| Controller | " + " | ".join(f"{load:g} kg" for load in loads) + " |")
    print("|---|" + "---|" * len(loads))
    for name, (label, color, marker) in STYLES.items():
        stats = [bootstrap(per_motion(rows, load, controller=name)) for load in loads]
        mean, low, high = np.array(stats).T
        axis.errorbar(
            loads,
            mean,
            yerr=[mean - low, high - mean],
            label=label,
            color=color,
            marker=marker,
            linewidth=2,
            markersize=6,
            capsize=3,
        )
        print(f"| {label} | " + " | ".join(f"{m:.2f}" for m in mean) + " |")

    style(axis, [0.3, 1, 3, 10, 30])
    axis.set_xlabel("Load at the hand (kg)")
    axis.set_ylabel("Hand position error, RMS (mm)")
    axis.set_title("Tracking error on 20 test motions", fontsize=11)
    axis.legend(frameon=False, fontsize=8)
    save(figure, "classical.png")


def learned(rows, classical_rows):
    seconds = sorted({int(r["seconds"]) for r in rows} - {0})
    figure, axes = plt.subplots(1, 3, figsize=(10, 4.0), dpi=200, sharey=True)
    for axis, load in zip(axes, PANELS, strict=True):
        for name, (label, color, marker, line) in LEARNED.items():
            stats = [bootstrap(per_motion(rows, load, controller=name, seconds=s)) for s in seconds]
            mean, low, high = np.array(stats).T
            axis.errorbar(
                seconds,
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
        untrained = per_motion(rows, load, controller="online_untrained").mean()
        axis.axhline(
            untrained, color="#e34948", linestyle=":", linewidth=1.8, label="Online, untrained"
        )
        for name in ["computed_torque", "adaptive"]:
            label, color, _ = STYLES[name]
            value = per_motion(classical_rows, load, controller=name).mean()
            axis.axhline(value, color=color, linestyle="-.", linewidth=1.5, label=label)
        style(axis, [0.1, 0.3, 1, 3, 10])
        axis.set_xscale("log")
        axis.set_xticks(seconds, [str(s) for s in seconds])
        axis.set_xlabel("Training motion (s)")
        title = f"{load:g} kg" + (" (the trained load)" if load == 1.0 else "")
        axis.set_title(title, fontsize=11)
    axes[0].set_ylabel("Hand position error, RMS (mm)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    save(figure, "learned.png", bottom=0.15)


def learned_table(rows):
    loads = sorted({float(r["load_kg"]) for r in rows})
    print("\n| Controller | Training | " + " | ".join(f"{load:g} kg" for load in loads) + " |")
    print("|---|---|" + "---|" * len(loads))
    for name, (label, *_) in LEARNED.items():
        for s in [20, 160]:
            means = [per_motion(rows, load, controller=name, seconds=s).mean() for load in loads]
            print(f"| {label} | {s} s | " + " | ".join(f"{m:.2f}" for m in means) + " |")
    means = [per_motion(rows, load, controller="online_untrained").mean() for load in loads]
    print("| Online, untrained features | none | " + " | ".join(f"{m:.2f}" for m in means) + " |")


def paired(rows, classical_rows):
    """Differences from load estimation, paired by test motion, with 95 % intervals."""
    table = []
    loads = sorted({float(r["load_kg"]) for r in rows})
    names = ["residual", "gated", "online", "online_untrained"]
    for name in names:
        for s in sorted({int(r["seconds"]) for r in rows if r["controller"] == name}):
            for load in loads:
                ours = per_motion(rows, load, controller=name, seconds=s)
                base = per_motion(classical_rows, load, controller="adaptive")
                mean, low, high = bootstrap(ours - base)
                table.append(
                    {
                        "controller": name,
                        "seconds": s,
                        "load_kg": load,
                        "hand_rms_mm": round(float(ours.mean()), 4),
                        "minus_estimation_mm": round(float(mean), 4),
                        "low": round(float(low), 4),
                        "high": round(float(high), 4),
                    }
                )
    write_csv(RESULTS / "learned_summary.csv", table)


def save(figure, name, bottom=0.0):
    figure.tight_layout(rect=(0, bottom, 1, 1))
    path = ROOT / "docs" / "figures" / name
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path)


def main():
    classical_rows, learned_rows = read("classical.csv"), read("learned.csv")
    classical(classical_rows)
    learned(learned_rows, classical_rows)
    learned_table(learned_rows)
    paired(learned_rows, classical_rows)


if __name__ == "__main__":
    main()
