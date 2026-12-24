"""Draw the classical comparison and print its table from results/classical.csv."""

import csv

import matplotlib
import numpy as np
from common import RESULTS, ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STYLES = {
    "pd": ("PD with gravity compensation", "#eb6834", "s"),
    "computed_torque": ("Computed torque", "#2a78d6", "o"),
    "adaptive": ("Computed torque with load estimation", "#1baa7a", "^"),
}


def bootstrap(values, samples=10000):
    """Mean and 95 % bootstrap interval. The fixed seed resamples the motions in pairs."""
    rng = np.random.default_rng(0)
    means = values[rng.integers(0, len(values), (samples, len(values)))].mean(axis=1)
    return values.mean(), *np.percentile(means, [2.5, 97.5])


def main():
    with (RESULTS / "classical.csv").open() as file:
        rows = [r for r in csv.DictReader(file) if r["motion"].isdigit()]
    loads = sorted({float(r["load_kg"]) for r in rows})

    figure, axis = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    print("| Controller | " + " | ".join(f"{load:g} kg" for load in loads) + " |")
    print("|---|" + "---|" * len(loads))
    for name, (label, color, marker) in STYLES.items():
        stats = []
        for load in loads:
            values = [
                float(r["hand_rms_mm"])
                for r in rows
                if r["controller"] == name and float(r["load_kg"]) == load
            ]
            stats.append(bootstrap(np.array(values)))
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

    axis.set_yscale("log")
    axis.set_xlabel("Load at the hand (kg)")
    axis.set_ylabel("Hand position error, RMS (mm)")
    axis.set_title("Tracking error on 20 test motions", fontsize=11)
    axis.set_yticks([0.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"])
    axis.grid(alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    path = ROOT / "docs" / "figures" / "classical.png"
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path)


if __name__ == "__main__":
    main()
