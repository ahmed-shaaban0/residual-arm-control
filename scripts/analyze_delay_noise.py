"""Statistics, figures and the check of H4 from results/part2/delay_noise.csv.

Values are means over the 20 test motions, after averaging over the ten training seeds.
Intervals are 95 % bootstrap intervals over the motions, paired for differences.
A run that lost the reference has no error of its own and counts with LOST_MM.
Writes delay_noise_summary.csv and delay_noise_h4.csv next to it and two figures.
"""

# isort: off
from common import ROOT, write_csv

# isort: on
from collections import defaultdict

import numpy as np
from analyze import STYLES, bootstrap, plt, save, verdict
from delay_noise import (
    CELLS,
    DELAYS,
    NOISES,
    PART2,
    SECONDS,
    SHORT_SECONDS,
    TEST_LOADS,
    TEST_SEEDS,
    read_chosen,
    read_rows,
    rounded,
)
from matplotlib.colors import LinearSegmentedColormap

LOST_MM = 100.0
OBSERVERS = ["observer", "observer_delay"]
COMBINATIONS = ["combined", "combined_delay"]
INK = "#1f1f1d"


class Results:
    """Test rows, looked up by cell, load, controller and size of the training data."""

    def __init__(self):
        self.rows = defaultdict(list)
        for r in read_rows("delay_noise.csv"):
            cell = int(r["delay_ms"]) // 2, int(r["noise"])
            key = r["setup"], *cell, float(r["load"]), r["controller"], int(r["seconds"] or 0)
            self.rows[key].append(r)

    def errors(self, *key):
        """Mean hand error per test motion, over the training seeds."""
        values = defaultdict(list)
        for r in self.rows[key]:
            error = r["hand_rms_mm"]
            values[int(r["motion"])].append(LOST_MM if error == "nan" else float(error))
        assert sorted(values) == list(TEST_SEEDS), key
        return np.array([np.mean(values[m]) for m in sorted(values)])

    def unstable(self, *key):
        return float(np.mean([int(r["unstable"]) for r in self.rows[key]]))


def better(names, cell):
    """The version with the lower error on the development motions."""
    chosen = read_chosen(*cell)
    return min(names, key=lambda name: chosen[name]["development_mm"])


def summary(results):
    table = []
    for key in results.rows:
        setup, delay, noise, load, name, seconds = key
        mean, low, high = bootstrap(results.errors(*key))
        table.append(
            rounded(
                {
                    "setup": setup,
                    "delay_ms": 2 * delay,
                    "noise": noise,
                    "load": load,
                    "controller": name,
                    "seconds": seconds or "",
                    "rms_mm": mean,
                    "low": low,
                    "high": high,
                    "unstable": results.unstable(*key),
                }
            )
        )
    write_csv(PART2 / "delay_noise_summary.csv", table)


def compare(results, seconds):
    """Better combination minus better observer in every cell, for both loads."""
    table = []
    for cell in CELLS:
        first, second = better(COMBINATIONS, cell), better(OBSERVERS, cell)
        for load in TEST_LOADS:
            a = results.errors("tuned", *cell, load, first, seconds)
            b = results.errors("tuned", *cell, load, second, 0)
            mean, low, high = bootstrap(a - b)
            table.append(
                rounded(
                    {
                        "seconds": seconds,
                        "delay_ms": 2 * cell[0],
                        "noise": cell[1],
                        "load": load,
                        "combination": first,
                        "observer": second,
                        "combination_mm": float(a.mean()),
                        "observer_mm": float(b.mean()),
                        "difference_mm": mean,
                        "low": low,
                        "high": high,
                        "change": float(a.mean() / b.mean() - 1),
                        "result": verdict(low, high),
                    }
                )
            )
    return table


def regions(table, result):
    """Connected groups of cells that have this result for both loads, largest first."""
    left = {
        (DELAYS.index(d), NOISES.index(n))
        for d, n in CELLS
        if all(r["result"] == result for r in table if (r["delay_ms"], r["noise"]) == (2 * d, n))
    }
    groups = []
    while left:
        group, front = set(), [left.pop()]
        while front:
            i, j = front.pop()
            group.add((2 * DELAYS[i], NOISES[j]))
            for near in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if near in left:
                    left.remove(near)
                    front.append(near)
        groups.append(sorted(group))
    return sorted(groups, key=len, reverse=True)


def map_figure(table, path):
    """Change of the error by the network, one panel per load."""
    colors = LinearSegmentedColormap.from_list("change", ["#2a78d6", "#f0efec", "#e34948"])
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.3), dpi=200, sharey=True)
    for axis, load in zip(axes, TEST_LOADS, strict=True):
        rows = [r for r in table if r["load"] == load]
        change = np.array([r["change"] for r in rows]).reshape(len(DELAYS), len(NOISES)).T
        image = axis.imshow(100 * change, cmap=colors, vmin=-50, vmax=50, aspect="auto")
        for r in rows:
            x, y = DELAYS.index(r["delay_ms"] // 2), NOISES.index(r["noise"])
            clear = r["result"] != "no clear difference"
            axis.text(
                x,
                y - 0.13,
                f"{100 * r['change']:+.0f} %".replace("-", "\u2212") + ("" if clear else " (n.s.)"),
                ha="center",
                va="center",
                fontsize=10,
                fontweight="bold" if clear else "normal",
                color=INK,
            )
            axis.text(
                x,
                y + 0.2,
                f"{r['observer_mm']:.2f} \u2192 {r['combination_mm']:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color=INK,
            )
        axis.set_xticks(range(len(DELAYS)), [str(2 * d) for d in DELAYS])
        axis.set_yticks(range(len(NOISES)), [f"\u00d7{n}" for n in NOISES])
        axis.set_xticks(np.arange(0.5, len(DELAYS) - 1), minor=True)
        axis.set_yticks(np.arange(0.5, len(NOISES) - 1), minor=True)
        axis.grid(which="minor", color="white", linewidth=2)
        axis.tick_params(which="both", length=0)
        axis.spines[:].set_visible(False)
        axis.invert_yaxis()
        axis.set_xlabel("Actuator delay (ms)")
        note = "the load of the training" if load == 1 else "not in the training or tuning"
        axis.set_title(f"{load:g} kg, {note}", fontsize=11)
    axes[0].set_ylabel("Sensor noise")
    figure.tight_layout()
    bar = figure.colorbar(image, ax=axes, pad=0.02, extend="both")
    bar.set_label("Change of the hand error by the network (%)")
    bar.outline.set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def error_figure(results, path):
    """Error of every controller against the delay, one panel per noise level."""
    lines = ["computed_torque", "adaptive", "observer", "residual", "combined", "online"]
    styles = {**STYLES, "combined": ("Network and observer", "#eb6834", "s", "-")}
    figure, axes = plt.subplots(1, 4, figsize=(11, 3.9), dpi=200, sharey=True)
    for axis, noise in zip(axes, NOISES, strict=True):
        for name in lines:
            label, color, marker, line = styles[name]
            stats = []
            for delay in DELAYS:
                version, cell = name, (delay, noise)
                if name in ("observer", "combined"):
                    version = better(OBSERVERS if name == "observer" else COMBINATIONS, cell)
                size = SECONDS if name in ("residual", "combined", "online") else 0
                stats.append(bootstrap(results.errors("tuned", *cell, 2.0, version, size)))
            mean, low, high = np.array(stats).T
            axis.errorbar(
                [2 * d for d in DELAYS],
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
        axis.set_yscale("log")
        axis.set_yticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
        axis.minorticks_off()
        axis.set_xticks([2 * d for d in DELAYS])
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_title(f"Noise \u00d7{noise}", fontsize=11)
        axis.set_xlabel("Actuator delay (ms)")
    axes[0].set_ylabel("Hand error with 2 kg, RMS (mm)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=9)
    save(figure, path, bottom=0.08)


def main():
    results = Results()
    summary(results)
    table = compare(results, SECONDS)
    short = compare(results, SHORT_SECONDS)
    write_csv(PART2 / "delay_noise_h4.csv", table + short)
    figures = ROOT / "docs" / "figures"
    map_figure(table, figures / "delay_noise.png")
    error_figure(results, figures / "delay_noise_errors.png")
    for seconds, part in ((SECONDS, table), (SHORT_SECONDS, short)):
        for result in ("lower", "higher"):
            print(f"{seconds} s, combination {result} for both loads:", regions(part, result))


if __name__ == "__main__":
    main()
