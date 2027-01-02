"""Statistics, figures and the check of H5 from results/part2/loads.csv.

Values are means over the 20 test motions and, for learned controllers, the ten training
seeds. Intervals are 95 % bootstrap intervals that resample motions and seeds, paired
between the two sides of a comparison. The gain is 1 minus the ratio of the mean errors.
Writes loads_summary.csv, loads_h5.csv and two figures.
"""

# isort: off
from common import ROOT, TEST_SEEDS, write_csv

# isort: on
import csv
from collections import defaultdict

import numpy as np
from analyze import decorate, plt, save
from loads import (
    LEARNED,
    ONE_LOAD,
    PART2,
    SEARCHES,
    SECONDS,
    TEST_LOADS,
    TUNED,
    read_settings_of,
)

SAMPLES = 10000
TARGET = 0.10  # the gain that H5 asks for
LIMITED = 0.01  # share of a motion at a torque limit that counts as limited by the motors
STYLES = {
    "adaptive": ("Load estimation", "#1baa7a", "^", "-."),
    "observer": ("Disturbance observer", "#111111", "D", ":"),
    "physics_observer": ("Load parameters, nothing learned", "#eda100", "s", "--"),
    "pooled": ("Online layer, ordinary features", "#2a78d6", "o", "-"),
    "meta": ("Online layer, outer-loop features", "#4a3aa7", "v", "-"),
    "physics_net": ("Load parameters and learned rest", "#e34948", "P", "-"),
}
BASELINES = ["observer", "physics_observer"]


class Results:
    """Test rows as arrays of training seeds by motions."""

    def __init__(self, path):
        values = defaultdict(dict)
        with path.open() as file:
            for r in csv.DictReader(file):
                key = r["setup"], int(r["search"]), r["controller"], int(r["seconds"] or 0)
                cell = int(r["training_seed"] or 0), int(r["motion"])
                values[(*key, float(r["load"]))][cell] = (
                    float(r["hand_rms_mm"]),
                    float(r["saturated"]),
                    int(r["unstable"]),
                )
        self.tables = {}
        for key, cells in values.items():
            seeds = sorted({seed for seed, _ in cells})
            table = np.array([[cells[s, m] for m in TEST_SEEDS] for s in seeds])
            self.tables[key] = table[..., 0], table[..., 1], table[..., 2]

    def key(self, name, seconds, load, setup="tuned", search=SEARCHES[0]):
        learned = ONE_LOAD.get(name, name) in LEARNED
        return setup, search, name, seconds if learned else 0, load

    def errors(self, *args, **kwargs):
        return self.tables[self.key(*args, **kwargs)][0]

    def saturated(self, *args, **kwargs):
        """Share of the time with a torque at its limit."""
        return self.tables[self.key(*args, **kwargs)][1]


def resampled(table, rng):
    """Means of the table with rows and columns drawn again, one per sample."""
    seeds, motions = table.shape
    rows = rng.integers(0, seeds, (SAMPLES, seeds))
    columns = rng.integers(0, motions, (SAMPLES, motions))
    # Mean over the drawn rows first, then over the drawn columns.
    by_row = np.stack([np.bincount(r, minlength=seeds) for r in rows]) @ table / seeds
    return np.take_along_axis(by_row, columns, axis=1).mean(axis=1)


def interval(values):
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def gain(first, second):
    """1 - mean(first) / mean(second) with its interval. The motions are paired."""
    # The same generator state gives the same motions on both sides, and the same
    # training seeds where both sides have them.
    a = resampled(first, np.random.default_rng(0))
    b = resampled(second, np.random.default_rng(0))
    low, high = interval(1 - a / b)
    return float(1 - first.mean() / second.mean()), low, high


def rounded(row):
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}


def summary(results):
    rows = []
    for (setup, search, name, seconds, load), (errors, _, unstable) in results.tables.items():
        low, high = interval(resampled(errors, np.random.default_rng(0)))
        rows.append(
            rounded(
                {
                    "setup": setup,
                    "search": search,
                    "controller": name,
                    "seconds": seconds or "",
                    "load": load,
                    "rms_mm": float(errors.mean()),
                    "low": low,
                    "high": high,
                    "unstable": float(unstable.mean()),
                }
            )
        )
    write_csv(PART2 / "loads_summary.csv", rows)


def comparisons(results):
    """Gains of every controller over the two baselines, in every setup of the checks."""
    rows = []

    def add(kind, name, baseline, seconds, load, motions, **where):
        first = results.errors(name, seconds, load, **where)
        second = results.errors(baseline, seconds, load, **where)
        value, low, high = gain(first[:, motions], second[:, motions])
        rows.append(
            rounded(
                {
                    "kind": kind,
                    "controller": name,
                    "baseline": baseline,
                    "seconds": seconds,
                    "load": load,
                    "motions": int(np.sum(motions)),
                    "error_mm": float(first[:, motions].mean()),
                    "baseline_mm": float(second[:, motions].mean()),
                    "gain": value,
                    "low": low,
                    "high": high,
                }
            )
        )

    def add_best(name, seconds, load):
        """Each side with the settings of its best search on the development motions."""
        searches = {
            n: min(SEARCHES, key=lambda search: read_settings_of(search)[n]["development_mm"])
            for n in (name, "observer")
        }
        first = results.errors(name, seconds, load, search=searches[name])
        second = results.errors("observer", seconds, load, search=searches["observer"])
        value, low, high = gain(first, second)
        rows.append(
            rounded(
                {
                    "kind": "best of three searches",
                    "controller": name,
                    "baseline": "observer",
                    "seconds": seconds,
                    "load": load,
                    "motions": len(TEST_SEEDS),
                    "error_mm": float(first.mean()),
                    "baseline_mm": float(second.mean()),
                    "gain": value,
                    "low": low,
                    "high": high,
                }
            )
        )

    all_motions = np.ones(len(TEST_SEEDS), bool)
    for load in TEST_LOADS:
        for seconds in SECONDS:
            for name in [*TUNED, *ONE_LOAD]:
                for baseline in BASELINES:
                    if name != baseline:
                        add("main", name, baseline, seconds, load, all_motions)
            for name, many in ONE_LOAD.items():
                add("many loads", many, name, seconds, load, all_motions)
        for seconds in (20, 160):
            # Motions on which no tuned controller was at a torque limit for long. A look at
            # the results showed that one to three motions decide the means at 3 and 4 kg.
            fine = np.all(
                [results.saturated(n, seconds, load).max(axis=0) <= LIMITED for n in TUNED],
                axis=0,
            )
            for name in [*LEARNED, "physics_observer"]:
                add_best(name, seconds, load)
                add("motions within limits", name, "observer", seconds, load, fine)
                add(
                    "same bandwidth",
                    name,
                    "observer",
                    seconds,
                    load,
                    all_motions,
                    setup="same bandwidth",
                )
                for search in SEARCHES[1:]:
                    add(
                        f"search {search}",
                        name,
                        "observer",
                        seconds,
                        load,
                        all_motions,
                        search=search,
                    )
    write_csv(PART2 / "loads_h5.csv", rows)
    return rows


def judged():
    """The learned candidate with the lowest development score."""
    chosen = read_settings_of(SEARCHES[0])
    return min(LEARNED, key=lambda name: chosen[name]["development_mm"])


def verdict(rows, name, seconds):
    mine = [
        r
        for r in rows
        if (r["kind"], r["controller"], r["baseline"], r["seconds"])
        == ("main", name, "observer", seconds)
    ]
    if all(r["low"] > TARGET for r in mine):
        return "supported"
    positive = sum(r["low"] > 0 for r in mine)
    return "partly" if 2 * positive > len(mine) else "not supported"


def load_figure(results, rows, path):
    """Error and gain over the observer against the load, with 160 s of training motion."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6), dpi=200)
    for name, (label, color, marker, line) in STYLES.items():
        stats = [results.errors(name, 160, load) for load in TEST_LOADS]
        mean = [s.mean() for s in stats]
        style = {"color": color, "marker": marker, "linestyle": line, "linewidth": 2}
        left.plot(TEST_LOADS, mean, label=label, markersize=5, **style)
        if name in ("observer", "adaptive"):
            continue
        mine = [
            r
            for r in rows
            if (r["kind"], r["controller"], r["baseline"], r["seconds"])
            == ("main", name, "observer", 160)
        ]
        value, low, high = (
            100 * np.array([r[key] for r in mine]) for key in ("gain", "low", "high")
        )
        right.errorbar(
            TEST_LOADS, value, yerr=[value - low, high - value], markersize=5, capsize=2, **style
        )
    decorate(left, [0.1, 0.2, 0.5, 1])
    right.set_ylim(-35, 45)
    left.set_ylabel("Hand error, RMS (mm)")
    right.axhline(0, color="#111111", linewidth=1.6, linestyle=":")
    right.axhline(100 * TARGET, color="#888888", linewidth=1)
    right.text(-0.1, 100 * TARGET + 1, "H5 asks for 10 %", ha="left", fontsize=8, color="#555555")
    right.set_ylabel("Error lower than the observer's by (%)")
    right.set_title("Intervals at 3 and 4 kg leave the panel", fontsize=9)
    right.grid(alpha=0.25)
    right.spines[["top", "right"]].set_visible(False)
    for axis in (left, right):
        axis.set_xlabel("Load (kg); training loads are 0 to 2 kg")
        axis.axvspan(2, 4.15, color="#000000", alpha=0.04, linewidth=0)
        axis.set_xlim(-0.15, 4.15)
    handles, labels = left.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    save(figure, path, bottom=0.11)


def seconds_figure(results, path):
    """Error against seconds of training motion, many loads against the 1 kg load only."""
    loads = [0.0, 1.0, 2.0, 3.0]
    lines = {
        **{name: STYLES[name] for name in ["observer", "physics_observer", *LEARNED]},
        "pooled_one": ("Ordinary features, 1 kg only", "#2a78d6", "o", ":"),
        "meta_one": ("Outer-loop features, 1 kg only", "#4a3aa7", "v", ":"),
    }
    figure, axes = plt.subplots(1, 4, figsize=(11, 4.2), dpi=200, sharey=True)
    for axis, load in zip(axes, loads, strict=True):
        for name, (label, color, marker, line) in lines.items():
            mean = [results.errors(name, s, load).mean() for s in SECONDS]
            axis.plot(
                SECONDS,
                mean,
                label=label,
                color=color,
                marker=marker,
                linestyle=line,
                linewidth=2 if "only" not in label else 1.4,
                markersize=4,
            )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xticks(SECONDS, [str(s) for s in SECONDS], fontsize=8)
        ticks = [0.07, 0.1, 0.15, 0.2, 0.3, 0.5]
        axis.set_yticks(ticks, [f"{t:g}" for t in ticks])
        axis.minorticks_off()
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_title(f"{load:g} kg", fontsize=11)
        axis.set_xlabel("Training motion (s)")
    axes[0].set_ylabel("Hand error, RMS (mm)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    save(figure, path, bottom=0.13)


def main():
    results = Results(PART2 / "loads.csv")
    summary(results)
    rows = comparisons(results)
    figures = ROOT / "docs" / "figures"
    load_figure(results, rows, figures / "loads.png")
    seconds_figure(results, figures / "loads_seconds.png")
    name = judged()
    for seconds in (160, 20):
        print(f"H5 with {name} at {seconds} s: {verdict(rows, name, seconds)}")


if __name__ == "__main__":
    main()
