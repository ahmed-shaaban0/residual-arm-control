"""Statistics and figure for contact detection from the files of scripts/contact.py.

Values are means over pushes, and over training seeds for learned detectors. The 95 %
intervals resample test motions (and training seeds), paired between detectors.
Writes results/part2/contact_summary.csv, contact_h6.csv, contact_weak_summary.csv,
contact_counterpart.csv, contact_reaction_summary.csv
and docs/figures/contact.png.
"""

# isort: off
from common import ROOT, write_csv

# isort: on
import matplotlib
import numpy as np
from contact import (
    LEARNED,
    NAMED,
    PART2,
    REACTIONS,
    SEARCHES,
    TUNED,
    read_rows,
    read_settings_of,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# name: (label, colour, marker, line)
STYLES = {
    "momentum": ("Momentum observer", "#2a78d6", "o", "--"),
    "observer": ("Disturbance observer", "#111111", "D", ":"),
    "load": ("Load estimation", "#1baa7a", "^", "--"),
    "ten": ("Ten load parameters", "#eda100", "s", "--"),
    "net": ("Fixed network", "#4a3aa7", "v", "-"),
    "online": ("Online last layer", "#e34948", "^", "-"),
    "ten_net": ("Parameters + learned rest", "#e87ba4", "P", "-"),
}
SAMPLES = 10000
THRESHOLDS = {"development": "delay_s", "equal rate": "delay_equal_rate_s"}


class Delays:
    """Delay of every test push, nan if missed, as (training seeds, motions, pushes)."""

    def __init__(self):
        self.rows = {}
        for r in read_rows("contact.csv"):
            self.rows.setdefault((int(r["search"]), r["detector"]), []).append(r)

    def __call__(self, search, name, column="delay_s"):
        rows = self.rows[search, name]
        seeds = sorted({r["training_seed"] for r in rows})
        motions = sorted({r["motion"] for r in rows})
        out = []
        for seed in seeds:
            out.append(
                [
                    [
                        float(r[column]) if r[column] else np.nan
                        for r in rows
                        if r["training_seed"] == seed and r["motion"] == motion
                    ]
                    for motion in motions
                ]
            )
        return np.array(out)

    def share(self, search, name, where):
        """Share found among the pushes for which where(row) holds."""
        return float(np.mean([bool(r["delay_s"]) for r in self.rows[search, name] if where(r)]))


def resamples(seeds, motions):
    """Weights of (seeds, motions) for every bootstrap sample; the same for all detectors."""
    rng = np.random.default_rng(0)
    by_motion = rng.multinomial(motions, np.full(motions, 1 / motions), SAMPLES)
    by_seed = rng.multinomial(seeds, np.full(seeds, 1 / seeds), SAMPLES)
    return by_seed, by_motion


def interval(top, bottom, seeds=10):
    """Ratio of the sums of two (seeds, motions) arrays with its bootstrap interval."""
    by_seed, by_motion = resamples(seeds, top.shape[1])
    top, bottom = np.broadcast_to(top, (seeds, top.shape[1])), np.broadcast_to(
        bottom, (seeds, top.shape[1])
    )
    tops = np.einsum("is,sm,im->i", by_seed, top, by_motion)
    bottoms = np.einsum("is,sm,im->i", by_seed, bottom, by_motion)
    low, high = np.percentile(tops / bottoms, [2.5, 97.5])
    return float(top.sum() / bottom.sum()), float(low), float(high)


def share_found(delays):
    return interval((~np.isnan(delays)).sum(axis=2), np.full(delays.shape[:2], delays.shape[2]))


def mean_delay(delays):
    found = ~np.isnan(delays)
    return interval(np.nansum(delays, axis=2), found.sum(axis=2))


def rounded(prefix, values):
    return {
        f"{prefix}": round(values[0], 4),
        f"{prefix}_low": round(values[1], 4),
        f"{prefix}_high": round(values[2], 4),
    }


def summary(delays):
    rates = read_rows("contact_rates.csv")
    rows = []
    for search in SEARCHES:
        for name in TUNED:
            own = [r for r in rates if int(r["search"]) == search and r["detector"] == name]
            row = {"search": search, "detector": name}
            row["development_score"] = read_settings_of(name, search)["development_score"]
            for label, column in THRESHOLDS.items():
                values = delays(search, name, column)
                key = label.replace(" ", "_")
                row.update(rounded(f"found_{key}", share_found(values)))
                row.update(rounded(f"delay_s_{key}", mean_delay(values)))
            minutes = 60.0
            row["test_alarms_per_10_min"] = round(
                10 * float(np.mean([int(r["test_alarms"]) for r in own])) / minutes, 3
            )
            for load in ("0", "1", "2", "3"):
                part = delays.share(search, name, lambda r, v=load: float(r["load"]) == float(v))
                row[f"found_{load}kg"] = round(part, 4)
            for place in ("hand", "forearm"):
                part = delays.share(search, name, lambda r, v=place: r["place"] == v)
                row[f"found_{place}"] = round(part, 4)
            rows.append(row)
    write_csv(PART2 / "contact_summary.csv", rows)
    return rows


def chosen_by_development(search, names):
    return max(names, key=lambda n: read_settings_of(n, search)["development_score"])


def compare(delays, search, first, second, column):
    """Share found and delay of first minus second, paired push by push."""
    a, b = np.broadcast_arrays(delays(search, first, column), delays(search, second, column))
    pushes = np.full(a.shape[:2], a.shape[2])
    gain = (~np.isnan(a)).sum(axis=2) - (~np.isnan(b)).sum(axis=2).astype(float)
    both = ~np.isnan(a) & ~np.isnan(b)
    change = np.where(both, np.nan_to_num(a) - np.nan_to_num(b), 0.0).sum(axis=2)
    return interval(gain, pushes), interval(change, both.sum(axis=2))


def hypothesis(delays):
    """H6: the learned detector against each detector without learning."""
    rows = []
    for search in SEARCHES:
        learned = chosen_by_development(search, list(LEARNED))
        others = [n for n in TUNED if n not in LEARNED]
        best = chosen_by_development(search, others)
        for other in others:
            for label, column in THRESHOLDS.items():
                gain, change = compare(delays, search, learned, other, column)
                rows.append(
                    {
                        "search": search,
                        "learned": learned,
                        "other": other,
                        "best_other": int(other == best),
                        "named_in_plan": int(other in NAMED),
                        "thresholds": label,
                        **rounded("found_gain", gain),
                        **rounded("delay_change_s", change),
                    }
                )
    write_csv(PART2 / "contact_h6.csv", rows)
    return rows


def counterpart(delays):
    """What the learned rest adds to the same filter without it."""
    rows = []
    for search in SEARCHES:
        for label, column in THRESHOLDS.items():
            gain, change = compare(delays, search, "ten_net", "ten", column)
            rows.append(
                {
                    "search": search,
                    "thresholds": label,
                    **rounded("found_gain", gain),
                    **rounded("delay_change_s", change),
                }
            )
    write_csv(PART2 / "contact_counterpart.csv", rows)
    return rows


def weak_summary():
    """Share found and delay on the pushes of 3 to 10 N, and against the learned detector."""
    values = {}
    for r in read_rows("contact_weak.csv"):
        key = (r["detector"], r["thresholds"])
        cell = values.setdefault(key, {}).setdefault((r["training_seed"], r["motion"]), [])
        cell.append(float(r["delay_s"]) if r["delay_s"] else np.nan)
    arrays = {}
    for key, cells in values.items():
        seeds = sorted({s for s, _ in cells})
        motions = sorted({m for _, m in cells})
        arrays[key] = np.array([[cells[s, m] for m in motions] for s in seeds])
    learned = chosen_by_development(SEARCHES[0], list(LEARNED))
    rows = []
    for (name, label), own in arrays.items():
        a, b = np.broadcast_arrays(arrays[learned, label], own)
        gain = (~np.isnan(a)).sum(axis=2) - (~np.isnan(b)).sum(axis=2).astype(float)
        both = ~np.isnan(a) & ~np.isnan(b)
        change = np.where(both, np.nan_to_num(a) - np.nan_to_num(b), 0.0).sum(axis=2)
        rows.append(
            {
                "detector": name,
                "thresholds": label,
                **rounded("found", share_found(own)),
                **rounded("delay_s", mean_delay(own)),
                "learned": learned,
                **rounded(
                    "learned_found_gain", interval(gain, np.full(gain.shape, a.shape[2]))
                ),
                **rounded("learned_delay_change_s", interval(change, both.sum(axis=2))),
            }
        )
    write_csv(PART2 / "contact_weak_summary.csv", rows)
    return rows


def reaction_summary():
    rows = read_rows("contact_reaction.csv")
    out = []
    groups = dict.fromkeys((r["detector"], r["reaction"]) for r in rows)
    for detector, reaction in groups:
        part = [r for r in rows if (r["detector"], r["reaction"]) == (detector, reaction)]
        peak = np.array([float(r["peak_n"]) for r in part])
        held = np.array([float(r["held_n"]) for r in part])
        late = np.array([float(r["alarm_delay_s"]) for r in part if r["alarm_delay_s"]])
        early = int((late < 0).sum())
        out.append(
            {
                "detector": detector,
                "reaction": reaction,
                "contacts": len(part),
                "peak_n_median": round(float(np.median(peak)), 1),
                "held_n_median": round(float(np.median(held)), 1),
                "held_n_mean": round(float(held.mean()), 1),
                "alarm_delay_s_median": round(float(np.median(late)), 3) if len(late) else "",
                "no_alarm": len(part) - len(late) if detector and reaction != "none" else 0,
                "alarm_before_contact": early,
            }
        )
    assert {r["reaction"] for r in out} == set(REACTIONS)
    write_csv(PART2 / "contact_reaction_summary.csv", out)
    return out


def figure(delays):
    curves = read_rows("contact_curves.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))
    for name, (label, color, marker, line) in STYLES.items():
        rows = [r for r in curves if r["detector"] == name and int(r["search"]) == SEARCHES[0]]
        rates = sorted({float(r["alarms_per_10_min"]) for r in rows})
        for axis, key, scale in ((axes[0], "found", 100), (axes[1], "delay_s", 1000)):
            values = [
                scale
                * np.mean([float(r[key]) for r in rows if float(r["alarms_per_10_min"]) == x])
                for x in rates
            ]
            axis.plot(rates, values, color=color, linestyle=line, linewidth=2, label=label)
        shares = [
            100
            * delays.share(
                SEARCHES[0], name, lambda r, lo=lo: lo <= float(r["force_n"]) < lo + 10
            )
            for lo in (10, 20, 30)
        ]
        axes[2].plot(
            [15, 25, 35], shares, color=color, marker=marker, linestyle=line, linewidth=2
        )
    for axis in axes[:2]:
        axis.set_xscale("log")
        axis.set_xticks([0.2, 1, 3, 10, 20], ["0.2", "1", "3", "10", "20"])
        axis.axvline(1.0, color="#999999", linewidth=1)
        axis.set_xlabel("False alarms in 10 minutes")
    axes[0].set_ylabel("Pushes found (%)")
    axes[1].set_ylabel("Mean delay of the found pushes (ms)")
    axes[2].set_xlabel("Force of the push (N)")
    axes[2].set_ylabel("Pushes found (%), development threshold")
    axes[2].set_xticks([15, 25, 35], ["10 to 20", "20 to 30", "30 to 40"])
    for axis in axes:
        axis.grid(color="#000000", alpha=0.08)
        axis.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(ROOT / "docs" / "figures" / "contact.png", dpi=160)


def main():
    delays = Delays()
    for row in summary(delays):
        if row["search"] == SEARCHES[0]:
            keys = ["detector", "development_score", "found_development", "delay_s_development"]
            keys += ["found_equal_rate", "test_alarms_per_10_min", "found_3kg", "found_forearm"]
            print(*(f"{k}={row[k]}" for k in keys))
    for row in hypothesis(delays):
        if row["best_other"]:
            print(row)
    for row in counterpart(delays):
        print(*row.values())
    for row in weak_summary():
        print(*row.values())
    for row in reaction_summary():
        print(*row.values())
    figure(delays)


if __name__ == "__main__":
    main()
