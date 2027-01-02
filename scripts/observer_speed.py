"""How much of the gain of a network is owed to a slow observer?

A learned correction is often compared with a disturbance observer of fixed, low
bandwidth (1.78 Hz in Kim et al., 2026). Here the time constant of the observer goes
from 0.01 to 0.5 s, and the same network is added to each. Nothing is tuned: the other
settings are those of milestone 6. Development motions that no tuning has used.

    python scripts/observer_speed.py     # results/part3/observer_speed.csv, _summary.csv
"""

# isort: off
from common import RESULTS, VALIDATION_SEEDS, write_csv

# isort: on
import itertools

import loads
import numpy as np

from residual_arm.delay import DelayedObserver
from residual_arm.learned import OnlineSettings

PART3 = RESULTS / "part3"
PAPER = round(1 / (2 * np.pi * 1.78), 4)  # seconds, the filter of the paper
MEMORIES = [0.01, 0.0278, PAPER, 0.2, 0.5]  # the second one is the tuned value
LOADS = [0.0, 1.0, 2.0]  # kg
MOTIONS = VALIDATION_SEEDS[4:]
TRAINING_SEEDS = range(3)
NETWORK = "pooled"  # trained on loads of 0 to 2 kg, 160 s


def job(job):
    """All motions and loads of one observer, alone (no training seed) or with a network."""
    memory, seed = job
    settings = loads.read_settings_of(loads.SEARCHES[0])
    chosen = settings["observer"]
    ensemble = None
    if seed is not None:
        network = settings[NETWORK]["network"]
        ensemble = loads.train(NETWORK, network, seed, loads.SECONDS[-1], loads.DELAY)
    online = OnlineSettings(chosen["window"], memory, chosen["constant_prior"])
    controller = DelayedObserver(chosen["bandwidth"], loads.DELAY, online, ensemble)
    rows = []
    for load, motion in itertools.product(LOADS, MOTIONS):
        row = loads.track(controller, load, motion, max_error=loads.LOST)
        rows.append(
            {
                "memory_s": memory,
                "cutoff_hz": round(1 / (2 * np.pi * memory), 2),
                "training_seed": "" if seed is None else seed,
                "load": load,
                "motion": motion,
                "hand_rms_mm": round(row["hand_rms_mm"], 4),
                "unstable": row["unstable"],
            }
        )
    return rows


def summarize(rows):
    table = []
    for memory, load in itertools.product(MEMORIES, LOADS):
        part = [r for r in rows if r["memory_s"] == memory and r["load"] == load]
        alone = np.array([r["hand_rms_mm"] for r in part if r["training_seed"] == ""])
        both = np.array([r["hand_rms_mm"] for r in part if r["training_seed"] != ""])
        both = both.reshape(len(TRAINING_SEEDS), -1)
        table.append(
            {
                "memory_s": memory,
                "cutoff_hz": part[0]["cutoff_hz"],
                "load": load,
                "observer_mm": round(alone.mean(), 4),
                "with_network_mm": round(both.mean(), 4),
                "gain": round(1 - both.mean() / alone.mean(), 4),
                "motions_better": int(np.sum(both.mean(axis=0) < alone)),
                "motions": len(alone),
            }
        )
    return table


def main():
    jobs = list(itertools.product(MEMORIES, [None, *TRAINING_SEEDS]))
    rows = [r for rows in loads.parallel(job, jobs) for r in rows]
    write_csv(PART3 / "observer_speed.csv", rows)
    write_csv(PART3 / "observer_speed_summary.csv", summarize(rows))


if __name__ == "__main__":
    main()
