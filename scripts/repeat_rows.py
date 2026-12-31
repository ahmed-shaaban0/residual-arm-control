"""Draw stored result rows at random, compute them again and compare them.

    python scripts/repeat_rows.py [number of rows] [seed] [delay_noise | loads | contact]

Every row is computed in a new process that does nothing else: training motion, network,
controller and test run start from nothing, and the cache is not read. Ends with an
error if a value differs from the stored one by more than the rounding of the file.
"""

# isort: off
import common  # noqa: F401  (one thread per process)

# isort: on
import itertools
import sys
from multiprocessing import get_context

import contact as detection
import loads
import numpy as np
from delay_noise import (
    read_rows,
    rounded,
    test_controllers,
    track,
)

TOLERANCE = 1.1e-4  # stored values have four decimals


def compute(row):
    """The values of one stored row of delay_noise.csv, from scratch."""
    delay, noise = int(row["delay_ms"]) // 2, int(row["noise"])
    seed = int(row["training_seed"]) if row["training_seed"] else None
    for setup, name, controller in test_controllers(delay, noise, seed, int(row["seconds"] or 0)):
        if (setup, name) == (row["setup"], row["controller"]):
            return rounded(track(controller, float(row["load"]), int(row["motion"]), delay, noise))
    raise LookupError(row)


def compute_loads(row):
    """The values of one stored row of loads.csv, from scratch."""
    settings = loads.read_settings_of(int(row["search"]))
    name = row["controller"]
    chosen = dict(settings[loads.ONE_LOAD.get(name, name)])
    if row["setup"] == "same bandwidth":
        chosen["bandwidth"] = settings["observer"]["bandwidth"]
    learned = (int(row["training_seed"]), int(row["seconds"])) if row["seconds"] else ()
    controller = loads.build(name, chosen, *learned)
    return rounded(loads.track(controller, float(row["load"]), int(row["motion"])))


def compute_contact(row):
    """The delay of one stored row of contact.csv, from a new run and a new network.

    The threshold and the spread of each joint are read from contact_rates.csv.
    """
    name, seed, search = row["detector"], row["training_seed"], int(row["search"])
    key = (row["search"], name, seed)
    rates = next(
        r
        for r in detection.read_rows("contact_rates.csv")
        if (r["search"], r["detector"], r["training_seed"]) == key
    )
    trial = (int(row["motion"]), float(row["load"]), int(row["repeat"]))
    push = detection.draw_push(*trial)
    data = detection.preparer()(detection.record_one(trial, push))
    for field, value in data.items():
        detection.SHARED["again", field] = value[None]
    chosen = detection.read_settings_of(name, search)
    values = detection.signal(name, chosen, "again", int(seed) if seed else detection.DEVELOPMENT)
    spread = np.array([float(v) for v in rates["spread"].split()])
    values = detection.contact.statistic(values, spread, chosen["combine"])
    threshold = float(rates["threshold"])
    delay = detection.contact.detections(values, threshold, detection.ends(), [push])[0]
    return {"delay_s": float(round(delay, 4))}


# name: (stored file, column whose values all get the same number of rows, computation)
STUDIES = {
    "delay_noise": ("delay_noise.csv", "noise", compute),
    "loads": ("loads.csv", "load", compute_loads),
    "contact": ("contact.csv", "load", compute_contact),
}


def main(count=40, seed=0, study="delay_noise"):
    count, seed = int(count), int(seed)
    name, column, function = STUDIES[study]
    rng = np.random.default_rng(seed)
    rows = read_rows(name)
    # The same number from every value of the column, so that no part is left out.
    picked = []
    groups = sorted({r[column] for r in rows}, key=float)
    for group in groups:
        part = [r for r in rows if r[column] == group]
        picked += [part[i] for i in rng.choice(len(part), count // len(groups), replace=False)]
    with get_context("spawn").Pool(maxtasksperchild=1) as pool:
        again = pool.map(function, picked, chunksize=1)
    wrong, largest = 0, 0.0
    for row, values in zip(picked, again, strict=True):
        pairs = [(float(row[key] or "nan"), float(value)) for key, value in values.items()]
        gaps = [0.0 if np.isnan(a) and np.isnan(b) else abs(a - b) for a, b in pairs]
        gaps = [np.inf if np.isnan(g) else g for g in gaps]
        largest = max(largest, max(gaps))
        if not all(gap <= TOLERANCE for gap in gaps):
            wrong += 1
            print("differs:", dict(itertools.islice(row.items(), 8)), pairs)
    print(f"{len(picked)} rows repeated, {wrong} differ, largest difference {largest:.1g}")
    return wrong


if __name__ == "__main__":
    sys.exit(1 if main(*sys.argv[1:]) else 0)
