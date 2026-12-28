"""Draw stored result rows at random, compute them again and compare them.

    python scripts/repeat_rows.py [number of rows] [seed]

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

import numpy as np
from delay_noise import (
    NOISES,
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


def main(count=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = read_rows("delay_noise.csv")
    # The same number from every noise level, so that no part of the map is left out.
    picked = []
    for noise in NOISES:
        part = [r for r in rows if int(r["noise"]) == noise]
        picked += [part[i] for i in rng.choice(len(part), count // len(NOISES), replace=False)]
    with get_context("spawn").Pool(maxtasksperchild=1) as pool:
        again = pool.map(compute, picked, chunksize=1)
    wrong, largest = 0, 0.0
    for row, values in zip(picked, again, strict=True):
        pairs = [(float(row[key]), float(value)) for key, value in values.items()]
        gaps = [0.0 if np.isnan(a) and np.isnan(b) else abs(a - b) for a, b in pairs]
        largest = np.fmax(largest, np.nanmax(gaps))
        if not all(gap <= TOLERANCE for gap in gaps):
            wrong += 1
            print("differs:", dict(itertools.islice(row.items(), 8)), pairs)
    print(f"{len(picked)} rows repeated, {wrong} differ, largest difference {largest:.1g}")
    return wrong


if __name__ == "__main__":
    sys.exit(1 if main(*map(int, sys.argv[1:])) else 0)
