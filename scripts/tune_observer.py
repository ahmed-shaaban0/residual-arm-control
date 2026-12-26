"""Choose the settings of the disturbance observer on development conditions.

Same grid, motions and conditions as for the online update of the last layer.
"""

# isort: off
from common import RESULTS, VALIDATION_SEEDS, read_settings, run_parallel

# isort: on
import itertools
import json
from dataclasses import asdict

import numpy as np
from tune_learned import CONDITIONS, ONLINE_GRID, table, track

from residual_arm.learned import DisturbanceObserver, OnlineSettings

OBSERVER_SETTINGS = RESULTS / "settings_observer.json"


def job(arguments):
    bandwidth, settings, condition = arguments
    controller = DisturbanceObserver(bandwidth, settings)
    return np.mean([track(controller, condition, seed) for seed in VALIDATION_SEEDS])


def main():
    bandwidth = read_settings()["bandwidth"]
    grid = [
        OnlineSettings(memory=memory, prior=prior)
        for memory, prior in itertools.product(*ONLINE_GRID.values())
    ]
    values = run_parallel(job, [(bandwidth, s, c) for s in grid for c in CONDITIONS])
    # table() expects one value per data size; the observer has none, so repeat it.
    values = np.repeat(np.array(values).reshape(len(grid), 1, len(CONDITIONS)), 2, axis=1)
    best = grid[table(RESULTS / "tuning_observer.csv", [asdict(s) for s in grid], values.ravel())]
    OBSERVER_SETTINGS.write_text(json.dumps(asdict(best), indent=2) + "\n")


if __name__ == "__main__":
    main()
