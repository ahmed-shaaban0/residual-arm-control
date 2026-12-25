"""Conditions shared by the tuning and evaluation scripts."""

import csv
import json
import os
from multiprocessing import Pool
from pathlib import Path

# One thread per process: the scripts already use one process per core.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from residual_arm.controllers import ComputedTorque  # noqa: E402
from residual_arm.data import collect  # noqa: E402
from residual_arm.model import TRUE_ARM, with_load  # noqa: E402
from residual_arm.trajectory import random_trajectory  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SETTINGS = RESULTS / "settings.json"

# Motion seeds. Development and test motions never overlap.
VALIDATION_SEEDS = range(1000, 1010)
TEST_SEEDS = range(2000, 2020)
DURATION = 10.0  # seconds
# Training data: motions of 5 s with the 1 kg load. Training seed DEVELOPMENT is for tuning.
TRAINING_LOAD = 1.0  # kg
TRAINING_DURATION = 5.0  # seconds per motion
DEVELOPMENT = 99


def loaded_arm(mass, seed):
    """The true arm with a load whose centre of mass depends on the motion seed."""
    rng = np.random.default_rng([seed, 17])
    com = rng.uniform([-0.05, -0.05, -0.03], [0.05, 0.05, 0.08]) if mass > 0 else np.zeros(3)
    return with_load(TRUE_ARM, mass, com)


def collect_data(seeds, bandwidth):
    """Samples of the given motions, tracked by computed torque with the training load."""
    motions = [
        (random_trajectory(s, TRAINING_DURATION), loaded_arm(TRAINING_LOAD, s), s) for s in seeds
    ]
    return collect(ComputedTorque(bandwidth), motions)


def training_data(seconds, training_seed, bandwidth):
    """The first seconds of training motion of one training seed."""
    first = 10000 + 100 * training_seed
    return collect_data(range(first, first + round(seconds / TRAINING_DURATION)), bandwidth)


def run_parallel(function, jobs):
    """Map the function over the jobs on all cores, keeping their order."""
    with Pool() as pool:
        return pool.map(function, jobs, chunksize=1)


def read_settings():
    return json.loads(SETTINGS.read_text())


def write_csv(path, rows):
    """Write a list of dictionaries with the same keys."""
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
