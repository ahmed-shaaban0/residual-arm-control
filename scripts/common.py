"""Conditions shared by the tuning and evaluation scripts."""

import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from residual_arm.model import TRUE_ARM, with_load

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SETTINGS = RESULTS / "settings.json"

# Motion seeds. Development and test motions never overlap.
VALIDATION_SEEDS = range(1000, 1010)
TEST_SEEDS = range(2000, 2020)
DURATION = 10.0  # seconds


def loaded_arm(mass, seed):
    """The true arm with a load whose centre of mass depends on the motion seed."""
    rng = np.random.default_rng([seed, 17])
    com = rng.uniform([-0.05, -0.05, -0.03], [0.05, 0.05, 0.08]) if mass > 0 else np.zeros(3)
    return with_load(TRUE_ARM, mass, com)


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
