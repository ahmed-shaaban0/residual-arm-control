"""Does the answer to H5 hold for other arms? (docs/plan2.md, check of 2 January 2027)

All results so far come from one true arm. Here the link masses and the friction of the
true arm are drawn at random 20 times. Controllers and settings are those of
results/part2/loads_settings.json; the networks are trained again on motion of each arm.

    python scripts/other_arms.py     # other_arms.csv, other_arms_summary.csv
"""

# isort: off
from common import DURATION, TEST_SEEDS, TRAINING_DURATION, loaded_arm, write_csv

# isort: on
import csv
import functools
import itertools
import sys
from dataclasses import replace

import loads
import numpy as np

from residual_arm import meta
from residual_arm.data import samples
from residual_arm.model import LINKS, NJ, Dynamics
from residual_arm.network import Ensemble
from residual_arm.simulate import metrics, simulate
from residual_arm.trajectory import random_trajectory

PART2 = loads.PART2
CACHE = loads.RESULTS / "cache" / "other_arms"
ARMS = range(20)
MASS = 0.1  # largest relative error of a link mass
FRICTION = (0.5, 2.0)  # factor on the friction of each joint, drawn on a logarithmic scale
TEST_LOADS = [0.0, 1.0, 2.0, 3.0]  # kg
MOTIONS = TEST_SEEDS[:5]
SECONDS = 160
CONTROLLERS = ["computed_torque", "adaptive", "observer", "pooled", "meta"]


def another_arm(number, arm):
    """arm with the link masses and the friction of random arm number."""
    rng = np.random.default_rng([number, 31])
    low, high = np.log(FRICTION)
    factor = np.exp(rng.uniform(low, high, (2, NJ)))
    return replace(
        arm,
        mass_scale=tuple(1 + rng.uniform(-MASS, MASS, len(LINKS))),
        coulomb=tuple(factor[0] * arm.coulomb),
        viscous=tuple(factor[1] * arm.viscous),
    )


def controller_of(name, number, settings):
    """A controller with the settings of milestone 6, its network trained on this arm."""
    chosen = settings[name]
    if name not in loads.LEARNED:
        return loads.build(name, chosen)

    @functools.cache
    def train(name, network, training_seed, seconds, lag):
        first = 10000 + 100 * training_seed
        motions = []
        for seed in range(first, first + round(seconds / TRAINING_DURATION)):
            trajectory = random_trajectory(seed, TRAINING_DURATION)
            arm = another_arm(number, loads.training_arm(seed, False))
            collecting = loads.ComputedTorque(loads.COLLECTING_BANDWIDTH)
            run = simulate(collecting, trajectory, arm, seed)
            motions.append(samples(run, Dynamics(), lag=lag))
        if name == "meta":
            return meta.train(motions, loads.META_NETWORKS[network], seed=training_seed)
        inputs, targets = map(np.concatenate, zip(*motions, strict=True))
        network = loads.PLAIN_NETWORKS[network]
        return Ensemble(inputs, targets, network, members=1, seed=training_seed)

    return loads.build(name, chosen, number % 10, SECONDS, train)


def job(number):
    def run():
        settings = loads.read_settings_of(loads.SEARCHES[0])
        rows = []
        for name in CONTROLLERS:
            controller = controller_of(name, number, settings)
            for load, seed in itertools.product(TEST_LOADS, MOTIONS):
                trajectory = loads.motion(seed, DURATION)
                arm = another_arm(number, loaded_arm(load, seed))
                values = metrics(simulate(controller, trajectory, arm, seed), trajectory)
                rows.append(
                    {
                        "arm": number,
                        "controller": name,
                        "load": load,
                        "motion": seed,
                        "hand_rms_mm": round(values["hand_rms_mm"], 4),
                        "saturated": round(values["saturated"], 4),
                    }
                )
        return rows

    return loads.cached(CACHE / f"arm{number}.json", run)


def summarize(rows):
    """Mean error, and gain over the observer with an interval over the arms."""
    error = {}
    for r in rows:
        key = r["controller"], float(r["load"])
        error.setdefault(key, {}).setdefault(int(r["arm"]), []).append(float(r["hand_rms_mm"]))
    rng = np.random.default_rng(0)
    drawn = rng.integers(len(ARMS), size=(10000, len(ARMS)))
    table = []
    for (name, load), of_arm in error.items():
        mine = np.array([np.mean(of_arm[a]) for a in ARMS])
        observer = np.array([np.mean(error["observer", load][a]) for a in ARMS])
        gains = 1 - mine[drawn].mean(axis=1) / observer[drawn].mean(axis=1)
        low, high = np.percentile(gains, [2.5, 97.5])
        table.append(
            {
                "controller": name,
                "load": load,
                "error_mm": round(mine.mean(), 4),
                "gain": round(1 - mine.mean() / observer.mean(), 4),
                "gain_low": round(low, 4),
                "gain_high": round(high, 4),
                "arms_better": int(np.sum(mine < observer)),
                "arms": len(ARMS),
            }
        )
    return table


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    write_csv(PART2 / "other_arms.csv", [r for rows in loads.parallel(job, ARMS) for r in rows])
    with (PART2 / "other_arms.csv").open() as file:
        write_csv(PART2 / "other_arms_summary.csv", summarize(list(csv.DictReader(file))))


if __name__ == "__main__":
    sys.exit(main())
