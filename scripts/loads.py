"""Learning across loads (docs/plan2.md, milestone 6).

The conditions of the first part, with loads of 0 to 4 kg. Every controller is tuned
with the same number of trials on development motions and then run on the test motions.
Each job is saved in results/cache/loads/ so that a stopped run can resume. Stages:

    python scripts/loads.py tune     # results/part2/loads_tuning.csv, loads_settings.json
    python scripts/loads.py test     # results/part2/loads.csv
"""

# isort: off
from common import (
    DEVELOPMENT,
    DURATION,
    RESULTS,
    TEST_SEEDS,
    TRAINING_DURATION,
    VALIDATION_SEEDS,
    loaded_arm,
    write_csv,
)

# isort: on
import functools
import itertools
import json
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

from residual_arm import meta
from residual_arm.controllers import ComputedTorque
from residual_arm.data import samples
from residual_arm.delay import (
    DelayedComputedTorque,
    DelayedLoadEstimation,
    DelayedObserver,
    DelayedOnline,
)
from residual_arm.learned import LastLayer, OnlineSettings
from residual_arm.model import NOMINAL, TRUE_ARM, Dynamics, with_load
from residual_arm.network import Ensemble, NetworkSettings
from residual_arm.payload import EstimatorSettings
from residual_arm.physics import FilterSettings, PhysicsController
from residual_arm.simulate import Unstable, metrics, simulate
from residual_arm.trajectory import random_trajectory

PART2 = RESULTS / "part2"
CACHE = RESULTS / "cache" / "loads"
DELAY = TRUE_ARM.delay_steps

TEST_LOADS = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0]  # kg
TUNING_LOADS = [0.0, 1.0, 2.0]  # the range of the training loads
TUNING_SEEDS = VALIDATION_SEEDS[:4]
TUNING_DURATION = 6.0  # seconds
TRAINING_SEEDS = range(10)
SECONDS = [5, 10, 20, 40, 80, 160]
CHECKED = [20, 160]  # sizes of the checks
MAX_LOAD = 2.0  # kg, largest training load
FRICTION = (0.5, 2.0)  # range of the friction factor in training
COLLECTING_BANDWIDTH = 40.0  # computed torque that records the training motion

SCREENING, REFINING = 90, 60
SPREAD = (0.15, 0.02)
EXTRA_DELAY, EXTRA_COST = 2, 1.1  # as for the map of delay and noise
LOST = 0.5  # rad
SATURATED = 0.1
SEARCHES = [5, 6, 7]  # random seeds of the search; the first one gives the results

PLAIN_NETWORKS = [
    NetworkSettings(width=w, weight_decay=d, steps=s)
    for w, d, s in itertools.product([32, 64], [0.01, 0.1, 1.0], [100, 1000])
]
META_NETWORKS = [
    meta.MetaSettings(width=w, support=k, steps=s)
    for w, k, s in itertools.product([32, 64], [2, 8, 32], [300, 2000])
]

RANGES = {  # searched on a logarithmic scale
    "bandwidth": (10.0, 120.0),
    "memory": (0.002, 2.0),
    "prior": (1e-3, 1e3),  # of the learned features
    "constant_prior": (1e-4, 100.0),  # of the constant, which is all the observer has
    "noise": (0.03, 10.0),
    "load_memory": (0.005, 20.0),
    "load_std": (1e-3, 30.0),
    "offset_memory": (0.002, 2.0),
    "offset_std": (0.01, 100.0),
    "net_std": (1e-3, 3.0),
}
CHOICES = {
    "window": [2, 5, 10, 20],
    "knows_delay": [False, True],
    "network": list(range(12)),
}
START = {
    "bandwidth": 40.0,
    "memory": 0.02,
    "prior": 1.0,
    "constant_prior": 1e-3,
    "noise": 0.3,
    "load_memory": 0.5,
    "load_std": 1.0,
    "offset_memory": 0.02,
    "offset_std": 3.0,
    "net_std": 0.1,
    "window": 10,
    "knows_delay": False,
    "network": 0,
}
ONLINE = ["bandwidth", "memory", "constant_prior", "window", "knows_delay"]
PHYSICS = [
    "bandwidth",
    "window",
    "load_memory",
    "load_std",
    "offset_memory",
    "offset_std",
    "knows_delay",
]
TUNED = {
    "computed_torque": ["bandwidth"],
    "adaptive": ["bandwidth", "memory", "noise", "window", "knows_delay"],
    "observer": ONLINE,
    "physics_observer": PHYSICS,
    "pooled": [*ONLINE, "prior", "network"],
    "meta": [*ONLINE, "prior", "network"],
    "physics_net": [*PHYSICS, "net_std", "network"],
}
LEARNED = ["pooled", "meta", "physics_net"]
ONE_LOAD = {"pooled_one": "pooled", "meta_one": "meta"}  # trained on 1 kg only


def training_arm(seed, one_load):
    """The arm of one training motion: its own load and friction, or the 1 kg load."""
    if one_load:
        return loaded_arm(1.0, seed)
    rng = np.random.default_rng([seed, 23])
    arm = loaded_arm(rng.uniform(0.0, MAX_LOAD), seed)
    factor = rng.uniform(*FRICTION)
    return replace(
        arm,
        coulomb=tuple(factor * c for c in arm.coulomb),
        viscous=tuple(factor * v for v in arm.viscous),
    )


@functools.cache
def training_run(seed, one_load):
    """One recorded training motion."""
    trajectory = random_trajectory(seed, TRAINING_DURATION)
    controller = ComputedTorque(COLLECTING_BANDWIDTH)
    return simulate(controller, trajectory, training_arm(seed, one_load), seed)


@functools.cache
def training_samples(seed, one_load, lag, rest):
    """Inputs and targets of one training motion.

    With rest the model that the targets are measured from carries the load of the motion.
    """
    model = NOMINAL
    if rest:
        arm = training_arm(seed, one_load)
        model = with_load(NOMINAL, arm.load_mass, arm.load_com)
    return samples(training_run(seed, one_load), Dynamics(model), lag=lag)


@functools.lru_cache(maxsize=64)
def train(name, network, training_seed, seconds, lag):
    """The network of one learned controller."""
    first = 10000 + 100 * training_seed
    one_load = name in ONE_LOAD
    kind = ONE_LOAD.get(name, name)
    motions = [
        training_samples(s, one_load, lag, kind == "physics_net")
        for s in range(first, first + round(seconds / TRAINING_DURATION))
    ]
    if kind == "meta":
        return meta.train(motions, META_NETWORKS[network], seed=training_seed)
    inputs, targets = map(np.concatenate, zip(*motions, strict=True))
    return Ensemble(inputs, targets, PLAIN_NETWORKS[network], members=1, seed=training_seed)


def build(name, chosen, training_seed=DEVELOPMENT, seconds=SECONDS[-1], train=train):
    """A controller from its tuned settings. train gives the network of a learned one."""
    kind = ONE_LOAD.get(name, name)
    bandwidth = chosen["bandwidth"]
    lag = DELAY if chosen.get("knows_delay") else 0
    if kind == "computed_torque":
        return DelayedComputedTorque(bandwidth, 0)
    if kind == "adaptive":
        estimator = EstimatorSettings(
            chosen["window"], chosen["memory"], chosen["noise"], 2.0, 0.05, lag
        )
        return DelayedLoadEstimation(bandwidth, estimator)
    ensemble = None
    if kind in LEARNED:
        ensemble = train(name, chosen["network"], training_seed, seconds, lag)
    if kind in ("physics_observer", "physics_net"):
        keys = ["window", "load_memory", "load_std", "offset_memory", "offset_std"]
        keys += ["net_std"] if kind == "physics_net" else []
        settings = FilterSettings(**{key: chosen[key] for key in keys})
        return PhysicsController(bandwidth, lag, settings, ensemble)
    settings = OnlineSettings(chosen["window"], chosen["memory"], chosen["constant_prior"])
    if kind == "observer":
        return DelayedObserver(bandwidth, lag, settings)
    controller = DelayedOnline(bandwidth, lag, settings, ensemble)
    layer = ensemble.last_layer(0)
    prior = np.full(len(layer), chosen["prior"])
    prior[-1] = chosen["constant_prior"]
    controller.regression = LastLayer(layer, settings, prior)
    return controller


@functools.cache
def motion(seed, duration):
    return random_trajectory(seed, duration)


def track(controller, load, seed, delay=DELAY, duration=DURATION, max_error=np.inf):
    """Errors of one motion. Unstable: a joint far off, or torque long at its limit."""
    arm = replace(loaded_arm(load, seed), delay_steps=delay)
    trajectory = motion(seed, duration)
    try:
        run = simulate(controller, trajectory, arm, seed, max_error=max_error)
    except Unstable:
        return {"hand_rms_mm": np.nan, "hand_max_mm": np.nan, "saturated": np.nan, "unstable": 1}
    values = metrics(run, trajectory)
    row = {k: values[k] for k in ("hand_rms_mm", "hand_max_mm", "saturated")}
    lost = np.abs(run.q - trajectory.q).max() > LOST
    return {**row, "unstable": int(lost or row["saturated"] > SATURATED)}


def development_error(controller, delay, limit=np.inf):
    """Mean hand error on the development motions, infinite if one of them is unstable.

    Stops as soon as the mean is sure to pass the limit and returns what is certain so far.
    """
    total, count = 0.0, len(TUNING_LOADS) * len(TUNING_SEEDS)
    for seed, load in itertools.product(TUNING_SEEDS, TUNING_LOADS):
        row = track(controller, load, seed, delay, TUNING_DURATION, LOST)
        if row["unstable"]:
            return np.inf
        total += row["hand_rms_mm"]
        if total / count > limit:
            break
    return total / count


def candidate(name, point):
    """Settings from a point of the unit cube, one coordinate for each entry of START."""
    chosen = {}
    for key, u in zip(START, point, strict=True):
        if key in RANGES:
            low, high = np.log(RANGES[key])
            value = float(f"{np.exp(low + u * (high - low)):.4g}")
        else:
            value = CHOICES[key][min(int(u * len(CHOICES[key])), len(CHOICES[key]) - 1)]
        if key in TUNED[name]:
            chosen[key] = value
    return chosen


def position_of(settings):
    point = []
    for key, value in settings.items():
        if key in RANGES:
            low, high = np.log(RANGES[key])
            point.append((np.log(value) - low) / (high - low))
        else:
            point.append((CHOICES[key].index(value) + 0.5) / len(CHOICES[key]))
    return np.array(point)


class Search:
    """Random search, then trials near the best one so far, with a shrinking spread."""

    def __init__(self, name):
        self.name = name
        self.best, self.chosen, self.rows = np.inf, None, []

    def trial(self, settings, kind):
        """The score is the error, or that with 4 ms more delay over 1.1 if larger."""
        controller = build(self.name, settings)
        value = development_error(controller, DELAY, self.best)
        if value <= self.best and np.isfinite(value):
            longer = development_error(controller, DELAY + EXTRA_DELAY, EXTRA_COST * self.best)
            value = max(value, longer / EXTRA_COST)
        if value < self.best:
            self.best, self.chosen = value, settings
        self.rows.append(
            {
                "controller": self.name,
                "trial": len(self.rows),
                "kind": kind,
                **{key: settings.get(key, "") for key in START},
                "score_mm": round(float(value), 4),
                "best_so_far": int(value == self.best),
            }
        )

    def run(self, seed):
        rng = np.random.default_rng(seed)
        screening = rng.uniform(size=(SCREENING, len(START)))
        screening[0] = position_of(START)
        for point in screening:
            self.trial(candidate(self.name, point), "random")
        for spread in np.geomspace(*SPREAD, REFINING):
            best = {**START, **self.chosen}
            step = spread * rng.standard_normal(len(START))
            point = np.clip(position_of(best) + step, 0.0, 1.0)
            # The network is one of a list without order, so it is changed now and then.
            step_network = rng.uniform() < 0.1
            chosen = candidate(self.name, point)
            if "network" in chosen:
                chosen["network"] = int(rng.integers(12)) if step_network else best["network"]
            self.trial(chosen, "near")


def cached(path, function):
    """The content of a cache file, computed and written in one step if it is not there."""
    if not path.exists():
        content = function()
        part = path.with_suffix(".part")
        part.write_text(json.dumps(content))
        part.rename(path)
        print("finished", path.stem, flush=True)
    return json.loads(path.read_text())


def search_job(job):
    name, seed = job

    def run():
        search = Search(name)
        search.run(seed)
        return {"chosen": search.chosen, "best": search.best, "rows": search.rows}

    return cached(CACHE / f"search-{name}-{seed}.json", run)


def exchange_job(job):
    """Every controller tries the settings it shares with the best of each other one."""
    name, seed, found = job

    def run():
        search = Search(name)
        own = found[name]
        search.best, search.chosen, search.rows = own["best"], own["chosen"], own["rows"]
        start = own["chosen"]
        for other, result in found.items():
            if other == name:
                continue
            shared = {k: v for k, v in result["chosen"].items() if k in start and k != "network"}
            search.trial({**start, **shared}, "exchange")
        chosen = {**search.chosen, "development_mm": round(float(search.best), 4)}
        return {"chosen": chosen, "rows": search.rows}

    return cached(CACHE / f"exchange-{name}-{seed}.json", run)


def tune():
    jobs = [(name, seed) for seed in SEARCHES for name in TUNED]
    found = dict(zip(jobs, parallel(search_job, jobs), strict=True))
    second = [(name, seed, {other: found[other, seed] for other in TUNED}) for name, seed in jobs]
    results = dict(zip(jobs, parallel(exchange_job, second), strict=True))
    write_csv(
        PART2 / "loads_tuning.csv",
        [{"search": seed, **row} for (_, seed), r in results.items() for row in r["rows"]],
    )
    settings = {
        str(seed): {name: results[name, seed]["chosen"] for name in TUNED} for seed in SEARCHES
    }
    (PART2 / "loads_settings.json").write_text(json.dumps(settings, indent=1) + "\n")


def read_settings_of(search):
    return json.loads((PART2 / "loads_settings.json").read_text())[str(search)]


def test_job(job):
    """All test motions and loads of one controller and, if it learns, one network."""
    setup, search, name, training_seed, seconds = job

    def run():
        settings = read_settings_of(search)
        chosen = dict(settings[ONE_LOAD.get(name, name)])
        if setup == "same bandwidth":
            chosen["bandwidth"] = settings["observer"]["bandwidth"]
        learns = training_seed is not None
        controller = build(name, chosen, *((training_seed, seconds) if learns else ()))
        rows = []
        for load, seed in itertools.product(TEST_LOADS, TEST_SEEDS):
            row = track(controller, load, seed)
            rows.append(
                {
                    "setup": setup,
                    "search": search,
                    "controller": name,
                    "seconds": seconds if learns else "",
                    "training_seed": training_seed if learns else "",
                    "load": load,
                    "motion": seed,
                    **{k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()},
                }
            )
        return rows

    stem = f"test-{setup.replace(' ', '_')}-{search}-{name}-{training_seed}-{seconds}"
    return cached(CACHE / f"{stem}.json", run)


def test_jobs():
    """(setup, search, controller, training seed, seconds) of every test job."""
    main = SEARCHES[0]
    jobs = []
    for name in [*TUNED, *ONE_LOAD]:
        if ONE_LOAD.get(name, name) in LEARNED:
            jobs += [("tuned", main, name, t, s) for s in SECONDS for t in TRAINING_SEEDS]
        else:
            jobs.append(("tuned", main, name, None, 0))
    checks = [("same bandwidth", main)] + [("tuned", search) for search in SEARCHES[1:]]
    for setup, search in checks:
        for name in TUNED:
            if name in LEARNED:
                jobs += [(setup, search, name, t, s) for s in CHECKED for t in TRAINING_SEEDS]
            else:
                jobs.append((setup, search, name, None, 0))
    return jobs


def test():
    write_csv(PART2 / "loads.csv", [r for rows in parallel(test_job, test_jobs()) for r in rows])


def parallel(function, jobs):
    with Pool() as pool:
        return pool.map(function, jobs, chunksize=1)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    PART2.mkdir(parents=True, exist_ok=True)
    {"tune": tune, "test": test}[sys.argv[1]]()
