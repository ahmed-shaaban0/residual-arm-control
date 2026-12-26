"""The experiments: every controller on the test motions under every condition.

Data: the learned controllers are trained on 5 to 160 s of motion with the 1 kg load,
with ten training seeds. Load: 0 to 3 kg. Change: at half time a load is picked up or
dropped, or friction doubles. Unfamiliar motion: faster, or in a region outside the
training motions. The classical controllers are also run without friction.

One cell is all runs of one ensemble (or of the classical controllers). Each cell is
saved in results/cache/ and skipped if it is already there, so the script can resume.
It writes results/experiments.csv (one row per run) and results/change_curves.csv
(error over time around the changes, mean over motions, first training seed).
"""

# isort: off
from common import (
    DURATION,
    RESULTS,
    TEST_SEEDS,
    loaded_arm,
    read_settings,
    run_parallel,
    training_data,
    write_csv,
)

# isort: on
import csv
import functools
import hashlib
import json
from dataclasses import replace

import numpy as np
from tune_learned import LEARNED_SETTINGS, untrained, validation_disagreement
from tune_observer import OBSERVER_SETTINGS

from residual_arm.controllers import AdaptiveComputedTorque, ComputedTorque, PDGravity
from residual_arm.learned import (
    DisturbanceObserver,
    GatedResidualController,
    OnlineResidualController,
    OnlineSettings,
    ResidualController,
)
from residual_arm.model import DT, Q_HOME
from residual_arm.network import Ensemble, NetworkSettings
from residual_arm.payload import EstimatorSettings
from residual_arm.simulate import (
    hand_error,
    metrics,
    recovery_time,
    running_rms,
    simulate,
)
from residual_arm.trajectory import AMPLITUDE, hand_path, random_trajectory

SECONDS = [5, 10, 20, 40, 80, 160]
TRAINING_SEEDS = range(10)
CLASSICAL = ["pd", "computed_torque", "adaptive", "observer"]
LOADS = [0.0, 0.5, 1.0, 2.0, 3.0]  # kg
NO_FRICTION_LOADS = [0.0, 1.0, 2.0, 3.0]
SHAPES = ["circle", "eight"]

SWITCH = DURATION / 2
# name: (load before, load after, friction factor after, condition that has it from the start)
CHANGES = {
    "picked up": (0.0, 2.0, 1.0, "load 2"),
    "dropped": (2.0, 0.0, 1.0, "load 0"),
    "friction doubles": (1.0, 1.0, 2.0, "friction doubled"),
}
FASTER = 1.6
# Training motions keep joint 2 below 0.4 rad. These stay above 0.45 rad.
REGION_CENTER = Q_HOME + np.array([1.6, 1.1, 0.0, 0.8, 0.0, 0.8, 0.0])
REGION_AMPLITUDE = 0.5 * AMPLITUDE
CURVE_STRIDE = 10  # control steps between the points of the error curves


def settings():
    return {
        **read_settings(),
        **json.loads(LEARNED_SETTINGS.read_text()),
        "observer": json.loads(OBSERVER_SETTINGS.read_text()),
    }


def make_classical(name, chosen):
    bandwidth = chosen["bandwidth"]
    if name == "pd":
        return PDGravity(bandwidth)
    if name == "computed_torque":
        return ComputedTorque(bandwidth)
    if name == "observer":
        return DisturbanceObserver(bandwidth, OnlineSettings(**chosen["observer"]))
    return AdaptiveComputedTorque(bandwidth, EstimatorSettings(**chosen["estimator"]))


@functools.cache
def shape(name):
    return hand_path(name, DURATION)


@functools.cache
def motion_of(motion, kind):
    """Trajectory and seed of one test motion, of kind plain, faster or region."""
    if motion in SHAPES:
        return shape(motion), 3000 + SHAPES.index(motion)
    if kind == "faster":
        return random_trajectory(motion, DURATION, speed=FASTER), motion
    if kind == "region":
        return (
            random_trajectory(motion, DURATION, center=REGION_CENTER, amplitude=REGION_AMPLITUDE),
            motion,
        )
    return random_trajectory(motion, DURATION), motion


def rubbing(arm, factor):
    """The arm with its friction scaled."""
    return replace(
        arm,
        coulomb=tuple(factor * c for c in arm.coulomb),
        viscous=tuple(factor * v for v in arm.viscous),
    )


def conditions(classical):
    """(name, motions, kind of motion, arm of a seed, change of a seed) in running order."""

    def steady(load, friction=1.0):
        return lambda seed: rubbing(loaded_arm(load, seed), friction)

    for load in LOADS:
        yield f"load {load:g}", [*TEST_SEEDS, *SHAPES], "plain", steady(load), None
    yield "friction doubled", TEST_SEEDS, "plain", steady(1.0, 2.0), None
    for name, (before, after, friction, _) in CHANGES.items():
        yield name, TEST_SEEDS, "plain", steady(before), steady(after, friction)
    yield "faster", TEST_SEEDS, "faster", steady(1.0), None
    yield "new region", TEST_SEEDS, "region", steady(1.0), None
    if classical:
        for load in NO_FRICTION_LOADS:
            yield f"no friction {load:g}", TEST_SEEDS, "plain", steady(load, 0.0), None


def run_all(controller, classical, keep_curves):
    """All runs of one controller: a list of rows and the mean error curve of each change."""
    rows, errors, curves = [], {}, {}
    for condition, motions, kind, arm, after in conditions(classical):
        total = []
        for motion in motions:
            trajectory, seed = motion_of(motion, kind)
            change = (SWITCH, after(seed)) if after else None
            log = simulate(controller, trajectory, arm(seed), seed, change)
            error = hand_error(log, trajectory)
            errors[condition, motion] = error
            row = {"condition": condition, "motion": motion, **metrics(log, trajectory, error)}
            gate = getattr(controller, "mean_gate", "")
            row |= {"mean_gate": gate, "after_rms_mm": "", "after_max_mm": "", "recovery_s": ""}
            if condition in CHANGES:
                switch = round(SWITCH / DT)
                reference = errors[CHANGES[condition][3], motion]
                seconds = recovery_time(error, reference, switch)
                row["after_rms_mm"] = float(np.sqrt(np.mean(error[switch:] ** 2)))
                row["after_max_mm"] = float(error[switch:].max())
                # A run that never recovers counts with the whole time after the change.
                row["recovery_s"] = DURATION - SWITCH if seconds is None else seconds
                total.append(running_rms(error, 50) ** 2)
            rows.append({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
        if total and keep_curves:
            curves[condition] = np.sqrt(np.mean(total, axis=0))[::CURVE_STRIDE]
    return rows, curves


def controllers_of(seconds, training_seed, chosen):
    """The controllers of one cell. seconds is None for the classical ones."""
    bandwidth = chosen["bandwidth"]
    if seconds is None:
        for name in CLASSICAL:
            yield name, make_classical(name, chosen)
    elif seconds == 0:
        blank = untrained(None, seed=training_seed)
        online = OnlineSettings(**chosen["online_untrained"])
        yield "online_untrained", OnlineResidualController(bandwidth, blank, online)
    else:
        data = training_data(seconds, training_seed, bandwidth)
        network = NetworkSettings(**chosen["network"])
        ensemble = Ensemble(*data, network, seed=training_seed)
        scale = chosen["gate_factor"] * validation_disagreement(ensemble, bandwidth)
        yield "residual", ResidualController(bandwidth, ensemble)
        yield "gated", GatedResidualController(bandwidth, ensemble, scale)
        online = OnlineSettings(**chosen["online"])
        yield "online", OnlineResidualController(bandwidth, ensemble, online)


def cell(job):
    seconds, training_seed, chosen, path = job
    if path.exists():
        return
    rows, curve_rows = [], []
    for name, controller in controllers_of(seconds, training_seed, chosen):
        keep = training_seed == 0
        runs, curves = run_all(controller, seconds is None, keep)
        size = "" if seconds is None else seconds
        seed = "" if seconds is None else training_seed
        rows += [{"controller": name, "seconds": size, "training_seed": seed, **r} for r in runs]
        for condition, curve in curves.items():
            curve_rows += [
                {
                    "controller": name,
                    "seconds": size,
                    "condition": condition,
                    "time_s": round(k * CURVE_STRIDE * DT, 3),
                    "error_mm": round(float(value), 4),
                }
                for k, value in enumerate(curve)
            ]
    if curve_rows:
        write_csv(path.with_suffix(".curves"), curve_rows)
    # Written last and renamed, so that a stopped run leaves no half cell behind.
    write_csv(path.with_suffix(".part"), rows)
    path.with_suffix(".part").rename(path)
    print("finished", path.name, flush=True)


def read(paths):
    rows = []
    for path in paths:
        with path.open() as file:
            rows += list(csv.DictReader(file))
    return rows


def main():
    chosen = settings()
    digest = hashlib.sha256(json.dumps(chosen, sort_keys=True).encode()).hexdigest()[:8]
    cache = RESULTS / "cache" / f"experiments-{digest}"
    cache.mkdir(parents=True, exist_ok=True)
    sizes = [20, 160, 0, 5, 10, 40, 80]  # the sizes in the main tables first
    cells = [(None, 0)] + [(s, seed) for s in sizes for seed in TRAINING_SEEDS]
    jobs = [
        (s, seed, chosen, cache / ("classical.csv" if s is None else f"{s:03d}s-seed{seed}.csv"))
        for s, seed in cells
    ]
    run_parallel(cell, jobs)
    order = sorted((job[3] for job in jobs), key=lambda path: path.name)
    rows = read(order)
    write_csv(RESULTS / "experiments.csv", rows)
    curves = [p.with_suffix(".curves") for p in order]
    write_csv(RESULTS / "change_curves.csv", read(p for p in curves if p.exists()))
    print(f"wrote {len(rows)} runs")


if __name__ == "__main__":
    main()
