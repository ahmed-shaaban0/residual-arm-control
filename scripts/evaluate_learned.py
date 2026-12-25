"""First tracking results of the learned controllers on the test motions.

For every amount of training motion and every training seed, one ensemble is trained
with the 1 kg load and then run with all loads. Each such cell is saved in
results/cache/ and skipped if it is already there. online_untrained has no training
data: it is the online update on features that were never trained.

The script also checks the gate on the validation motions, at the training load, at
3 kg and on faster motions.
"""

# isort: off
from common import (
    DURATION,
    RESULTS,
    TEST_SEEDS,
    VALIDATION_SEEDS,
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

import numpy as np
from evaluate import LOADS, SHAPES
from tune_learned import LEARNED_SETTINGS, untrained, validation_disagreement

from residual_arm.learned import (
    GatedResidualController,
    OnlineResidualController,
    OnlineSettings,
    ResidualController,
)
from residual_arm.network import Ensemble, NetworkSettings
from residual_arm.simulate import metrics, simulate
from residual_arm.trajectory import hand_path, random_trajectory

SECONDS = [5, 10, 20, 40, 80, 160]
TRAINING_SEEDS = range(5)
FASTER = 1.6  # speed of the unfamiliar motions in the gate check
CHECKS = {"1 kg": (1.0, 1.0), "3 kg": (3.0, 1.0), "faster": (1.0, FASTER)}  # load, speed


def settings():
    return {**read_settings(), **json.loads(LEARNED_SETTINGS.read_text())}


@functools.cache
def shape(name):
    return hand_path(name, DURATION)


def run(controller, motion, load):
    if motion in SHAPES:
        trajectory, seed = shape(motion), 3000 + SHAPES.index(motion)
    else:
        trajectory, seed = random_trajectory(motion, DURATION), motion
    result = metrics(simulate(controller, trajectory, loaded_arm(load, seed), seed), trajectory)
    return {key: round(value, 4) for key, value in result.items()}


def cell(job):
    seconds, training_seed, chosen, path = job
    if path.exists():
        return
    bandwidth = chosen["bandwidth"]
    online = OnlineSettings(**chosen["online"])
    if seconds:
        data = training_data(seconds, training_seed, bandwidth)
        network = NetworkSettings(**chosen["network"])
        ensemble = Ensemble(*data, network, seed=training_seed)
        scale = chosen["gate_factor"] * validation_disagreement(ensemble, bandwidth)
        controllers = {
            "residual": ResidualController(bandwidth, ensemble),
            "gated": GatedResidualController(bandwidth, ensemble, scale),
            "online": OnlineResidualController(bandwidth, ensemble, online),
        }
    else:
        blank = untrained(None, seed=training_seed)
        online = OnlineSettings(**chosen["online_untrained"])
        controllers = {"online_untrained": OnlineResidualController(bandwidth, blank, online)}

    rows = []
    for name, controller in controllers.items():
        for load in LOADS:
            for motion in [*TEST_SEEDS, *SHAPES]:
                rows.append(
                    {
                        "controller": name,
                        "seconds": seconds,
                        "training_seed": training_seed,
                        "load_kg": load,
                        "motion": motion,
                        **run(controller, motion, load),
                        "mean_gate": "",
                    }
                )
                if name == "gated":
                    rows[-1]["mean_gate"] = round(float(controller.mean_gate), 4)

    checks = []
    if seconds:
        for condition, (load, speed) in CHECKS.items():
            for name in ["residual", "gated"]:
                errors, gates = [], []
                for seed in VALIDATION_SEEDS:
                    trajectory = random_trajectory(seed, DURATION, speed=speed)
                    arm = loaded_arm(load, seed)
                    log = simulate(controllers[name], trajectory, arm, seed)
                    errors.append(metrics(log, trajectory)["hand_rms_mm"])
                    if name == "gated":
                        gates.append(controllers[name].mean_gate)
                checks.append(
                    {
                        "controller": name,
                        "seconds": seconds,
                        "training_seed": training_seed,
                        "condition": condition,
                        "hand_rms_mm": round(float(np.mean(errors)), 4),
                        "mean_gate": round(float(np.mean(gates)), 4) if gates else "",
                    }
                )
        write_csv(path.with_suffix(".check"), checks)
    write_csv(path, rows)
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
    cache = RESULTS / "cache" / f"learned-{digest}"
    cache.mkdir(parents=True, exist_ok=True)
    jobs = [
        (seconds, seed, chosen, cache / f"{seconds:03d}s-seed{seed}.csv")
        for seconds in [0, *SECONDS]
        for seed in TRAINING_SEEDS
    ]
    run_parallel(cell, jobs)
    rows = read(job[3] for job in jobs)
    write_csv(RESULTS / "learned.csv", rows)
    write_csv(RESULTS / "gate_check.csv", read(j[3].with_suffix(".check") for j in jobs if j[0]))
    print(f"wrote {len(rows)} runs")


if __name__ == "__main__":
    main()
