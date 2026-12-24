"""Choose the feedback gain and the estimator settings on development conditions.

Gain: one bandwidth for all controllers, chosen for computed torque with 1 kg on the
validation motions. Among the bandwidths whose error and torque roughness grow by
less than 10 % when the actuator delay is tripled, take the one with the lowest error.

Estimator: grid search on the validation motions with 1 kg, 1.5 kg, and 1.5 kg
picked up half-way. The lowest mean hand error wins.
"""

import itertools
import json
from dataclasses import asdict, replace

import numpy as np
from common import (
    DURATION,
    RESULTS,
    SETTINGS,
    VALIDATION_SEEDS,
    loaded_arm,
    run_parallel,
    write_csv,
)

from residual_arm.controllers import AdaptiveComputedTorque, ComputedTorque
from residual_arm.payload import EstimatorSettings
from residual_arm.simulate import metrics, simulate
from residual_arm.trajectory import random_trajectory

BANDWIDTHS = [10, 15, 20, 30, 40, 50, 60, 80, 100]  # rad/s
GRID = {
    "window": [5, 10],
    "memory": [0.02, 0.05, 0.1, 0.2, 0.5],
    "noise": [0.3, 1.0, 3.0],
    "prior_mass": [0.5, 2.0],
    "prior_moment": [0.02, 0.05, 0.1, 0.2],
    "lag": [0],
}
# Coarser searches showed that an assumed delay (lag) of 2 steps, windows of 20 steps,
# noise scales above 3 and memories above 0.5 s did not help.
CONDITIONS = ["1 kg", "1.5 kg", "picked up"]


def gain_job(job):
    bandwidth, delay_factor, seed = job
    motion = random_trajectory(seed, DURATION)
    arm = loaded_arm(1.0, seed)
    arm = replace(arm, delay_steps=delay_factor * arm.delay_steps)
    run = simulate(ComputedTorque(bandwidth), motion, arm, seed)
    # Torque change from step to step, after the start, shows chattering.
    roughness = np.sqrt(np.mean(np.diff(run.torque[500:], axis=0) ** 2))
    return metrics(run, motion)["hand_rms_mm"], float(roughness)


def tune_gain():
    jobs = list(itertools.product(BANDWIDTHS, [1, 3], VALIDATION_SEEDS))
    values = np.array(run_parallel(gain_job, jobs))
    values = values.reshape(len(BANDWIDTHS), 2, len(VALIDATION_SEEDS), 2).mean(axis=2)
    rows = []
    for bandwidth, (normal, delayed) in zip(BANDWIDTHS, values, strict=True):
        rows.append(
            {
                "bandwidth": bandwidth,
                "hand_rms_mm": round(normal[0], 4),
                "roughness_nm": round(normal[1], 4),
                "hand_rms_mm_triple_delay": round(delayed[0], 4),
                "roughness_nm_triple_delay": round(delayed[1], 4),
                "robust": int(np.all(delayed < 1.1 * normal)),
            }
        )
    write_csv(RESULTS / "tuning_gain.csv", rows)
    best = min((r for r in rows if r["robust"]), key=lambda r: r["hand_rms_mm"])
    return best["bandwidth"]


def estimator_job(job):
    bandwidth, settings, condition, seed = job
    motion = random_trajectory(seed, DURATION)
    change = None
    if condition == "picked up":
        arm, change = loaded_arm(0.0, seed), (DURATION / 2, loaded_arm(1.5, seed))
    else:
        arm = loaded_arm(float(condition.split()[0]), seed)
    controller = AdaptiveComputedTorque(bandwidth, settings)
    return metrics(simulate(controller, motion, arm, seed, change), motion)["hand_rms_mm"]


def tune_estimator(bandwidth):
    settings = [
        EstimatorSettings(**dict(zip(GRID, values, strict=True)))
        for values in itertools.product(*GRID.values())
    ]
    jobs = [
        (bandwidth, s, c, seed) for s in settings for c in CONDITIONS for seed in VALIDATION_SEEDS
    ]
    values = np.array(run_parallel(estimator_job, jobs))
    values = values.reshape(len(settings), len(CONDITIONS), len(VALIDATION_SEEDS)).mean(axis=2)
    rows = []
    for s, errors in zip(settings, values, strict=True):
        row = asdict(s)
        for condition, error in zip(CONDITIONS, errors, strict=True):
            row[f"hand_rms_mm ({condition})"] = round(float(error), 4)
        row["mean"] = round(float(errors.mean()), 4)
        rows.append(row)
    write_csv(RESULTS / "tuning_estimator.csv", rows)
    best = int(np.argmin(values.mean(axis=1)))
    print(rows[best])
    return settings[best]


def main():
    bandwidth = tune_gain()
    print("bandwidth", bandwidth)
    estimator = tune_estimator(bandwidth)
    chosen = {"bandwidth": bandwidth, "estimator": asdict(estimator)}
    SETTINGS.write_text(json.dumps(chosen, indent=2) + "\n")
    print(chosen)


if __name__ == "__main__":
    main()
