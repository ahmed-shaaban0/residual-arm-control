"""Choose the settings of the learned controllers on development conditions.

All networks here use the development training seed. Their errors are measured in
closed loop on the validation motions, averaged over 20 s and 80 s of training data.

Network: grid search on the plain residual with the 1 kg load.
Gate: the smallest scale that raises the error with the 1 kg load by at most 5 %
over the plain residual. Conditions with another load are not used: a larger
correction always helps there, so they would simply open the gate.
Online update: grid search on the three conditions used for the load estimator
(1 kg, 1.5 kg, and 1.5 kg picked up half-way). The same search is repeated with
features that were not trained, to see what the training adds.
"""

# isort: off
from common import (
    DEVELOPMENT,
    DURATION,
    RESULTS,
    VALIDATION_SEEDS,
    collect_data,
    loaded_arm,
    read_settings,
    run_parallel,
    training_data,
    write_csv,
)

# isort: on
import csv
import itertools
import json
from dataclasses import asdict

import numpy as np

from residual_arm.learned import (
    GatedResidualController,
    OnlineResidualController,
    OnlineSettings,
    ResidualController,
)
from residual_arm.network import Ensemble, NetworkSettings
from residual_arm.simulate import metrics, simulate
from residual_arm.trajectory import random_trajectory

SECONDS = [20, 80]
NETWORK_GRID = {
    "width": [16, 32, 64, 128],
    "weight_decay": [1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0],
    "steps": [100, 200, 300, 600, 1000, 3000],
}
GATE_GRID = [0.5, 1, 2, 4, 8, 16]  # times the 95 % point of the validation disagreement
GATE_COST = 1.05  # the gate may raise the error on familiar motion by this factor
ONLINE_GRID = {
    "memory": [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0],
    "prior": [1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0],
}
CONDITIONS = ["1 kg", "1.5 kg", "picked up"]
LEARNED_SETTINGS = RESULTS / "settings_learned.json"


def validation_disagreement(ensemble, bandwidth):
    """95 % point of the disagreement on validation motions with the training load."""
    inputs, _ = collect_data(VALIDATION_SEEDS, bandwidth)
    return float(np.quantile(ensemble.predict(inputs)[1], 0.95))


def track(controller, condition, seed):
    motion = random_trajectory(seed, DURATION)
    change = None
    if condition == "picked up":
        arm, change = loaded_arm(0.0, seed), (DURATION / 2, loaded_arm(1.5, seed))
    else:
        arm = loaded_arm(float(condition.split()[0]), seed)
    return metrics(simulate(controller, motion, arm, seed, change), motion)["hand_rms_mm"]


def network_job(job):
    bandwidth, settings, seconds = job
    ensemble = Ensemble(*training_data(seconds, DEVELOPMENT, bandwidth), settings)
    controller = ResidualController(bandwidth, ensemble)
    return np.mean([track(controller, "1 kg", seed) for seed in VALIDATION_SEEDS])


def tune_network(bandwidth):
    grid = [
        NetworkSettings(**dict(zip(NETWORK_GRID, values, strict=True)))
        for values in itertools.product(*NETWORK_GRID.values())
    ]
    jobs = [(bandwidth, s, seconds) for s in grid for seconds in SECONDS]
    values = np.array(run_parallel(network_job, jobs)).reshape(len(grid), len(SECONDS))
    rows = []
    for settings, errors in zip(grid, values, strict=True):
        row = asdict(settings)
        for seconds, error in zip(SECONDS, errors, strict=True):
            row[f"hand_rms_mm ({seconds} s)"] = round(float(error), 4)
        row["mean"] = round(float(errors.mean()), 4)
        rows.append(row)
    write_csv(RESULTS / "tuning_network.csv", rows)
    best = int(np.argmin(values.mean(axis=1)))
    print("network", rows[best], flush=True)
    return grid[best]


def gate_job(job):
    bandwidth, ensemble, scale, condition = job
    controller = GatedResidualController(bandwidth, ensemble, scale)
    return np.mean([track(controller, condition, seed) for seed in VALIDATION_SEEDS])


def online_job(job):
    bandwidth, ensemble, settings, condition = job
    controller = OnlineResidualController(bandwidth, ensemble, settings)
    return np.mean([track(controller, condition, seed) for seed in VALIDATION_SEEDS])


def untrained(bandwidth=None, seed=0):
    """A network before training: random features and a last layer of zeros.

    Only the normalisation of the inputs and outputs comes from development data.
    """
    bandwidth = bandwidth or read_settings()["bandwidth"]
    inputs, targets = training_data(SECONDS[-1], DEVELOPMENT, bandwidth)
    blank = Ensemble(inputs, targets, NetworkSettings(steps=0), seed=seed)
    blank.weights[4][:] = 0.0
    blank.y_mean = np.zeros_like(blank.y_mean)
    return blank


def table(path, settings, values):
    """Save the errors per setting and condition and return the index of the best setting."""
    values = np.array(values).reshape(len(settings), len(SECONDS), len(CONDITIONS)).mean(axis=1)
    rows = []
    for setting, errors in zip(settings, values, strict=True):
        row = dict(setting)
        for condition, error in zip(CONDITIONS, errors, strict=True):
            row[f"hand_rms_mm ({condition})"] = round(float(error), 4)
        row["mean"] = round(float(errors.mean()), 4)
        rows.append(row)
    write_csv(path, rows)
    best = int(np.argmin(values.mean(axis=1)))
    print(path.name, rows[best], flush=True)
    return best


def main():
    bandwidth = read_settings()["bandwidth"]
    network = tune_network(bandwidth)
    ensembles = [
        Ensemble(*training_data(seconds, DEVELOPMENT, bandwidth), network) for seconds in SECONDS
    ]
    spread = [validation_disagreement(e, bandwidth) for e in ensembles]

    jobs = [
        (bandwidth, e, c * s, condition)
        for c in GATE_GRID
        for e, s in zip(ensembles, spread, strict=True)
        for condition in CONDITIONS
    ]
    gate_settings = [{"gate_factor": c} for c in GATE_GRID]
    table(RESULTS / "tuning_gate.csv", gate_settings, run_parallel(gate_job, jobs))
    plain = np.mean([network_job((bandwidth, network, seconds)) for seconds in SECONDS])
    with (RESULTS / "tuning_gate.csv").open() as file:
        errors = {
            float(r["gate_factor"]): float(r["hand_rms_mm (1 kg)"]) for r in csv.DictReader(file)
        }
    gate_factor = min(c for c in GATE_GRID if errors[c] <= GATE_COST * plain)
    print("gate factor", gate_factor, "ungated error", plain, flush=True)

    grid = [
        OnlineSettings(memory=memory, prior=prior)
        for memory, prior in itertools.product(*ONLINE_GRID.values())
    ]
    best = {}
    for name, models in [
        ("online", ensembles),
        ("online_untrained", [untrained(bandwidth)] * 2),
    ]:
        jobs = [(bandwidth, e, s, c) for s in grid for e in models for c in CONDITIONS]
        values = run_parallel(online_job, jobs)
        path = RESULTS / f"tuning_{name}.csv"
        best[name] = grid[table(path, [asdict(s) for s in grid], values)]

    chosen = {
        "network": asdict(network),
        "gate_factor": gate_factor,
        "online": asdict(best["online"]),
        "online_untrained": asdict(best["online_untrained"]),
    }
    LEARNED_SETTINGS.write_text(json.dumps(chosen, indent=2) + "\n")
    print(chosen)


if __name__ == "__main__":
    main()
