"""The map of actuator delay and sensor noise (docs/plan2.md, milestone 5).

In every cell of the map each controller is tuned with the same number of trials on
development motions and then run once on the test motions. Stages, each saved per cell
in results/cache/ so that a stopped run can resume:

    python scripts/delay_noise.py tune     # results/part2/delay_noise_tuning.csv, _settings.json
    python scripts/delay_noise.py test     # results/part2/delay_noise.csv
    python scripts/delay_noise.py margin   # results/part2/delay_margin.csv
"""

# isort: off
from common import (
    DEVELOPMENT,
    DURATION,
    RESULTS,
    TEST_SEEDS,
    TRAINING_DURATION,
    TRAINING_LOAD,
    VALIDATION_SEEDS,
    loaded_arm,
    write_csv,
)

# isort: on
import csv
import functools
import itertools
import json
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

from residual_arm.data import samples
from residual_arm.delay import (
    DelayedComputedTorque,
    DelayedLoadEstimation,
    DelayedObserver,
    DelayedOnline,
)
from residual_arm.learned import OnlineSettings
from residual_arm.model import DT
from residual_arm.network import Ensemble, NetworkSettings
from residual_arm.payload import EstimatorSettings
from residual_arm.simulate import Unstable, metrics, simulate
from residual_arm.trajectory import random_trajectory

PART2 = RESULTS / "part2"
CACHE = RESULTS / "cache" / "delay_noise"
DELAYS = [1, 2, 4, 6, 10]  # control steps of 2 ms
NOISES = [1, 3, 10, 30]  # times the noise of the first part
CELLS = list(itertools.product(DELAYS, NOISES))

TUNING_LOADS = [1.0, 1.5]  # kg, as in the first part; 2 kg is never seen before the test
TUNING_SEEDS = VALIDATION_SEEDS[:4]
TEST_LOADS = [1.0, 2.0]
TRAINING_SEEDS = range(10)
SECONDS = 160  # training motion of the learned controllers
SHORT_SECONDS = 20  # also tested for the combinations, with the settings for 160 s

TRIALS, SCREENING, ROUND = 48, 32, 8
EXTRA_DELAY, EXTRA_COST = 2, 1.1  # robustness: 4 ms more may cost at most 10 %
LOST = 0.5  # rad, a joint this far from the reference counts as unstable
SATURATED = 0.1  # so does torque at a limit for this share of the time
MAX_MARGIN = 20  # control steps

NETWORK = NetworkSettings(width=64, weight_decay=1.0, steps=100)  # tuned in the first part
RANGES = {  # searched on a logarithmic scale
    "bandwidth": (10.0, 120.0),
    "memory": (0.005, 2.0),
    "prior": (1e-3, 100.0),
    "noise": (0.03, 10.0),
}
CHOICES = {
    "window": [5, 10, 20, 40],
    "data_window": [10, 20, 50, 100],
    "knows_delay": [False, True],
}
# The settings that are tuned. The first trial has the values of the first part.
START = {
    "bandwidth": 40.0,
    "memory": 0.02,
    "prior": 1e-3,
    "noise": 0.3,
    "window": 10,
    "data_window": 10,
    "knows_delay": False,
}
OBSERVER = ["bandwidth", "memory", "prior", "window"]
TUNED = {
    "computed_torque": ["bandwidth"],
    "adaptive": ["bandwidth", "memory", "noise", "window", "knows_delay"],
    "observer": OBSERVER,
    "observer_delay": OBSERVER,
    "residual": ["bandwidth", "data_window"],
    "combined": [*OBSERVER, "data_window"],
    "combined_delay": [*OBSERVER, "data_window"],
    "online": [*OBSERVER, "data_window", "knows_delay"],
}
LEARNED = ["residual", "combined", "combined_delay", "online"]


def cell_arm(load, seed, delay, noise):
    """The true arm of the first part with another delay and noise."""
    arm = loaded_arm(load, seed)
    return replace(
        arm, delay_steps=delay, noise_q=noise * arm.noise_q, noise_qd=noise * arm.noise_qd
    )


def assumed_delay(name, chosen, delay):
    """The delay the controller believes in. The plain observer and combination ignore it."""
    if name in ("observer", "combined"):
        return 0
    return delay if chosen.get("knows_delay", True) else 0


class TrainingData:
    """Training motions of one cell and training seed, recorded once.

    The arm carries the 1 kg load and is tracked by computed torque with the bandwidth
    tuned for the cell.
    """

    def __init__(self, delay, noise, bandwidth, training_seed, seconds=SECONDS):
        self.seed = training_seed
        first = 10000 + 100 * training_seed
        controller = DelayedComputedTorque(bandwidth, delay)
        self.runs = [
            simulate(
                controller,
                random_trajectory(s, TRAINING_DURATION),
                cell_arm(TRAINING_LOAD, s, delay, noise),
                s,
            )
            for s in range(first, first + round(seconds / TRAINING_DURATION))
        ]
        self.ensembles = {}

    def ensemble(self, window, lag):
        if (window, lag) not in self.ensembles:
            parts = [samples(run, window=window, lag=lag) for run in self.runs]
            inputs, targets = map(np.concatenate, zip(*parts, strict=True))
            self.ensembles[window, lag] = Ensemble(inputs, targets, NETWORK, seed=self.seed)
        return self.ensembles[window, lag]


def build(name, chosen, delay, data=None):
    """A controller from its tuned settings. data is needed by the learned ones."""
    lag = assumed_delay(name, chosen, delay)
    bandwidth = chosen["bandwidth"]
    ensemble = data.ensemble(chosen["data_window"], lag) if name in LEARNED else None
    if name in ("computed_torque", "residual"):
        return DelayedComputedTorque(bandwidth, lag, ensemble)
    if name == "adaptive":
        estimator = EstimatorSettings(
            chosen["window"], chosen["memory"], chosen["noise"], 2.0, 0.05, lag
        )
        return DelayedLoadEstimation(bandwidth, estimator)
    settings = OnlineSettings(chosen["window"], chosen["memory"], chosen["prior"])
    if name == "online":
        return DelayedOnline(bandwidth, lag, settings, ensemble)
    return DelayedObserver(bandwidth, lag, settings, ensemble)


@functools.cache
def motion(seed):
    return random_trajectory(seed, DURATION)


def track(controller, load, seed, delay, noise):
    """Hand errors of one motion. Both are NaN if the arm lost the reference."""
    arm = cell_arm(load, seed, delay, noise)
    try:
        run = simulate(controller, motion(seed), arm, seed, max_error=LOST)
    except Unstable:
        return {"hand_rms_mm": np.nan, "hand_max_mm": np.nan, "saturated": np.nan, "unstable": 1}
    values = metrics(run, motion(seed))
    row = {k: values[k] for k in ("hand_rms_mm", "hand_max_mm", "saturated")}
    return {**row, "unstable": int(row["saturated"] > SATURATED)}


def development_error(controller, delay, noise):
    """Mean hand error on the development motions, infinite if one of them is unstable."""
    errors = []
    for load, seed in itertools.product(TUNING_LOADS, TUNING_SEEDS):
        row = track(controller, load, seed, delay, noise)
        if row["unstable"]:
            return np.inf
        errors.append(row["hand_rms_mm"])
    return float(np.mean(errors))


def candidate(name, position):
    """Settings from a point of the unit cube, one coordinate for each entry of START."""
    chosen = {}
    for key, u in zip(START, position, strict=True):
        if key in RANGES:
            low, high = np.log(RANGES[key])
            value = float(f"{np.exp(low + u * (high - low)):.4g}")
        else:
            value = CHOICES[key][min(int(u * len(CHOICES[key])), len(CHOICES[key]) - 1)]
        if key in TUNED[name]:
            chosen[key] = value
    return chosen


def position_of(settings):
    """The point of the unit cube that gives these settings."""
    point = []
    for key, value in settings.items():
        if key in RANGES:
            low, high = np.log(RANGES[key])
            point.append((np.log(value) - low) / (high - low))
        else:
            point.append((CHOICES[key].index(value) + 0.5) / len(CHOICES[key]))
    return np.array(point)


def search(name, delay, noise, data):
    """Random search, then two rounds around the best trial so far, then the robustness rule.

    The random points are the same for every controller and cell, so controllers that
    share a setting try the same values of it. Returns the chosen settings and all trials.
    """
    rng = np.random.default_rng(5)
    screening = rng.uniform(size=(SCREENING, len(START)))
    steps = rng.standard_normal((TRIALS - SCREENING, len(START)))
    screening[0] = position_of(START)
    points, errors = [], []
    for trial in range(TRIALS):
        if trial < SCREENING:
            point = screening[trial]
        else:
            if (trial - SCREENING) % ROUND == 0:
                centre = points[int(np.argmin(errors))]
                spread = 0.12 if trial < SCREENING + ROUND else 0.06
            point = np.clip(centre + spread * steps[trial - SCREENING], 0.0, 1.0)
        points.append(point)
        controller = build(name, candidate(name, point), delay, data)
        errors.append(development_error(controller, delay, noise))

    chosen, delayed = None, {}
    for trial in np.argsort(errors, kind="stable"):
        if not np.isfinite(errors[trial]):
            break
        controller = build(name, candidate(name, points[trial]), delay, data)
        delayed[trial] = development_error(controller, delay + EXTRA_DELAY, noise)
        if delayed[trial] <= EXTRA_COST * errors[trial]:
            chosen = int(trial)
            break
    if chosen is None:
        raise RuntimeError(f"no robust setting for {name} at delay {delay}, noise {noise}")
    rows = [
        {
            "delay_ms": round(1000 * DT * delay),
            "noise": noise,
            "controller": name,
            "trial": trial,
            **{key: candidate(name, point).get(key, "") for key in START},
            "hand_rms_mm": round(errors[trial], 4),
            "hand_rms_mm_longer_delay": round(delayed[trial], 4) if trial in delayed else "",
            "chosen": int(trial == chosen),
        }
        for trial, point in enumerate(points)
    ]
    settings = candidate(name, points[chosen])
    return {**settings, "development_mm": round(errors[chosen], 4)}, rows


def key_of(delay, noise):
    return f"{round(1000 * DT * delay)} ms, noise x{noise}"


def tune_cell(job):
    delay, noise = job
    path = CACHE / f"tune-{delay}-{noise}.json"
    if not path.exists():
        chosen, rows = {}, []
        chosen["computed_torque"], rows = search("computed_torque", delay, noise, None)
        data = TrainingData(delay, noise, chosen["computed_torque"]["bandwidth"], DEVELOPMENT)
        for name in TUNED:
            if name != "computed_torque":
                chosen[name], more = search(name, delay, noise, data)
                rows += more
        save(path, {"chosen": chosen, "rows": rows})
    return json.loads(path.read_text())


def save(path, content):
    """Write a cache file in one step, so that a stopped run leaves no half file behind."""
    part = path.with_suffix(".part")
    part.write_text(json.dumps(content))
    part.rename(path)
    print("finished", path.stem, flush=True)


def tune():
    results = parallel(tune_cell, CELLS)
    write_csv(PART2 / "delay_noise_tuning.csv", [r for result in results for r in result["rows"]])
    settings = {key_of(*cell): r["chosen"] for cell, r in zip(CELLS, results, strict=True)}
    (PART2 / "delay_noise_settings.json").write_text(json.dumps(settings, indent=1) + "\n")


def read_chosen(delay, noise):
    settings = json.loads((PART2 / "delay_noise_settings.json").read_text())
    return settings[key_of(delay, noise)]


def fixed_settings(name):
    """The settings of the first part, for the runs without tuning in the cell."""
    return {key: START[key] for key in TUNED[name]}


def test_controllers(delay, noise, training_seed, seconds):
    """(setup, name, controller) for one test job. training_seed is None without learning."""
    chosen = read_chosen(delay, noise)
    if training_seed is None:
        for name in TUNED:
            if name not in LEARNED:
                yield "tuned", name, build(name, chosen[name], delay)
        for name in ("computed_torque", "adaptive", "observer"):
            yield "first part", name, build(name, fixed_settings(name), delay)
        return
    bandwidth = chosen["computed_torque"]["bandwidth"]
    data = TrainingData(delay, noise, bandwidth, training_seed, seconds)
    for name in LEARNED if seconds == SECONDS else ["combined", "combined_delay"]:
        yield "tuned", name, build(name, chosen[name], delay, data)
    if seconds == SECONDS:
        yield "first part", "combined", build("combined", fixed_settings("combined"), delay, data)


def rounded(row):
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}


def test_job(job):
    delay, noise, training_seed, seconds = job
    path = CACHE / f"test-{delay}-{noise}-{training_seed}-{seconds}.json"
    if not path.exists():
        rows = [
            rounded(
                {
                    "delay_ms": round(1000 * DT * delay),
                    "noise": noise,
                    "setup": setup,
                    "controller": name,
                    "seconds": "" if training_seed is None else seconds,
                    "training_seed": "" if training_seed is None else training_seed,
                    "load": load,
                    "motion": seed,
                    **track(controller, load, seed, delay, noise),
                }
            )
            for setup, name, controller in test_controllers(delay, noise, training_seed, seconds)
            for load in TEST_LOADS
            for seed in TEST_SEEDS
        ]
        save(path, rows)
    return json.loads(path.read_text())


def test():
    jobs = [(*cell, None, 0) for cell in CELLS]
    learned = itertools.product((SECONDS, SHORT_SECONDS), TRAINING_SEEDS, CELLS)
    jobs += [(*cell, seed, seconds) for seconds, seed, cell in learned]
    write_csv(PART2 / "delay_noise.csv", [r for rows in parallel(test_job, jobs) for r in rows])


def margin_job(job):
    """How much longer the delay can get before a development motion is unstable."""
    delay, noise = job
    path = CACHE / f"margin-{delay}-{noise}.json"
    if not path.exists():
        chosen = read_chosen(delay, noise)
        data = TrainingData(delay, noise, chosen["computed_torque"]["bandwidth"], DEVELOPMENT)
        rows = []
        for name in TUNED:
            controller = build(name, chosen[name], delay, data)
            for extra in range(1, MAX_MARGIN + 1):
                if not np.isfinite(development_error(controller, delay + extra, noise)):
                    break
            else:
                extra = MAX_MARGIN + 1
            rows.append(
                {
                    "delay_ms": round(1000 * DT * delay),
                    "noise": noise,
                    "controller": name,
                    "stable_up_to_ms": round(1000 * DT * (delay + extra - 1)),
                }
            )
        save(path, rows)
    return json.loads(path.read_text())


def margin():
    write_csv(PART2 / "delay_margin.csv", [r for rows in parallel(margin_job, CELLS) for r in rows])


def parallel(function, jobs):
    with Pool() as pool:
        return pool.map(function, jobs, chunksize=1)


def read_rows(name):
    with (PART2 / name).open() as file:
        return list(csv.DictReader(file))


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    PART2.mkdir(parents=True, exist_ok=True)
    {"tune": tune, "test": test, "margin": margin}[sys.argv[1]]()
