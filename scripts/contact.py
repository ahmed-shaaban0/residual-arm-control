"""Contact detection (docs/plan2.md, milestone 7).

    python scripts/contact.py record  # motions with and without pushes, results/cache/contact/
    python scripts/contact.py tune    # results/part2/contact_tuning.csv, contact_settings.json
    python scripts/contact.py test    # results/part2/contact.csv, contact_rates.csv, curves
    python scripts/contact.py react   # results/part2/contact_reaction.csv
    python scripts/contact.py weak    # results/part2/contact_weak.csv
"""

# isort: off
from common import DEVELOPMENT, RESULTS, TEST_SEEDS, VALIDATION_SEEDS, loaded_arm, write_csv

# isort: on
import csv
import functools
import json
import sys
from multiprocessing import Pool

import loads
import numpy as np

from residual_arm import contact
from residual_arm.learned import DisturbanceObserver, OnlineSettings
from residual_arm.model import DT, TORQUE_LIMIT
from residual_arm.physics import FilterSettings
from residual_arm.simulate import simulate
from residual_arm.trajectory import hand_positions, random_trajectory

PART2 = RESULTS / "part2"
CACHE = RESULTS / "cache" / "contact"
DURATION = 10.0  # seconds per motion
WARM_UP = 2.0  # seconds that are not counted
PUSH_REPEATS = 8  # pushes per motion and load
PUSH_LOADS = [0.0, 1.0, 2.0]  # development
FORCE = (10.0, 40.0)  # N
WEAK_FORCE = (3.0, 10.0)  # N, added after the first test results
TEST_LOADS = [0.0, 1.0, 2.0, 3.0]
FREE = {"tune_free": (4000, 225), "calibration": (5000, 450), "test_free": (6000, 450)}
APART = round(1.0 / (contact.STRIDE * DT))  # samples; alarms within 1 s count once
PER_TEN = 600.0  # seconds, one false alarm in this time

SECONDS = 160  # training motion of the learned detectors
TRAINING_SEEDS = range(10)
SCREENING, REFINING = 60, 40
SPREAD = (0.15, 0.02)
SEARCHES = [5, 6, 7]  # random seeds of the search; the first one gives the results

GAPS = [0, 3, 12, 30, 60]  # samples
RANGES = {  # searched on a logarithmic scale
    "baseline": (0.02, 5.0),
    "gain": (3.0, 500.0),
    "memory": (0.002, 20.0),
    "noise": (0.03, 10.0),
    "load_memory": (0.005, 20.0),
    "load_std": (1e-3, 30.0),
    "offset_memory": (0.002, 2.0),
    "offset_std": (0.01, 100.0),
    "net_std": (1e-3, 3.0),
    "prior": (1e-3, 1e3),
    "constant_prior": (1e-4, 100.0),
}
CHOICES = {
    "use_baseline": [False, True],
    "gap": GAPS,
    "combine": ["max", "rms"],
    "window": list(contact.WINDOWS),
    "network": list(range(12)),
}
START = {
    "baseline": 0.3,
    "gain": 50.0,
    "memory": 0.5,
    "noise": 0.3,
    "load_memory": 1.0,
    "load_std": 1.0,
    "offset_memory": 0.1,
    "offset_std": 1.0,
    "net_std": 0.1,
    "prior": 1.0,
    "constant_prior": 1e-2,
    "use_baseline": True,
    "gap": 12,
    "combine": "max",
    "window": 16,
    "network": 5,
}
POST = ["use_baseline", "baseline", "gap", "combine"]
TEN = ["window", "load_memory", "load_std", "offset_memory", "offset_std"]
TUNED = {
    "momentum": ["gain", *POST],
    "momentum_plain": ["gain", "combine"],
    "observer": ["window", "memory", *POST],
    "observer_plain": ["window", "memory", "combine"],
    "load": ["window", "memory", "noise", *POST],
    "ten": [*TEN, *POST],
    "net": ["window", "network", *POST],
    "online": ["window", "memory", "prior", "constant_prior", "network", *POST],
    "ten_net": [*TEN, "net_std", "network", *POST],
}
# Which milestone 6 training each learned detector uses.
LEARNED = {"net": "pooled", "online": "meta", "ten_net": "physics_net"}
NAMED = ["momentum", "observer", "load"]  # the detectors that the plan names
CLASSICAL = [name for name in TUNED if name not in LEARNED]


# Motions.


def draw_push(seed, load, repeat, force_range=FORCE):
    rng = np.random.default_rng([seed, round(10 * load), repeat, 31])
    direction = rng.standard_normal(3)
    force = rng.uniform(*force_range) * direction / np.linalg.norm(direction)
    return contact.Push(
        round(float(rng.uniform(3.0, 9.0)), 3),
        round(float(rng.uniform(0.05, 0.5)), 3),
        tuple(float(v) for v in force.round(3)),
        ("hand", "forearm")[repeat % 2],
    )


def trials(split):
    """(motion seed, load, repeat) of every run of one split."""
    if split in FREE:
        first, count = FREE[split]
        loads_here = TEST_LOADS if split == "test_free" else PUSH_LOADS
        return [(first + i, loads_here[i % len(loads_here)], 0) for i in range(count)]
    seeds = VALIDATION_SEEDS if split == "tune_push" else TEST_SEEDS
    loads_here = PUSH_LOADS if split == "tune_push" else TEST_LOADS
    return [(s, m, r) for s in seeds for m in loads_here for r in range(PUSH_REPEATS)]


SPLITS = ["tune_push", "tune_free", "calibration", "test_push", "test_free"]


def pushes(split):
    force_range = WEAK_FORCE if split == "test_weak" else FORCE
    return [draw_push(*trial, force_range) for trial in trials(split)]


def driver():
    """The controller of all runs: the disturbance observer of the first part."""
    settings = json.loads((RESULTS / "settings_observer.json").read_text())
    bandwidth = json.loads((RESULTS / "settings.json").read_text())["bandwidth"]
    return DisturbanceObserver(bandwidth, OnlineSettings(**settings))


def record_one(trial, push=None, external=None, controller=None):
    seed, load, repeat = trial
    if push is not None:
        external = contact.Pushing(push)
    noise_seed = [seed, round(10 * load), repeat, 7]
    return simulate(
        controller or driver(),
        random_trajectory(seed, DURATION),
        loaded_arm(load, seed),
        noise_seed,
        external=external,
    )


@functools.cache
def preparer():
    return contact.Preparer()


def record_job(job):
    split, index = job
    pushed = split in ("tune_push", "test_push", "test_weak")
    push = pushes(split)[index] if pushed else None
    return preparer()(record_one(trials(split)[index], push))


def record(splits=SPLITS):
    for split in splits:
        folder = CACHE / split
        if folder.exists():
            continue
        part = CACHE / (split + ".part")
        part.mkdir(parents=True, exist_ok=True)
        count = len(trials(split))
        arrays = None
        with Pool() as pool:
            jobs = [(split, i) for i in range(count)]
            for i, data in enumerate(pool.imap(record_job, jobs)):
                if arrays is None:
                    arrays = {
                        k: np.lib.format.open_memmap(
                            part / f"{k}.npy", "w+", np.float32, (count, *v.shape)
                        )
                        for k, v in data.items()
                    }
                for key, value in data.items():
                    arrays[key][i] = value
        del arrays
        part.rename(folder)
        print("recorded", split, flush=True)


SHARED = {}  # arrays of runs that are not stored, by (split, key)


@functools.cache
def _stored(split, key):
    return np.load(CACHE / split / f"{key}.npy")


def array(split, key):
    return SHARED[split, key] if (split, key) in SHARED else _stored(split, key)


def ends():
    return contact.sample_steps(round(DURATION / DT))


# Detectors.


def network(name, chosen, training_seed):
    return loads.train(LEARNED[name], chosen["network"], training_seed, SECONDS, contact.DELAY)


def signal(name, chosen, split, training_seed=DEVELOPMENT):
    """The unexplained torque of one detector for all runs of a split, baseline removed."""
    kind = name.removesuffix("_plain")
    window = chosen.get("window")
    missing = array(split, f"missing{window}") if window else None
    if kind == "momentum":
        out = contact.momentum_signal(array(split, "z"), chosen["gain"])
    elif kind == "observer":
        out = contact.observer_signal(missing, chosen["memory"])
    elif kind == "load":
        phi = array(split, f"phi{window}")
        out = contact.load_signal(missing, phi, window, chosen["memory"], chosen["noise"])
    elif kind in ("ten", "ten_net"):
        keys = ["load_memory", "load_std", "offset_memory", "offset_std"]
        keys += ["net_std"] if kind == "ten_net" else []
        settings = FilterSettings(window, **{key: chosen[key] for key in keys})
        predicted = None
        if kind == "ten_net":
            x = array(split, f"x{window}")
            predicted = contact.network_output(network(name, chosen, training_seed), x)
        phi = array(split, f"phi{window}")
        out = contact.filter_signal(missing, phi, window, settings, predicted)
    else:
        model = network(name, chosen, training_seed)
        x = array(split, f"x{window}")
        if kind == "net":
            out = missing - contact.network_output(model, x)
        else:
            last = model.last_layer(0)
            prior = np.full(len(last), chosen["prior"])
            prior[-1] = chosen["constant_prior"]
            out = contact.online_signal(
                missing,
                contact.network_features(model, x),
                model.y_mean,
                model.y_std,
                last,
                window,
                chosen["memory"],
                prior,
            )
    baseline = chosen["baseline"] if chosen.get("use_baseline") else None
    return contact.remove_baseline(out, baseline, chosen.get("gap", 0))


def counted():
    return ends() * DT > WARM_UP


def statistics(name, chosen, splits, training_seed=DEVELOPMENT, quiet=None):
    """The statistic on each split. The first split sets the spread of each joint."""
    out, spread = [], quiet
    for split in splits:
        values = signal(name, chosen, split, training_seed)
        if spread is None:
            spread = values[:, counted()].std(axis=(0, 1))
        out.append(contact.statistic(values, spread, chosen["combine"]))
    return out, spread


def peaks_of(values, count):
    """Largest separate alarms of runs without a push."""
    return contact.alarm_peaks(values[:, counted()], APART, count)


def allowed(split):
    """False alarms that one per ten minutes allows on a split without pushes."""
    seconds = len(trials(split)) * (DURATION - WARM_UP)
    return round(seconds / PER_TEN)


def score_of(delays):
    """A found push counts 1 minus its delay in seconds, a missed one 0."""
    return float(np.mean(np.where(np.isnan(delays), 0.0, 1.0 - np.nan_to_num(delays))))


def evaluate(name, chosen):
    """Score, share found and mean delay on the tuning pushes."""
    (free, hit), _ = statistics(name, chosen, ["tune_free", "tune_push"])
    count = allowed("tune_free")
    threshold = peaks_of(free, count + 1)[count]
    delays = contact.detections(hit, threshold, ends(), pushes("tune_push"))
    found = ~np.isnan(delays)
    mean = float(delays[found].mean()) if found.any() else np.nan
    return score_of(delays), float(found.mean()), mean


# Tuning.


def candidate(name, point):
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


def search_job(job):
    """Random search, then trials near the best so far, with a shrinking spread."""
    name, seed = job
    path = CACHE / f"search-{name}-{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    rng = np.random.default_rng(seed)
    rows, best, chosen = [], -1.0, None
    screening = rng.uniform(size=(SCREENING, len(START)))
    screening[0] = position_of(START)
    spreads = [None] * SCREENING + list(np.geomspace(*SPREAD, REFINING))
    for trial, spread in enumerate(spreads):
        if spread is None:
            settings = candidate(name, screening[trial])
        else:
            base = {**START, **chosen}
            point = position_of(base) + spread * rng.standard_normal(len(START))
            settings = candidate(name, np.clip(point, 0.0, 1.0))
            # The networks form a list without order, so they are changed now and then.
            change = rng.uniform() < 0.1
            if "network" in settings:
                settings["network"] = int(rng.integers(12)) if change else base["network"]
        score, found, delay = evaluate(name, settings)
        if score > best:
            best, chosen = score, settings
        rows.append(
            {
                "detector": name,
                "trial": trial,
                "kind": "random" if spread is None else "near",
                **{key: settings.get(key, "") for key in START},
                "score": round(score, 4),
                "found": round(found, 4),
                "delay_s": round(delay, 4),
            }
        )
        if trial % 10 == 9:
            print(name, seed, trial + 1, round(best, 3), flush=True)
    result = {"chosen": {**chosen, "development_score": round(best, 4)}, "rows": rows}
    part = path.with_suffix(".part")
    part.write_text(json.dumps(result))
    part.rename(path)
    return result


def tune():
    # The slowest detectors first, so that the cores stay busy.
    order = ["online", "ten_net", "net", "ten", "load"]
    order += [n for n in TUNED if n not in order]
    jobs = [(name, seed) for seed in SEARCHES for name in order]
    with Pool() as pool:
        found = dict(zip(jobs, pool.map(search_job, jobs, chunksize=1), strict=True))
    write_csv(
        PART2 / "contact_tuning.csv",
        [{"search": s, **r} for s in SEARCHES for n in TUNED for r in found[n, s]["rows"]],
    )
    settings = {str(s): {name: found[name, s]["chosen"] for name in TUNED} for s in SEARCHES}
    (PART2 / "contact_settings.json").write_text(json.dumps(settings, indent=1) + "\n")


def read_settings_of(name, search=SEARCHES[0]):
    return json.loads((PART2 / "contact_settings.json").read_text())[str(search)][name]


# Test.


def test_job(job):
    """Thresholds from development, then the test pushes and the test motions without."""
    name, training_seed, search = job
    path = CACHE / f"test-{name}-{training_seed}-{search}.json"
    if path.exists():
        return json.loads(path.read_text())
    chosen = read_settings_of(name, search)
    seed = DEVELOPMENT if training_seed is None else training_seed
    splits = ["calibration", "test_push", "test_free"]
    (calibration, hit, free), spread = statistics(name, chosen, splits, seed)
    count = allowed("calibration")
    threshold = float(peaks_of(calibration, count + 1)[count])
    count = allowed("test_free")
    test_peaks = peaks_of(free, 20 * count + 1)
    matched = float(test_peaks[count])
    hit_pushes = pushes("test_push")
    delays = contact.detections(hit, threshold, ends(), hit_pushes)
    equal = contact.detections(hit, matched, ends(), hit_pushes)
    label = {
        "search": search,
        "detector": name,
        "training_seed": "" if training_seed is None else training_seed,
    }
    rows = []
    for (motion, load, repeat), push, delay, other in zip(
        trials("test_push"), hit_pushes, delays, equal, strict=True
    ):
        rows.append(
            {
                **label,
                "load": load,
                "motion": motion,
                "repeat": repeat,
                "place": push.place,
                "force_n": round(float(np.linalg.norm(push.force)), 2),
                "duration_s": push.duration,
                "delay_s": "" if np.isnan(delay) else round(float(delay), 4),
                "delay_equal_rate_s": "" if np.isnan(other) else round(float(other), 4),
            }
        )
    alarms = peaks_of(free, len(test_peaks))
    loads_free = np.array([load for _, load, _ in trials("test_free")])
    rates = {
        **label,
        "threshold": round(threshold, 4),
        "matched_threshold": round(matched, 4),
        "test_alarms": int((alarms > threshold).sum()),
    }
    for load in TEST_LOADS:
        part = peaks_of(free[loads_free == load], 100)
        rates[f"test_alarms_{load:g}kg"] = int((part > threshold).sum())
    rates["spread"] = " ".join(f"{v:.5g}" for v in spread)
    minutes = len(trials("test_free")) * (DURATION - WARM_UP) / 60
    curve = []
    for number in [1, 2, 3, 4, 6, 9, 12, 18, 24, 36, 48, 72, 96, 120]:
        level = float(test_peaks[number])  # number alarms lie above it
        times = contact.detections(hit, level, ends(), hit_pushes)
        found = ~np.isnan(times)
        curve.append(
            {
                **label,
                "alarms_per_10_min": round(10 * number / minutes, 4),
                "found": round(float(found.mean()), 4),
                "delay_s": round(float(times[found].mean()), 4) if found.any() else "",
            }
        )
    result = {"rows": rows, "rates": rates, "curve": curve}
    part = path.with_suffix(".part")
    part.write_text(json.dumps(result))
    part.rename(path)
    print("tested", name, training_seed, int((~np.isnan(delays)).sum()), flush=True)
    return result


def test_jobs():
    jobs = []
    for search in SEARCHES:
        for name in TUNED:
            seeds = TRAINING_SEEDS if name in LEARNED else [None]
            jobs += [(name, t, search) for t in seeds]
    return jobs


def test():
    with Pool() as pool:
        results = pool.map(test_job, test_jobs(), chunksize=1)
    write_csv(PART2 / "contact.csv", [r for result in results for r in result["rows"]])
    write_csv(PART2 / "contact_rates.csv", [result["rates"] for result in results])
    write_csv(PART2 / "contact_curves.csv", [r for result in results for r in result["curve"]])


# Reaction to an obstacle.

REACTIONS = ["none", "stop", "yield"]
BEFORE = 50  # control steps; the load estimate held after an alarm is this old
APPEARS = 0.2  # seconds before the hand reaches the obstacle
YIELD_DAMPING = 5.0  # 1/s


class Reacting:
    """The driving controller until the alarm, then it stops or yields."""

    def __init__(self, alarm_step, reaction):
        self.observer = driver()
        self.alarm_step, self.reaction = alarm_step, reaction

    def reset(self, trajectory):
        self.observer.reset(trajectory)
        self.estimates = []

    def torque(self, k, q, qd):
        if k < self.alarm_step:
            self.estimates.append(self.observer.regression.weights[0].copy())
            return self.observer.torque(k, q, qd)
        if k == self.alarm_step:
            self.held = q.copy()
            self.estimate = self.estimates[max(k - BEFORE, 0)]
        kp, kd = self.observer.kp, self.observer.kd
        if self.reaction == "stop":
            wanted = kp * (self.held - q) - kd * qd
        else:
            wanted = -YIELD_DAMPING * qd
        command = self.observer.dynamics.inverse(q, qd, wanted) + self.estimate
        return np.minimum(np.maximum(command, -TORQUE_LIMIT), TORQUE_LIMIT)


@functools.cache
def obstacle(seed):
    """Where and when the plane of one test motion appears."""
    positions = hand_positions(random_trajectory(seed, DURATION).q)
    velocity = np.gradient(positions, DT, axis=0)
    rng = np.random.default_rng([seed, 41])
    for _ in range(1000):
        k = int(rng.uniform(4.0, 8.0) / DT)
        speed = np.linalg.norm(velocity[k])
        normal = velocity[k] / max(speed, 1e-9)
        start = k - round(APPEARS / DT)
        behind = (positions[start : k - 10] - positions[k]) @ normal
        if speed > 0.15 and behind.max() < -0.005:
            return positions[k], normal, start
    raise RuntimeError(f"no place for an obstacle on motion {seed}")


def contact_run(seed, load, alarm_step=None, reaction="none"):
    point, normal, start = obstacle(seed)
    wall = contact.Wall(point, normal, start, round(DURATION / DT))
    controller = driver() if alarm_step is None else Reacting(alarm_step, reaction)
    run = record_one((seed, load, 0), external=wall, controller=controller)
    return run, wall.force


def forces(force):
    """Peak and mean force 0.3 to 0.5 s after the first contact."""
    first = int(np.argmax(force > 0))
    later = force[first + round(0.3 / DT) : first + round(0.5 / DT)]
    return float(force.max()), float(later.mean()), first


def reaction_job(job):
    seed, load = job
    run, force = contact_run(seed, load)
    peak, held, first = forces(force)
    data = preparer()(run)
    label = {"motion": seed, "load": load}
    rows = [
        {
            **label,
            "detector": "",
            "reaction": "none",
            "alarm_delay_s": "",
            "peak_n": round(peak, 2),
            "held_n": round(held, 2),
        }
    ]
    levels = json.loads((CACHE / "levels.json").read_text())
    alarms = {"at first contact": first}
    for name, (chosen, spread, threshold) in levels.items():
        split = f"reaction-{seed}-{load:g}"
        for key, value in data.items():
            SHARED[split, key] = value[None]
        values = contact.statistic(
            signal(name, chosen, split, TRAINING_SEEDS[0]), np.array(spread), chosen["combine"]
        )[0]
        over = (values > threshold) & counted()
        alarms[name] = int(ends()[np.argmax(over)]) if over.any() else None
    for name, step in alarms.items():
        for reaction in REACTIONS[1:]:
            if step is None:
                values = (peak, held)
            else:
                values = forces(contact_run(seed, load, step, reaction)[1])[:2]
            rows.append(
                {
                    **label,
                    "detector": name,
                    "reaction": reaction,
                    "alarm_delay_s": "" if step is None else round((step - first) * DT, 4),
                    "peak_n": round(values[0], 2),
                    "held_n": round(values[1], 2),
                }
            )
    return rows


def react():
    rates = {
        (r["detector"], r["training_seed"]): r
        for r in read_rows("contact_rates.csv")
        if int(r["search"]) == SEARCHES[0]
    }
    levels = {}
    for name in TUNED:
        row = rates[name, str(TRAINING_SEEDS[0]) if name in LEARNED else ""]
        spread = [float(v) for v in row["spread"].split()]
        levels[name] = (read_settings_of(name), spread, float(row["threshold"]))
    (CACHE / "levels.json").write_text(json.dumps(levels))
    jobs = [(seed, load) for seed in TEST_SEEDS for load in TEST_LOADS]
    with Pool() as pool:
        results = pool.map(reaction_job, jobs, chunksize=1)
    write_csv(PART2 / "contact_reaction.csv", [r for rows in results for r in rows])


# Weaker pushes than planned: all detectors found most of the planned ones.


def weak_job(row):
    """One detector with its settings and threshold on the weaker pushes."""
    name, seed = row["detector"], row["training_seed"]
    chosen = read_settings_of(name, row["search"])
    values = signal(name, chosen, "test_weak", int(seed) if seed else DEVELOPMENT)
    spread = np.array([float(v) for v in row["spread"].split()])
    values = contact.statistic(values, spread, chosen["combine"])
    weak = pushes("test_weak")
    out = []
    for label, key in (("development", "threshold"), ("equal rate", "matched_threshold")):
        delays = contact.detections(values, float(row[key]), ends(), weak)
        for (motion, load, repeat), delay in zip(trials("test_weak"), delays, strict=True):
            out.append((label, motion, load, repeat, delay))
    return [
        {
            "detector": name,
            "training_seed": seed,
            "thresholds": label,
            "load": load,
            "motion": motion,
            "repeat": repeat,
            "delay_s": "" if np.isnan(delay) else round(float(delay), 4),
        }
        for label, motion, load, repeat, delay in out
    ]


def weak():
    record(["test_weak"])
    rows = [r for r in read_rows("contact_rates.csv") if int(r["search"]) == SEARCHES[0]]
    with Pool() as pool:
        results = pool.map(weak_job, rows, chunksize=1)
    write_csv(PART2 / "contact_weak.csv", [r for part in results for r in part])


def read_rows(name):
    with (PART2 / name).open() as file:
        return list(csv.DictReader(file))


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    stages = {"record": record, "tune": tune, "test": test, "react": react, "weak": weak}
    stages[sys.argv[1]]()
