"""One controller for everything (docs/plan2.md, H7).

Four controllers with the settings of milestone 6 run side by side and are weighted by
how well each predicted the last torques. Only the forgetting and the width of the
likelihood are tuned. Each job is saved in results/cache/mixture/. Stages:

    python scripts/mixture.py tune      # mixture_tuning.csv, mixture_settings.json
    python scripts/mixture.py test      # mixture.csv
    python scripts/mixture.py analyze   # mixture_summary.csv, mixture_h7.csv
"""

# isort: off
from common import TEST_SEEDS, loaded_arm, write_csv

# isort: on
import csv
import itertools
import json
import sys

import loads
import numpy as np
from experiments import CHANGES, SWITCH, conditions, motion_of

from residual_arm.mixture import Mixture, MixtureSettings
from residual_arm.model import DT
from residual_arm.simulate import hand_error, simulate

PART2 = loads.PART2
CACHE = loads.RESULTS / "cache" / "mixture"
EXPERTS = ["computed_torque", "adaptive", "observer", "meta"]
LEARNED = "meta"
HALVES = ["observer", "meta"]  # fixed mean of these two, added after the results were seen
TRAINING_SEEDS = range(3)
MEMORIES = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]  # seconds
SCALES = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]  # in units of JOINT_NOISE
EQUAL = 1e9  # a scale that gives every expert the same weight
LIMIT = 0.10  # largest loss that H7 allows


def build(name, training_seed, chosen=None):
    """One expert alone, the mixture, or a mean with fixed equal weights of all or of two."""
    settings = loads.read_settings_of(loads.SEARCHES[0])
    if name in EXPERTS:
        return loads.build(name, settings[name], training_seed)
    members = HALVES if name == "halves" else EXPERTS
    experts = [loads.build(n, settings[n], training_seed) for n in members]
    if name in ("equal", "halves"):
        return Mixture(experts, loads.DELAY, MixtureSettings(scale=EQUAL))
    return Mixture(experts, loads.DELAY, MixtureSettings(**(chosen or read_settings())))


def read_settings():
    chosen = json.loads((PART2 / "mixture_settings.json").read_text())
    return {key: chosen[key] for key in ("memory", "scale")}


def tuning_job(job):
    memory, scale = job

    def run():
        controller = build("mixture", loads.DEVELOPMENT, {"memory": memory, "scale": scale})
        error = loads.development_error(controller, loads.DELAY)
        longer = loads.development_error(controller, loads.DELAY + loads.EXTRA_DELAY)
        score = max(error, longer / loads.EXTRA_COST)
        row = {"memory": memory, "scale": scale, "error_mm": error, "longer_mm": longer}
        return {**row, "score_mm": score}

    return loads.cached(CACHE / f"tune-{memory}-{scale}.json", run)


def tune():
    rows = loads.parallel(tuning_job, list(itertools.product(MEMORIES, SCALES)))
    rows = [{k: round(v, 4) for k, v in r.items()} for r in rows]
    write_csv(PART2 / "mixture_tuning.csv", rows)
    best = min(rows, key=lambda r: r["score_mm"])
    chosen = {
        "memory": best["memory"],
        "scale": best["scale"],
        "development_mm": best["score_mm"],
    }
    (PART2 / "mixture_settings.json").write_text(json.dumps(chosen, indent=1) + "\n")
    print(chosen)


def all_conditions():
    yield from conditions(classical=False)
    yield "load 4", TEST_SEEDS, "plain", lambda seed: loaded_arm(4.0, seed), None


def test_job(job):
    name, training_seed = job

    def run():
        controller = build(name, training_seed or 0)
        rows = []
        for condition, motions, kind, arm, after in all_conditions():
            for motion in (m for m in motions if m in TEST_SEEDS):
                trajectory, seed = motion_of(motion, kind)
                change = (SWITCH, after(seed)) if after else None
                log = simulate(controller, trajectory, arm(seed), seed, change)
                start = round(SWITCH / DT) if condition in CHANGES else 0
                error = hand_error(log, trajectory)[start:]
                known = getattr(controller, "mean_weights", None) if name == "mixture" else None
                weights = [""] * len(EXPERTS) if known is None else known
                rows.append(
                    {
                        "controller": name,
                        "training_seed": "" if training_seed is None else training_seed,
                        "condition": condition,
                        "motion": motion,
                        "hand_rms_mm": round(float(np.sqrt(np.mean(error**2))), 4),
                        **{
                            f"weight_{n}": w if w == "" else round(float(w), 3)
                            for n, w in zip(EXPERTS, weights, strict=True)
                        },
                    }
                )
        return rows

    return loads.cached(CACHE / f"test-{name}-{training_seed}.json", run)


def test():
    jobs = [(n, s) for s in TRAINING_SEEDS for n in ("mixture", "equal", "halves", LEARNED)]
    jobs += [(n, None) for n in EXPERTS if n != LEARNED]
    write_csv(PART2 / "mixture.csv", [r for rows in loads.parallel(test_job, jobs) for r in rows])


def read_errors():
    """errors[controller][condition]: an array of training seeds by motions, and the weights."""
    errors, weights = {}, {}
    with (PART2 / "mixture.csv").open() as file:
        for r in csv.DictReader(file):
            by_seed = errors.setdefault(r["controller"], {}).setdefault(r["condition"], {})
            by_seed.setdefault(r["training_seed"], []).append(float(r["hand_rms_mm"]))
            if r["controller"] == "mixture":
                row = [float(r[f"weight_{n}"]) for n in EXPERTS]
                weights.setdefault(r["condition"], []).append(row)
    arrays = {
        name: {c: np.array(list(seeds.values())) for c, seeds in table.items()}
        for name, table in errors.items()
    }
    return arrays, {c: np.mean(w, axis=0) for c, w in weights.items()}


def resampled(values, motions, seeds):
    """Mean error for every draw of motions and training seeds."""
    if len(values) == 1:
        return values[0][motions].mean(axis=1)
    return values[seeds[:, :, None], motions[:, None, :]].mean(axis=(1, 2))


def analyze():
    errors, weights = read_errors()
    names = ["mixture", "equal", "halves", *EXPERTS]
    rng = np.random.default_rng(0)
    motions = rng.integers(len(TEST_SEEDS), size=(10000, len(TEST_SEEDS)))
    seeds = rng.integers(len(TRAINING_SEEDS), size=(10000, len(TRAINING_SEEDS)))
    summary, losses, draws = [], {n: [] for n in names}, {n: [] for n in names}
    for condition in errors["mixture"]:
        mean = {n: errors[n][condition].mean() for n in names}
        drawn = {n: resampled(errors[n][condition], motions, seeds) for n in names}
        best = min(EXPERTS, key=mean.get)
        for n in names:
            losses[n].append(mean[n] / mean[best] - 1)
            draws[n].append(drawn[n] / drawn[best] - 1)
        low, high = np.percentile(draws["mixture"][-1], [2.5, 97.5])
        by_motion = errors["mixture"][condition].mean(0) / errors[best][condition].mean(0) - 1
        summary.append(
            {
                "condition": condition,
                **{f"{n}_mm": round(mean[n], 4) for n in names},
                "best": best,
                "loss": round(losses["mixture"][-1], 4),
                "loss_low": round(low, 4),
                "loss_high": round(high, 4),
                "loss_median_motion": round(float(np.median(by_motion)), 4),
                **{
                    f"weight_{n}": round(w, 3)
                    for n, w in zip(EXPERTS, weights[condition], strict=True)
                },
            }
        )
    write_csv(PART2 / "mixture_summary.csv", summary)
    worst = []
    light = [i for i, row in enumerate(summary) if row["condition"] != "load 4"]
    # Without the 4 kg load, where two motions at a torque limit decide the mean: a look
    # taken after the results were seen.
    for n, kept in itertools.product(names, [range(len(summary)), light]):
        part = [losses[n][i] for i in kept]
        low, high = np.percentile(np.max([draws[n][i] for i in kept], axis=0), [2.5, 97.5])
        worst.append(
            {
                "controller": n,
                "conditions": "all" if len(kept) == len(summary) else "without 4 kg",
                "largest_loss": round(max(part), 4),
                "low": round(low, 4),
                "high": round(high, 4),
                "where": summary[kept[int(np.argmax(part))]]["condition"],
                "verdict": "yes" if high < LIMIT else "no" if low > LIMIT else "open",
                "conditions_within": int(np.sum(np.array(part) <= LIMIT)),
                "number": len(kept),
            }
        )
    write_csv(PART2 / "mixture_h7.csv", worst)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    {"tune": tune, "test": test, "analyze": analyze}[sys.argv[1]]()
