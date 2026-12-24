"""Run the classical controllers on the test motions and save one row per motion."""

from common import (
    DURATION,
    RESULTS,
    TEST_SEEDS,
    loaded_arm,
    read_settings,
    run_parallel,
    write_csv,
)

from residual_arm.controllers import AdaptiveComputedTorque, ComputedTorque, PDGravity
from residual_arm.payload import EstimatorSettings
from residual_arm.simulate import metrics, simulate
from residual_arm.trajectory import hand_path, random_trajectory

CONTROLLERS = ["pd", "computed_torque", "adaptive"]
LOADS = [0.0, 0.5, 1.0, 2.0, 3.0]  # kg
SHAPES = ["circle", "eight"]


def make_controller(name, settings):
    bandwidth = settings["bandwidth"]
    if name == "pd":
        return PDGravity(bandwidth)
    if name == "computed_torque":
        return ComputedTorque(bandwidth)
    return AdaptiveComputedTorque(bandwidth, EstimatorSettings(**settings["estimator"]))


def job(arguments):
    name, load, motion, settings = arguments
    if motion in SHAPES:
        trajectory, seed = hand_path(motion, DURATION), 3000 + SHAPES.index(motion)
    else:
        trajectory, seed = random_trajectory(motion, DURATION), motion
    controller = make_controller(name, settings)
    run = simulate(controller, trajectory, loaded_arm(load, seed), seed)
    row = {"controller": name, "load_kg": load, "motion": motion, **metrics(run, trajectory)}
    estimator = getattr(controller, "estimator", None)
    row["estimated_mass_kg"] = estimator.mass if estimator else ""
    return row


def main():
    settings = read_settings()
    motions = [*TEST_SEEDS, *SHAPES]
    jobs = [(c, load, m, settings) for c in CONTROLLERS for load in LOADS for m in motions]
    rows = run_parallel(job, jobs)
    for row in rows:
        for key, value in row.items():
            if isinstance(value, float):
                row[key] = round(value, 4)
    write_csv(RESULTS / "classical.csv", rows)
    print(f"wrote {len(rows)} runs")


if __name__ == "__main__":
    main()
