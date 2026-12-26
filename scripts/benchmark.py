"""Time each controller on one core.

Two measures: the time of the controller alone per control step (mean and 99th
percentile, to compare with the 2 ms control period), and control steps per second of
simulation and controller together.
"""

import json
import os
import platform
import time

import numpy as np
from common import RESULTS, loaded_arm
from experiments import controllers_of, settings

from residual_arm.simulate import simulate
from residual_arm.trajectory import random_trajectory

REPEATS = 7


def processor():
    try:
        with open("/proc/cpuinfo") as file:
            return next(x for x in file if x.startswith("model name")).split(":")[1].strip()
    except (OSError, StopIteration):
        return platform.processor()


def main():
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    chosen = settings()
    motion, arm = random_trajectory(1000, 10.0), loaded_arm(1.0, 1000)
    result = {"processor": processor(), "repeats": REPEATS, "controllers": {}}
    cells = [controllers_of(None, 0, chosen), controllers_of(20, 0, chosen)]
    for name, controller in (pair for cell in cells for pair in cell):
        rates = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            run = simulate(controller, motion, arm)
            rates.append(len(motion) / (time.perf_counter() - start))
        # The controller alone, fed with the measurements of the last run.
        times = np.empty((REPEATS, len(motion)))
        for repeat in range(REPEATS):
            controller.reset(motion)
            for k, (q, qd) in enumerate(zip(run.q_measured, run.qd_measured, strict=True)):
                start = time.perf_counter()
                controller.torque(k, q, qd)
                times[repeat, k] = time.perf_counter() - start
        step = 1e6 * np.median(times, axis=0)  # per step, the median over the repeats
        result["controllers"][name] = {
            "mean_us": round(float(step.mean()), 1),
            "p99_us": round(float(np.percentile(step, 99)), 1),
            "steps_per_second_with_simulation": round(float(np.median(rates))),
        }
    (RESULTS / "speed.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
