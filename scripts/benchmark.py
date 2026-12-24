"""Measure control steps per second on one core, simulation and controller together."""

import json
import os
import platform
import time

import numpy as np
from common import RESULTS, loaded_arm, read_settings
from evaluate import CONTROLLERS, make_controller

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
    settings = read_settings()
    motion, arm = random_trajectory(1000, 10.0), loaded_arm(1.0, 1000)
    result = {"processor": processor(), "repeats": REPEATS, "steps_per_second": {}}
    for name in CONTROLLERS:
        controller = make_controller(name, settings)
        rates = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            simulate(controller, motion, arm)
            rates.append(len(motion) / (time.perf_counter() - start))
        result["steps_per_second"][name] = round(float(np.median(rates)))
    (RESULTS / "speed.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
