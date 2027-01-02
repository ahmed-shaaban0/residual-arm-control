"""Check every number in the README and the report against the result files.

Each document has a list of phrases, filled in from the files in results/ and from the
settings in the code. A phrase that is not in the document fails the check, and so does
a number in the document that no phrase covers. Statements made in words about those
numbers are tested where they can be. The tables of the report are not listed here,
because Typst reads them from results/ when it builds the PDF.
"""

# isort: off
from common import (
    DURATION,
    RESULTS,
    ROOT,
    TEST_SEEDS,
    TRAINING_DURATION,
    VALIDATION_SEEDS,
    loaded_arm,
)

# isort: on
import csv
import json
import math
import re

import contact
import numpy as np
from analyze_contact import NAMED
from experiments import CHANGES, FASTER, SECONDS, SWITCH, TRAINING_SEEDS
from tune import GRID
from tune_learned import GATE_COST, NETWORK_GRID, ONLINE_GRID

from residual_arm.data import WINDOW
from residual_arm.model import DT, TRUE_ARM
from residual_arm.payload import EstimatorSettings
from residual_arm.trajectory import FREQUENCY, HARMONICS

LEARNED = ["residual", "gated", "online"]
# The columns of the main table of the README.
COLUMNS = ["computed_torque", "adaptive", "observer", *LEARNED, "online_untrained"]
LABELS = {
    "load 0": "0 kg",
    "load 0.5": "0.5 kg",
    "load 1": "1 kg (trained)",
    "load 2": "2 kg",
    "load 3": "3 kg",
    "picked up": "2 kg picked up",
    "dropped": "2 kg dropped",
    "friction doubles": "friction doubles (1 kg)",
    "faster": "faster motion (1 kg)",
    "new region": "new region (1 kg)",
}


def read_csv(name):
    with (RESULTS / name).open() as file:
        return list(csv.DictReader(file))


def read_json(name):
    return json.loads((RESULTS / name).read_text())


SUMMARY = {(r["controller"], r["seconds"], r["condition"]): r for r in read_csv("summary.csv")}
HYPOTHESES = read_csv("hypotheses.csv")


def value(controller, condition, seconds=20, key="rms_mm"):
    size = str(seconds) if controller in LEARNED else ""
    return float(SUMMARY[controller, size, condition][key])


def mm(controller, condition, seconds=20, key="rms_mm"):
    return f"{value(controller, condition, seconds, key):.2f}"


def span(values):
    values = list(values)
    return f"{min(values):.2f} to {max(values):.2f}"


def require(condition):
    if not condition:
        raise AssertionError("a statement in words no longer matches the results")


def beats(first, second, condition, seconds):
    """Whether the first controller has the lower mean error."""
    return value(first, condition, seconds) < value(second, condition, seconds)


def statements():
    """Comparisons that the documents state in words."""
    loads = ["load 1", "load 2", "load 3"]
    require(all(beats("residual", "computed_torque", c, 5) for c in loads))
    require(all(beats("residual", "computed_torque", "load 0.5", s) for s in (10, 20)))
    require(
        not beats("residual", "computed_torque", "load 0.5", 5)
        or any(
            r["check"] == "H1"
            and r["seconds"] == "5"
            and r["condition"] == "load 0.5"
            and r["holds"] == "no"
            for r in HYPOTHESES
        )
    )  # no clear difference
    every_load = [c for c in LABELS if c.startswith("load")]
    require(not any(beats("residual", "adaptive", c, s) for c in every_load for s in SECONDS))
    light = ["load 0", "load 0.5", "load 1", "load 2"]
    require(all(beats("online", "adaptive", c, s) for c in light for s in SECONDS))
    require(all(beats("observer", "adaptive", c, 20) for c in light))
    require(not beats("online", "adaptive", "load 3", 20))
    gains = [value("observer", c) - value("online", c, s) for c in LABELS for s in SECONDS]
    require(f"{max(gains):.2f}" == "0.02")
    share = [
        float(r["share_removed"])
        for r in HYPOTHESES
        if r["check"] == "H2 gate" and r["condition"] in ("load 0", "load 0.5")
    ]
    require(round(100 * max(share)) == 9)
    heavy = [
        r for r in HYPOTHESES if r["check"] == "H2 gate" and r["condition"] in ("load 2", "load 3")
    ]
    require(all(float(r["low"]) > 0 for r in heavy))
    recovery = [
        float(r["recovery_s"])
        for r in SUMMARY.values()
        if r["condition"] in CHANGES and r["seconds"] in ("", "20")
    ]
    require(max(recovery) <= 0.25)
    for controller in ("adaptive", "observer", "online"):
        for change in ("picked up", "dropped"):
            seconds = value(controller, change, key="recovery_s")
            if (controller, change) == ("adaptive", "dropped"):
                require(seconds < 0.15)
            else:
                require(0.15 <= seconds <= 0.25)  # "about 0.2 s"
    require(all(beats("online", "observer", c, 160) for c in ("load 1", "load 2")))
    require(all(96 <= gate_kept(c) <= 97 for c in every_load))  # "about 97 %"
    require([CHANGES[c][:2] for c in CHANGES] == [(0.0, 2.0), (2.0, 0.0), (1.0, 1.0)])
    centres = np.array([loaded_arm(1.0, seed).load_com for seed in range(2000)])
    require(np.allclose(centres.min(axis=0), [-0.05, -0.05, -0.03], atol=1e-3))
    require(np.allclose(centres.max(axis=0), [0.05, 0.05, 0.08], atol=1e-3))


def gate_kept(condition):
    return round(100 * value("gated", condition, key="mean_gate"))


def delay_phrases():
    """The section of the README on delay and noise."""
    rows = read_csv("part2/delay_noise_h4.csv")
    same = read_csv("part2/delay_noise_same.csv")
    cells = {(r["delay_ms"], r["noise"]) for r in rows}

    def lower_for_both(seconds):
        chosen = [r for r in rows if r["seconds"] == str(seconds)]
        return sum(
            all(r["result"] == "lower" for r in chosen if (r["delay_ms"], r["noise"]) == cell)
            for cell in cells
        )

    best = min((r for r in rows if r["seconds"] == "160"), key=lambda r: float(r["change"]))
    unloaded = [float(r["change"]) for r in same if float(r["load"]) == 0]
    require(len(unloaded) == len(cells) and min(unloaded) > 0)
    delays, noises = ([int(cell[i]) for cell in cells] for i in (0, 1))
    return [
        f"from {min(delays)} to {max(delays)} ms and the sensor noise up to {max(noises)} times",
        f"in each of the {len(cells)} cells",
        "trained on 160 s with a 1 kg load",
        f"on the {len(TEST_SEEDS)} test motions",
        "the 95 % interval contains zero",
        "helps at 1 and 2 kg",
        f"in {lower_for_both(160)} of the {len(cells)} cells",
        f"The largest gain is {-100 * float(best['change']):.0f} %, at {best['delay_ms']} ms",
        f"by up to {100 * max(unloaded):.0f} %",
        f"With 20 s of training motion the gain holds for both loads in only {lower_for_both(20)} "
        "cells",
    ]


def loads_phrases():
    """The section of the README on training on many loads."""
    rows = read_csv("part2/loads_h5.csv")
    loads = ["0.0", "0.5", "1.0", "2.0", "3.0", "4.0"]

    def pick(kind, controller, baseline, seconds=160):
        key = (kind, controller, baseline, str(seconds))
        mine = [r for r in rows if (r["kind"], r["controller"], r["baseline"], r["seconds"]) == key]
        require([r["load"] for r in mine] == loads)
        return mine

    learned = pick("main", "meta", "observer")
    # Not supported, helpful when heavy, harmful when light, and no gain from many loads.
    require(not any(float(r["low"]) > 0.1 for r in learned))
    require(float(learned[0]["high"]) < 0 < float(learned[3]["low"]))
    require(all(float(r["gain"]) < 0.001 for r in pick("many loads", "meta", "meta_one")))
    name = {"0.0": "0", "1.0": "1", "2.0": "2", "3.0": "3", "4.0": "4", "0.5": "0.5"}

    def error(value):
        return f"{float(value):.{2 if float(value) > 1 else 3}f}"

    return [
        "loads drawn from 0 to 2 kg",
        "at least 10 % below the observer's at every load from 0 to 4 kg",
        "with 160 s of training motion",
        "| Load | " + " | ".join(f"{name[load]} kg" for load in loads) + " |",
        "| Disturbance observer | " + " | ".join(error(r["baseline_mm"]) for r in learned) + " |",
        "| Learned features | " + " | ".join(error(r["error_mm"]) for r in learned) + " |",
        "| Gain over the observer | "
        + " | ".join(f"{100 * float(r['gain']):+.0f} %" for r in learned)
        + " |",
        "on the 1 kg load only",
        "With 4 kg the wrist motor",
    ]


def readme_phrases():
    speed = read_json("speed.json")
    online = "online"
    rows = []
    for condition, label in LABELS.items():
        cells = [
            f"{mm(c, condition)} / {mm(c, condition, 160)}" if c in LEARNED else mm(c, condition)
            for c in COLUMNS
        ]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    times = speed["controllers"]
    heavy_loads = [f"load {m}" for m in (0, 1, 2, 3)]
    return (
        rows
        + delay_phrases()
        + loads_phrases()
        + [
            f"Against computed torque, {SECONDS[0]} s are enough at 1 to 3 kg",
            f"does not get there with {SECONDS[-1]} s",
            f"does with {SECONDS[0]} s at 0 to 2 kg",
            f"mean over {len(TEST_SEEDS)} test motions of {DURATION:.0f} s",
            "link masses off by up to 10 %",
            f"a {TRUE_ARM.delay_steps * DT * 1000:.0f} ms actuator delay",
            "with a 1 kg load only",
            "for 20 s and 160 s of training motion",
            "that of the last 5 s",
            "95 % bootstrap intervals",
            "from 20 s or less",
            "At 1 to 3 kg it has the lower error even with 5 s, at 0.5 kg with 10 and 20 s",
            f"At 0 kg it is much worse ({mm('residual', 'load 0')} against "
            f"{mm('computed_torque', 'load 0')} mm with 20 s)",
            "at most 9 % of the difference at 0 and 0.5 kg",
            "adds to the error at 2 and 3 kg",
            f"about {gate_kept('load 1')} % of the correction",
            f"closes a little more ({gate_kept('new region')} %)",
            "at 0 to 2 kg, after picking up",
            f"({mm(online, 'friction doubles')} against {mm('adaptive', 'friction doubles')} mm)",
            f"It is worse at 3 kg ({mm(online, 'load 3')} against {mm('adaptive', 'load 3')} mm "
            "with 20 s)",
            f"({mm(online, 'load 3', 160)} against {mm('online_untrained', 'load 3')} mm at 3 kg "
            "with 160 s)",
            f"({mm(online, 'new region', 160)} against {mm('online_untrained', 'new region')} mm)",
            "at most 0.02 mm, in the new region, and at 1 and 2 kg",
            f"its error is {span(value('adaptive', f'no friction {m}') for m in (0, 1, 2, 3))} mm "
            "at 0 to 3 kg",
            "with friction it is "
            f"{span(value('adaptive', c) for c in [*heavy_loads, 'load 0.5'])} mm",
            "within 0.25 s",
            f"Intel Xeon at {speed['processor'].split('@ ')[1][:3]} GHz",
            f"the control period is {DT * 1e6:.0f} µs",
            "| Mean (µs) | " + " | ".join(str(t["mean_us"]) for t in times.values()) + " |",
            "| 99th percentile (µs) | "
            + " | ".join(str(t["p99_us"]) for t in times.values())
            + " |",
            "99th percentile (µs)",
            "with a 3 kg load",
            "holding 3 kg",
            "drawn 10 times larger",
            f"tested on {len(TEST_SEEDS)} motions",
            "Python 3.10 or newer",
            f"torque control at {1 / DT:.0f} Hz",
            "results of milestone 2",
        ]
    )


def report_phrases():
    settings = read_json("settings.json")
    learned = read_json("settings_learned.json")
    observer = read_json("settings_observer.json")
    speed = read_json("speed.json")["controllers"]
    network, estimator = learned["network"], settings["estimator"]
    memories = {estimator["memory"], learned["online"]["memory"], observer["memory"]}
    require(memories == {min(GRID["memory"])} == {min(ONLINE_GRID["memory"])})
    require(observer["prior"] == min(ONLINE_GRID["prior"]))
    window = estimator["window"] * DT
    require(window == min(memories) == WINDOW * DT)
    coulomb, viscous = TRUE_ARM.coulomb, TRUE_ARM.viscous
    largest_scale = max(abs(s - 1) for s in TRUE_ARM.mass_scale)
    require(100 * largest_scale < 10)
    bootstrap_samples = 10000
    p99 = max(t["p99_us"] for t in speed.values())
    seconds = ", ".join(map(str, SECONDS[:-1])) + f" and {SECONDS[-1]} s"
    online = "online"
    unloaded = [value(c, "load 0") for c in ("observer", online, "online_untrained")]

    def worst(controller):
        return mm(controller, "picked up", key="after_max_mm")

    no_friction = [mm("adaptive", f"no friction {m}") for m in (0, 1, 2, 3)]
    with_friction = [value("adaptive", f"load {m}") for m in ("0", "0.5", "1", "2", "3")]
    return [
        # Abstract and question.
        "trained with a 1 kg load",
        f"with {SECONDS[0]} s of data",
        "load estimation up to 2 kg",
        f"With 20 s of data and a 3 kg load its error is {mm(online, 'load 3')} mm, against "
        f"{mm('residual', 'load 3')} mm for the fixed network and {mm('adaptive', 'load 3')} mm",
        f"reaches {mm('observer', 'load 3')} mm",
        "With 20 s of data or less",
        # Method.
        f"torque control at {1 / DT:.0f} Hz",
        "off by up to 10 %",
        f"Coulomb friction of {min(coulomb)} to {max(coulomb)} Nm and viscous friction of "
        f"{min(viscous)} to {max(viscous)} Nm s/rad",
        f"delay of {TRUE_ARM.delay_steps * DT * 1000:.0f} ms",
        "a load of up to 3 kg",
        "within 5 cm sideways and −3 to 8 cm along the hand",
        f"frequencies of {FREQUENCY[0]} to {FREQUENCY[1]} Hz",
        "omega^2 (q_r - q) + 2 omega",
        f"$omega$ = {settings['bandwidth']} rad/s",
        r"(d \/ s)^2",
        f"windows of {window * 1000:.0f} ms",
        "with a 1 kg load, using",
        f"layers of {network['width']} units, is trained for {network['steps']} Adam steps with "
        f"weight decay {network['weight_decay']:.0f}",
        f"is {learned['gate_factor']} times its 95 % point",
        "for computed torque with 1 kg",
        f"over {math.prod(map(len, GRID.values()))} settings",
        f"over the same {math.prod(map(len, ONLINE_GRID.values()))}, all on 1 kg, 1.5 kg, and "
        "1.5 kg",
        f"over {math.prod(map(len, NETWORK_GRID.values()))} settings on the closed-loop error "
        "with 1 kg",
        f"by at most {100 * (GATE_COST - 1):.0f} %",
        f"a memory of {min(memories)} s",
        # Experiments.
        f"trained on {seconds} of motion",
        f"{len(TEST_SEEDS)} unseen motions of {DURATION:.0f} s",
        "0, 0.5, 1, 2 and 3 kg",
        f"Change at {SWITCH:.0f} s:",
        "a 2 kg load",
        "with the 1 kg load",
        f"that of the last {DURATION - SWITCH:.0f} s",
        f"with 1 kg: {FASTER} times faster",
        f"95 % bootstrap intervals over the motions from {bootstrap_samples:,} resamples",
        # Results.
        f"reach {span(unloaded)} mm",
        f"{mm('pd', 'load 1')} against {mm('computed_torque', 'load 1')} mm with 1 kg",
        f"With 1, 2 or 3 kg, {SECONDS[0]} s of data",
        f"from {mm('residual', 'load 1', 5)} mm with 5 s to {mm('residual', 'load 1', 160)} mm "
        f"with 160 s, but it stays above the {mm('adaptive', 'load 1')} mm",
        "from 5 s on at 0 to 2 kg",
        "At 3 kg it loses",
        "gains at most 0.02 mm",
        "at 1 and 2 kg when",
        f"With 160 s, trained features help with heavy loads, {mm(online, 'load 3', 160)} "
        f"against {mm('online_untrained', 'load 3')} mm at 3 kg, and in the new region, "
        f"{mm(online, 'new region', 160)} against {mm('online_untrained', 'new region')} mm",
        f"{mm(online, 'load 0', 160)} against {mm('online_untrained', 'load 0')} mm, perhaps",
        f"is {worst(online)} mm for the online controller, {worst('observer')} mm for the "
        f"observer and {worst('adaptive')} mm for load estimation, against "
        f"{worst('computed_torque')} mm",
        "within 0.25 s",
        "about 0.2 s to settle",
        f"has {', '.join(no_friction[:-1])} and {no_friction[-1]} mm at 0, 1, 2 and 3 kg",
        f"it has {span(with_friction)} mm",
        f"Xeon at {read_json('speed.json')['processor'].split('@ ')[1][:3]} GHz",
        f"is {speed['adaptive']['mean_us']} µs for load estimation, "
        f"{speed['observer']['mean_us']} µs for the observer, {speed['residual']['mean_us']} µs "
        f"for the residual, {speed['gated']['mean_us']} µs for the gated residual and "
        f"{speed[online]['mean_us']} µs",
        f"99th percentile, {p99} µs",
        f"period of {DT * 1e6:.0f} µs",
        # Hypotheses.
        "With 1 to 3 kg the residual beats computed torque with 5 s of data, and with 0.5 kg "
        "with 10 and 20 s",
        f"{mm('residual', 'load 0')} against {mm('computed_torque', 'load 0')} mm with 20 s",
        "Away from 1 kg",
        "at most 9 % of the difference at 0 and 0.5 kg",
        "at 2 and 3 kg",
        f"about {gate_kept('load 1')} % of the correction",
        f"keeps {gate_kept('new region')} %",
        "with 20 s of data",
        "at 0 to 2 kg, after",
        f"{mm(online, 'friction doubles')} against {mm('adaptive', 'friction doubles')} mm with "
        "20 s",
        f"worse at 3 kg, {mm(online, 'load 3')} against {mm('adaptive', 'load 3')} mm",
        # Discussion and limits.
        "5 s of motion",
        "up to 160 s",
        f"delay of {TRUE_ARM.delay_steps * DT * 1000:.0f} ms",
        # Captions.
        "20 s / 160 s of training motion",
        "the last 5 s",
        "with 95 % intervals",
        "20 s of training motion",
        "a change at 5 s",
        "20 s of data",
        f"running RMS over {50 * DT:.1f} s, stays for {250 * DT:.1f} s within 0.2 mm or 20 %",
    ]


def contact_phrases():
    """The section of the README on pushes, from results/part2/contact_*.csv."""
    first = str(contact.SEARCHES[0])
    rows = {r["detector"]: r for r in read_csv("part2/contact_summary.csv") if r["search"] == first}
    labels = {
        "momentum_plain": "Momentum observer, as it is",
        "observer_plain": "Disturbance observer, as it is",
        "momentum": "Momentum observer, slow average removed",
        "observer": "Disturbance observer, slow average removed",
        "load": "Load estimation",
        "ten": "Ten load parameters",
        "net": "Fixed network",
        "online": "Online last layer",
        "ten_net": "Parameters and a learned rest",
    }
    phrases = [
        f"| {label} | {100 * float(rows[n]['found_development']):.1f} % "
        f"| {1000 * float(rows[n]['delay_s_development']):.0f} ms "
        f"| {float(rows[n]['test_alarms_per_10_min']):.1f} |"
        for n, label in labels.items()
    ]
    test = len(TEST_SEEDS) * len(contact.TEST_LOADS) * contact.PUSH_REPEATS
    low, high = contact.FORCE
    phrases += [
        f"with {low:.0f} to {high:.0f} N for 0.05 to 0.5 s",
        "one false alarm in ten minutes",
        f"{test} test pushes, loads of 0 to {max(contact.TEST_LOADS):g} kg",
        "False alarms in 10 minutes |",
    ]

    h6 = {
        r["other"]: r
        for r in read_csv("part2/contact_h6.csv")
        if r["search"] == first and r["thresholds"] == "development"
    }
    best = next(r for r in h6.values() if r["best_other"] == "1")
    require(best["learned"] == "online" and best["other"] == "ten")
    require(float(best["found_gain_low"]) < 0 < float(best["found_gain_high"]))
    others = [h6[n] for n in NAMED]
    gains = [100 * float(r["found_gain"]) for r in others]
    later = [1000 * float(r["delay_change_s"]) for r in others]
    phrases += [
        f"{-1000 * float(best['delay_change_s']):.0f} ms earlier",
        f"finds {min(gains):.0f} to {max(gains):.0f} points more",
        f"{min(later):.0f} to {max(later):.0f} ms later",
    ]

    main = [n for n in labels if not n.endswith("_plain")]
    alarms = [float(rows[n]["test_alarms_per_10_min"]) for n in main]
    phrases.append(f"give {min(alarms):.0f} to {max(alarms):.0f} false alarms in ten minutes")
    for r in read_csv("part2/contact_rates.csv"):
        if r["search"] == first and r["detector"] in main:
            require(int(r["test_alarms_3kg"]) > 0.5 * int(r["test_alarms"]))
    phrases.append("most of them with 3 kg")

    weak = {
        r["detector"]: 100 * float(r["found"])
        for r in read_csv("part2/contact_weak_summary.csv")
        if r["thresholds"] == "development" and r["detector"] in main
    }
    require(max(weak, key=weak.get) == "ten_net")
    low, high = contact.WEAK_FORCE
    phrases.append(
        f"With {low:.0f} to {high:.0f} N (added after the results above) they find "
        f"{min(weak.values()):.0f} to {max(weak.values()):.0f} %"
    )
    phrases.append(f"{weak['ten_net']:.0f} % against {weak['ten']:.0f} % without it")

    reaction = read_csv("part2/contact_reaction_summary.csv")
    none = next(r for r in reaction if r["reaction"] == "none")
    peaks = [float(r["peak_n_median"]) for r in reaction if r["detector"] in labels]
    phrases.append(
        f"falls from {float(none['peak_n_median']):.0f} N to between "
        f"{min(peaks):.0f} and {max(peaks):.0f} N"
    )
    return phrases


def mixture_phrases():
    """Numbers of the README on random arms and on the weighted controllers."""
    arms = {
        float(r["load"]): r
        for r in read_csv("part2/other_arms_summary.csv")
        if r["controller"] == "meta"
    }
    count = int(arms[0.0]["arms"])
    require(int(arms[0.0]["arms_better"]) == 0)
    require(all(int(arms[m]["arms_better"]) == count for m in (1.0, 2.0, 3.0)))
    gains = [100 * float(arms[m]["gain"]) for m in (1.0, 2.0, 3.0)]
    worst = {
        r["controller"]: r for r in read_csv("part2/mixture_h7.csv") if r["conditions"] == "all"
    }
    light = {
        r["controller"]: r for r in read_csv("part2/mixture_h7.csv") if r["conditions"] != "all"
    }
    require(worst["mixture"]["verdict"] == "open" and light["mixture"]["verdict"] == "yes")
    require(all(worst[n]["where"] == "load 4" for n in ("mixture", "halves", "observer", "meta")))

    def percent(row, key="largest_loss"):
        return f"{100 * float(row[key]):.0f} %"

    table = {r["condition"]: r for r in read_csv("part2/mixture_summary.csv")}
    for m in ("0", "0.5", "1", "2"):
        row = table[f"load {m}"]
        require(float(row["halves_mm"]) < 1.05 * float(row["mixture_mm"]))
    rows = [
        f"| {label} | {percent(worst[n])} | {percent(light[n])} |"
        for n, label in {
            "mixture": "Weighted by their predictions",
            "halves": "Fixed mean of observer and learned features",
            "meta": "Learned features alone",
            "observer": "Disturbance observer alone",
            "adaptive": "Load estimation alone",
        }.items()
    ]
    return [
        *rows,
        f"On {count} random arms",
        "off by up to 10 %",
        f"without a load ({100 * float(arms[0.0]['gain']):.0f} %)",
        f"better at 1 to 3 kg (+{min(gains):.0f} to +{max(gains):.0f} %)",
        f"({percent(worst['mixture'], 'low')[:-2]} to {percent(worst['mixture'], 'high')})",
        "more than 10 % worse",
        f"in {worst['mixture']['number']} conditions",
        "| Largest loss | with 4 kg | without 4 kg |",
        "At 4 kg two of the 20 motions",
        f"typical motion it loses {percent(table['load 4'], 'loss_median_motion')}",
        "Up to 2 kg",
        "the column without 4 kg were added",
    ]


def readme_text():
    text = (ROOT / "README.md").read_text()
    text = re.sub(r"```.*?```", " ", text, flags=re.S)  # commands
    text = re.sub(r"\]\([^)]*\)", "]", text)  # link targets
    return text


def report_text():
    text = (ROOT / "paper" / "report.typ").read_text()
    captions = re.findall(r"caption: \[(.*?)\],?\n", text)
    text = re.sub(r"#figure\(.*?\n\) <\w+>", " ", text, flags=re.S)  # tables and images
    text = re.sub(r"^#(import|show|bibliography).*$", " ", text, flags=re.M)
    text = re.sub(r"@\w+", " ", text)  # citations and references
    return "\n".join([text, *captions])


def check(name, text, phrases):
    """Problems of one document: phrases that are missing and numbers left over."""
    text = " ".join(text.split())
    text = re.sub(r"\bH[1-8]\b", "H", text)  # names of the hypotheses
    problems = []
    phrases = [re.sub(r"\bH[1-8]\b", "H", " ".join(p.split())) for p in phrases]
    found = [p for p in phrases if p in text]
    problems += [f"{name}: not found: {p}" for p in phrases if p not in text]
    covered = np.zeros(len(text), bool)
    for phrase in found:
        for match in re.finditer(re.escape(phrase), text):
            covered[match.start() : match.end()] = True
    for match in re.finditer(r"\d+(?:[.,]\d+)*", text):
        if not covered[match.start() : match.end()].all():
            around = text[max(match.start() - 40, 0) : match.end() + 20]
            problems.append(f"{name}: unchecked number {match[0]} in: {around}")
    return problems


def main():
    require(TRAINING_DURATION == SECONDS[0] and len(TRAINING_SEEDS) == 10)
    require(len(VALIDATION_SEEDS) == 10 and HARMONICS == 3 and EstimatorSettings().lag == 0)
    statements()
    problems = check(
        "README.md", readme_text(), readme_phrases() + contact_phrases() + mixture_phrases()
    )
    problems += check("report.typ", report_text(), report_phrases())
    if problems:
        raise SystemExit("\n".join(problems))
    print("all numbers match")


if __name__ == "__main__":
    main()
