"""The tuning and the reading of the delay and noise map."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import delay_noise as dn  # noqa: E402
from analyze_delay_noise import regions  # noqa: E402


def test_development_training_and_test_motions_do_not_overlap():
    training = {
        10000 + 100 * s + k for s in [*dn.TRAINING_SEEDS, dn.DEVELOPMENT] for k in range(32)
    }
    assert not set(dn.TUNING_SEEDS) & set(dn.TEST_SEEDS)
    assert not training & (set(dn.TUNING_SEEDS) | set(dn.TEST_SEEDS))
    assert max(dn.TUNING_LOADS) < max(dn.TEST_LOADS)


def test_a_point_and_its_settings_belong_together():
    for name, keys in dn.TUNED.items():
        settings = dn.candidate(name, dn.position_of(dn.START))
        assert settings == {key: pytest.approx(dn.START[key]) for key in keys}


def test_stopping_early_does_not_change_a_score_that_can_win(monkeypatch):
    monkeypatch.setattr(dn, "TUNING_SEEDS", [1000])
    monkeypatch.setattr(dn, "TUNING_DURATION", 1.0)
    controller = dn.build("computed_torque", {"bandwidth": 40.0}, 2)
    full = dn.score(controller, 2, 1, np.inf)
    assert dn.score(controller, 2, 1, 1.01 * full) == full
    assert dn.score(controller, 2, 1, 0.5 * full) > 0.5 * full


def test_only_controllers_that_know_the_delay_assume_one():
    assert dn.assumed_delay("observer", {}, 6) == dn.assumed_delay("combined", {}, 6) == 0
    assert dn.assumed_delay("observer_delay", {}, 6) == dn.assumed_delay("residual", {}, 6) == 6
    assert dn.assumed_delay("online", {"knows_delay": False}, 6) == 0


def test_regions_need_both_loads_and_a_shared_side():
    lower = {(1, 1), (2, 1), (4, 3)}  # the first two share a side, the third touches a corner
    rows = [
        {
            "delay_ms": 2 * d,
            "noise": n,
            "result": "lower"
            if (d, n) in lower or ((d, n) == (10, 30) and load == 1)
            else "higher",
        }
        for d, n in dn.CELLS
        for load in (1, 2)
    ]
    assert regions(rows, "lower") == [[(2, 1), (4, 1)], [(8, 3)]]
