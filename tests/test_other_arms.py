import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import other_arms  # noqa: E402

from residual_arm.model import TRUE_ARM, with_load  # noqa: E402


def test_random_arms_differ_only_in_masses_and_friction():
    arm = with_load(TRUE_ARM, 1.0, (0.01, 0.0, 0.02))
    drawn = [other_arms.another_arm(n, arm) for n in other_arms.ARMS]
    assert drawn[3] == other_arms.another_arm(3, arm)
    assert len({d.mass_scale for d in drawn}) == len(drawn)
    for d in drawn:
        assert (d.load_mass, d.load_com) == (arm.load_mass, arm.load_com)
        assert (d.delay_steps, d.noise_q, d.noise_qd) == (2, arm.noise_q, arm.noise_qd)
        assert np.abs(np.array(d.mass_scale) - 1).max() <= other_arms.MASS
        for new, old in ((d.coulomb, arm.coulomb), (d.viscous, arm.viscous)):
            factor = np.divide(new, old)
            assert factor.min() >= 0.5 and factor.max() <= 2.0


def test_gain_is_paired_by_arm():
    """A controller 10 % better on every arm has a gain of 10 % without any spread."""
    rows = []
    for arm in other_arms.ARMS:
        for name, factor in (("observer", 1.0), ("meta", 0.9)):
            error = factor * (1 + arm)
            rows.append({"controller": name, "load": 0.0, "arm": arm, "hand_rms_mm": error})
    gain = next(r for r in other_arms.summarize(rows) if r["controller"] == "meta")
    assert (gain["gain"], gain["gain_low"], gain["gain_high"]) == (0.1, 0.1, 0.1)
    assert gain["arms_better"] == len(other_arms.ARMS)
