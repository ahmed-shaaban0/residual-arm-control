# Research plan, part 3: seven joints, delays and real recordings

Written on 31 December 2026, before any experiment of this part. Part 1 is in [plan.md](plan.md), part 2 in [plan2.md](plan2.md). Milestones 8 and 9 of part 2 come first. Papers read for this part are in [papers.md](papers.md).

## What is left open

So far the simple disturbance observer is hard to beat, and the reasons given for that were partly wrong. The answers rest on one simulated arm, built from simple shapes, with one set of errors in its masses and friction.

- **The delay.** Part 2 found that the network helps more the longer the delay is. But no controller predicted the state over the delay, which every good controller would do. The gain may be nothing else than a missing predictor.
- **Learning the right thing.** The networks learned one arm. A network that has seen thousands of arms could read the last half second of motion and know which arm it has in front of it, without any training on it.
- **A real arm.** Measured masses and inertias, limits, friction that is not a formula, and real recordings.

## Data and models

- **Franka Panda** in MuJoCo, model from the MuJoCo Menagerie (`https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/franka_emika_panda/`, Apache 2.0), with the disturbances of part 1: unknown load, friction, wrong masses, delay, noise.
- **Arms by chance.** The arm of part 1 and the Panda of the Menagerie with random masses, centres of mass, friction and loads: training range, and a wider range used for nothing but tests.
- **Real recordings.** Kuka arm that puts pegs into holes, 3,000 episodes with joint angles, joint speeds, contact and 50 force readings per step (Lee et al., 2018), in the Open X-Embodiment collection: `https://storage.googleapis.com/gresearch/robotics/stanford_kuka_multimodal_dataset_converted_externally_to_rlds/0.1.0/` (256 files, 34 GB, because of the pictures: read a few files and keep only the numbers). It has no motor torques, so it tests contact detection, not torque prediction. If a public set with measured torques of a seven-joint arm is found, it is added here with its source and licence.
- **The wide range of arms and the last 1,000 real episodes stay closed until milestone 16.**

## Questions and hypotheses

- **H9, the missing predictor.** With a prediction of the state over the delay, every controller of part 2 gets better at 8 ms and more, and the gain of the network over the observer falls below 5 % at up to 8 ms.
- **H10, a model with identified inertias.** On the Panda of the Menagerie the order of the controllers is the same as on the arm of part 1, and the observer is again within 10 % of the best one.
- **H11, reading the arm from its motion.** A small sequence model trained on thousands of random arms, with the last 0.5 s as its only knowledge of the arm, beats the observer by at least 10 % on new arms inside the training range at a delay of 8 ms or more. Outside the range it is worse than the observer.
- **H12, physics inside.** Networks with the structure of mechanics (Lutter et al., 2019), and physical parameters plus a small learned rest, need at most half of the data of a plain network, and lose less on faster motions and heavier loads than those in training.
- **H13, looking ahead.** Model predictive control with the learned rest beats torque control with the same model only where a limit is reached. Elsewhere both are within 5 %.
- **H14, real contact.** On the real recordings the order of the contact detectors from part 2 does not hold, because real friction and vibration are not in the simulation. A threshold set on a few minutes of the real arm repairs most of it.

How each hypothesis is decided is added here, with the date, before its test runs.

## Methods

1. **Predictor.** The model is simulated over the delay with the torques already sent, with and without the learned rest. All controllers get it and are tuned again with the same number of trials.
2. **Panda.** Same interface as the arm of part 1, so every controller runs on both. Checks: energy, gravity torque against MuJoCo, a tracking test with known answer.
3. **Sequence models.** A recurrent network and a small transformer (Bianchi Bazzi et al., 2024; Forgione et al., 2023), trained on simulated windows, input: joint angles, speeds and torques of the last 0.5 s, output: the missing torque now. Compared with the adaptation of a last layer from part 2 and with a network that is told the true parameters, which is the upper limit.
4. **Structure.** Plain network, mechanics network, parameters with a learned rest, with 5 to 160 s of motion.
5. **Looking ahead.** A small predictive controller with torque limits (CasADi), its computing time per step reported.
6. **A tube.** Conformal prediction (Lindemann et al., 2022) for the tracking error: a band that holds the error of 95 % of new motions, checked with new loads.
7. **Real contact.** The detectors of part 2 on the Kuka recordings; the measured force decides what a contact is.

## Milestones

- [ ] **10. The missing predictor.** Predictor, all controllers tuned again over the delay map of part 2, first answer to H9. The text of part 2 is corrected where this changes it.
- [ ] **11. A realistic Panda.** Model of the Menagerie with checks, all controllers, first answer to H10, an animation.
- [ ] **12. Reading the arm from its motion.** Random arms, sequence models, first answer to H11.
- [ ] **13. Physics inside.** Three structures, amounts of data, faster motions, first answer to H12.
- [ ] **14. Looking ahead.** Predictive control, limits, the tube, first answer to H13.
- [ ] **15. Real recordings.** Reader, contact detection, first answer to H14.
- [ ] **16. Final runs and paper.** Closed data opened once, best controllers on both arms with ten seeds, statistics, a paper of about eight pages (`paper/paper.typ`, `paper/paper.pdf`) on all three parts, README that a stranger understands in two minutes, every number checked against the result files.

## Small steps

- a paper from [papers.md](papers.md) read and noted, with one of its claims checked in simulation
- one row or column of the delay map with more seeds; a cell where a search did not settle
- the tracking band for one controller; the torque of one motion split into gravity, friction and rest
- the arm model checked against MuJoCo at random states; a test for a rule that so far only the text states
- repeated runs with other seeds for the result with the widest interval; one ablation of the best controller
- faster or simpler code for the slowest module, with a test that the results stay the same
- a figure or table of the README redrawn so that its message is clear without the text

## Changes

**2 January 2027, before any experiment of this part**

- The plan called the arm of part 1 planar and small. That was wrong: it has seven joints and the layout and limits of a Panda, but its links are simple shapes. H10 and milestone 11 would have asked a question that is already answered. They now ask whether the results hold for a Panda with identified link masses and inertias.
- One true arm is not enough. A check on 20 random arms ([plan2.md](plan2.md)) confirmed the first answer to H5, but only for that question and for errors of this size. Milestones 10 to 14 test on several random arms from the start, and their intervals cover the arms.
- Every gain over the observer is also reported against an observer of 1.78 Hz bandwidth and against the tuned one. Kim et al. (2026) report 28 % less error than an observer of that bandwidth. How much of such a gain is the slow observer is tested in `scripts/observer_speed.py`.

## Working rules

As in [plan2.md](plan2.md).
