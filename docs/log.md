# Lab log

## 2026-12-24: milestone 1, arm and classical control

**Done**

- Seven-joint arm in `residual_arm/panda.xml`, built from capsules and boxes. Nominal and true arm.
- Random joint motions, circle and figure eight of the hand (joint 3 held fixed in the inverse kinematics).
- PD with gravity compensation, computed torque, computed torque with recursive least squares on the load.
- Tests, continuous integration, classical comparison, animation.

**True arm** (fixed, in `model.py`): link masses times 0.91 to 1.09, Coulomb friction 0.2 to 1.2 Nm, viscous friction 0.2 to 1.0 Nm s/rad, delay 2 control steps (4 ms), noise 1e-4 rad and 5e-3 rad/s. The load's centre of mass is drawn per motion within 5 cm sideways and -3 to 8 cm along the hand.

**Gain** (`results/tuning_gain.csv`, computed torque, 1 kg, 10 validation motions): bandwidth 40 rad/s. Rule: lowest error among bandwidths where tripling the delay raises error and torque roughness by less than 10 %. From 50 rad/s the delayed loop starts to chatter. PD was also checked: at 40 rad/s it is fine with the true delay of 4 ms but not with 12 ms.

**PD gains.** A first version scaled PD gains by the diagonal of the mass matrix. It chattered from about 20 rad/s, since the eigenvalues of M(q)^-1 diag(M) reach about 10 on this arm. Using the full mass matrix at the home posture fixed it.

**Estimator** (`results/tuning_estimator.csv`): window 10 steps, memory 0.02 s, noise scale 0.3, prior 2 kg and 0.05 kg m. An earlier, coarser grid also tried windows of 20 steps, an assumed delay of 2 steps and longer memories; none helped. The best error for each memory was 0.400 mm (0.02 s), 0.406 (0.05 s), 0.418 (0.1 s), 0.441 (0.2 s), 0.499 (0.5 s). The optimum sits at the lower edge, where the memory equals one window, and the curve is flat there.

**Main numbers** (20 test motions, hand RMS in mm, loads 0 / 0.5 / 1 / 2 / 3 kg)

- PD: 1.02 / 1.49 / 2.41 / 4.48 / 6.61
- Computed torque: 0.71 / 1.29 / 2.23 / 4.24 / 6.28
- With load estimation: 0.66 / 0.50 / 0.37 / 0.29 / 0.28
- Speed on one core (Intel Xeon, 2.6 GHz): about 41,000 (PD), 42,000 (computed torque) and 24,000 (with estimation) steps per second.

**Observations**

- At this gain PD is only slightly worse than computed torque.
- With the tuned short memory the estimator finds a known mass within 0.1 kg but not the centre of mass. With a 2 s memory and no friction it finds both.
- The classical adaptive baseline is strong. H1 and H2 may well turn out wrong.

**Open**

- A friction-aware classical estimator is not in the plan. Milestone 3 should say how much of the estimator's gain comes from friction.
- Mid-motion changes of load and friction are supported by `simulate` but not yet evaluated.

## 2026-12-25: milestone 2, learned methods

**Done**

- Training data from computed torque with a 1 kg load: inputs (q, qd, qdd) and the torque the nominal model misses, over windows of 20 ms. Only measured states and commanded torques.
- Ensemble of five small networks in NumPy, gate, Bayesian linear regression with forgetting on the last layer of one member. Tests.
- The load estimator now uses the shared window code. The classical results did not change.
- Tuning (`scripts/tune_learned.py`), first tracking results (`scripts/evaluate_learned.py`): 6 data sizes, 5 training seeds, 5 loads.

**Tuned** (development training seed, validation motions): width 64, weight decay 1.0, 100 steps (a side check with 25, 50 and 75 steps at weight decay 1.0 was worse); gate factor 4; online memory 0.02 s, prior 1.0. Weight decay hardly matters at 100 steps. The online memory is at the lower edge of the grid, one window, as for the estimator.

**Main numbers** (hand RMS in mm on 20 test motions, loads 0 / 1 / 3 kg)

- Residual, 20 s: 2.01 / 0.95 / 4.52. 160 s: 2.02 / 0.60 / 4.34.
- Gated, 20 s: 1.95 / 0.95 / 4.57.
- Online, 20 s: 0.17 / 0.14 / 0.38. 160 s: 0.17 / 0.12 / 0.33.
- Online, untrained features: 0.11 / 0.16 / 0.52.
- Load estimation: 0.66 / 0.37 / 0.28.

**Observations**

- H1 holds for the trained load only, so far. H2: the gate has removed almost none of the harm. H3: not testable yet, since friction changes are not evaluated.
- The gate stays almost open everywhere (mean 0.92 to 0.97 on validation motions). At a factor of 2 it costs more than 5 % on familiar motion. The disagreement grows too little away from the data, perhaps because such short training keeps the members close to each other. Not checked.
- The untrained control is close to the trained online method at light loads and clearly worse at 2 and 3 kg. A claim that learning helps online has to rest on the difference between the two.

**Open**

- Ten seeds, changes during the motion, friction, unfamiliar motion, time per control step.
- The online method and the estimator both use a 20 ms memory. A simple disturbance observer would be a fair further baseline.

## 2026-12-26: milestone 3, experiments

**Done**

- Disturbance observer as a further baseline, tuned on the development conditions of the online update (`results/tuning_observer.csv`): memory 0.02 s, prior 0.001, both at the lower edge of the grid.
- Rules for judging H1 to H3 written into the plan before the runs. The first results of milestone 2 were already known.
- `scripts/experiments.py`: 44,940 runs, ten training seeds, about an hour on 4 cores. It replaces `evaluate.py` and `evaluate_learned.py`; `scripts/analyze.py` replaces `figures.py`. The gate values are now in `results/experiments.csv` instead of a separate check.
- Time per control step (`results/speed.json`).

**Main numbers** (hand RMS in mm; load estimation / observer / online with 20 s)

- 1 kg: 0.37 / 0.13 / 0.14. 3 kg: 0.28 / 0.32 / 0.38.
- After a 2 kg pick-up: 0.35 / 0.25 / 0.32. After a drop: 0.71 / 0.20 / 0.31. After friction doubles: 0.88 / 0.18 / 0.21.
- Fixed residual with 20 s at 0 / 1 / 3 kg: 2.01 / 0.93 / 4.50.

**Hypotheses**

- H1: holds near and above the trained load, fails at 0 kg.
- H2: the residual is worse than load estimation outside the trained load; the gate does not remove the harm.
- H3: holds except at 3 kg, but the observer does as well or better in most conditions, so it is not evidence for learning.

**Observations**

- Without friction, load estimation has 0.08 to 0.17 mm. Friction hurts it; it does not explain its gain over computed torque.
- The observer's advantage probably depends on the short delay and small noise. Not tested.
- Recovery after a change takes under 0.25 s on average for every controller, measured against its own level under the new condition.
- At 1 kg on the circle and figure eight (20 s): observer 0.10 and 0.10, online 0.12 and 0.13, load estimation 0.35 and 0.33, residual 0.81 and 0.68.

**Open**

- Report and final README (milestone 4), including a script that checks the numbers against the result files.
- Robustness to longer delay and more noise is not part of the plan and was not run.

## 2026-12-27: milestone 4, report and README

**Done**

- `paper/report.typ` and `paper/report.pdf`: four pages in two columns, author Ahmed Shaaban. `scripts/build_report.py` builds it. Its tables are read from `results/`.
- `scripts/analyze.py` also writes larger-lettered copies of the two figures to `paper/figures/`. The axis labels of the README figures are slightly shorter; the data did not change.
- `scripts/check_numbers.py` checks the numbers written in the README and the report against the result files and settings, and some of the comparisons stated in words. A test runs it.
- README in the order of the working rules; status line removed.

**Checks of earlier work**

- `analyze.py` rewrote the summary, the hypothesis checks and the figures without any change.
- Rerun of 2,850 of the 44,940 runs (classical controllers, 20 s seed 0, 160 s seed 3, untrained features seed 5): hand RMS error equal to the stored one within 0.001 mm in all.
- Not rerun: the other runs, the tuning, the timing. The animation was not rendered again, since this machine has no OpenGL.

**Open**

- Nothing from the plan. Longer delays, more noise and training across several loads would be the next questions; none was run.

## 2026-12-29: milestone 5, delay and noise

**Done**

- `residual_arm/delay.py`: controllers that know the actuator delay, and the network plus observer. With a delay of zero they equal the controllers of the first part (tested).
- `scripts/delay_noise.py`, `scripts/analyze_delay_noise.py`, `scripts/repeat_rows.py`. Results in `results/part2/`: 20 cells, 8 controllers, about 50,000 test runs.

**Mistakes found**

- `Window` with an assumed delay took the unknown torques before the start as zero. It now waits for the delay. No result of the first part used it, except the side check that an assumed delay does not help the load estimator. Repeated on development motions: 0.400 mm without, 0.405 mm with an assumed delay of two steps, so that statement stands.
- The first search was stopped after 6 of 20 cells: it refined settings that the robustness rule rejected later. The second was stopped before its first cell was finished, because it was too slow. Neither had touched a test motion. The plan describes the final one.
- The runs with 20 s of training motion have three training seeds instead of ten, to save time.

**Main numbers** (hand RMS in mm, noise as before, 2 kg; better observer / with network)

- 4 ms: 0.10 / 0.08. 12 ms: 0.36 / 0.30. 20 ms: 0.96 / 0.68.
- 20 ms with 30 times the noise: 3.01 / 2.63.
- H4: rule met in 18 of 20 cells. The part about noise and the boundary is wrong. Without a load the network does harm. Details in the plan.

**Checks**

- 40 random test rows (10 per noise level) computed again in fresh processes, training included: all equal.
- The settings of the first part at 4 ms and the old noise give the old errors at 2 kg (0.19 observer, 0.29 load estimation).
- Tuning, training and test motions do not overlap (tested).
- Repeated search in four cells: about equal at 4 and 8 ms except one controller, up to almost three times worse at 12 and 20 ms. The repeat did not include the last step, where controllers try each other's settings, so it overstates the spread of the full tuning.

**Open**

- The network knows one load only. Milestone 6 trains on many.
- Changes during the motion were not run with long delays.
- Several settings sit at the lower edge of the memory range (5 ms) at 20 ms delay, where the observer already uses little more than one window.

## 2026-12-30: milestone 6, learning across loads

**Done**

- `residual_arm/meta.py` (outer loop with hand-written gradients, checked against differences), `residual_arm/physics.py` (ten load parameters, offsets, learned rest).
- `scripts/loads.py`, `scripts/analyze_loads.py`. 7 controllers tuned with 150 trials each, three searches; tests in `results/part2/loads.csv`. Protocol written into the plan before tuning.

**Main numbers** (hand RMS in mm, 160 s; observer / outer-loop features)

- 0 kg: 0.060 / 0.070. 2 kg: 0.102 / 0.088. 3 kg: 0.166 / 0.135. 4 kg: 2.14 / 2.11.
- H5 not supported. Trained on 1 kg only the features are no worse, so "one load held learning back" is wrong.

**Checks**

- `repeat_rows.py 42 0 loads`: 42 rows computed again in fresh processes, training included, all equal.
- Training, tuning and test motions do not overlap (tested). The rest network is told the training loads; no test load or motion reaches any training or tuning.
- Tuned settings of all online controllers ended at bandwidth 65 to 67, so bandwidth does not explain the gaps.

**Open**

- The filter's results depend on the search. 3 and 4 kg means hang on one or two motions at the torque limit.

## 2026-12-31: milestone 7, contact

**Done**

- `residual_arm/contact.py` (pushes, obstacle, seven detectors on many runs at once), `scripts/contact.py`, `analyze_contact.py`, `animate_contact.py`. `simulate` takes forces from outside. Protocol written into the plan before tuning. 100 trials per detector, three searches, ten training seeds for the learned ones.

**Main numbers** (share found, mean delay; 10 to 40 N)

- Momentum 96.6 %, 30 ms. Disturbance observer 97.5 %, 32 ms. Ten load parameters 98.6 %, 43 ms. Online last layer 98.6 %, 37 ms. Parameters and learned rest 99.4 %, 44 ms.
- H6 rule met in all three searches, gain small. Details in the plan.

**Checks**

- `repeat_rows.py 40 0 contact`: 40 delays computed again from new runs and networks, all equal (thresholds read from the stored file).
- Tuning, calibration, test and training motions do not overlap (tested). No detector sample changes when the run is cut short (tested). Batched estimators match the controller classes (tested).
- Baselines were a risk: without removing a slow average the observers would have looked far worse (47 %). Every detector got the same post-processing.
- The best baseline time constants of momentum observer and network lie at the lower end of the range; widening it on development data changed the score by less than 0.002.

**Changes after seeing results**

- Pushes of 3 to 10 N, because the planned ones are found almost always. Settings and thresholds unchanged.

**Open**

- False alarms on the test motions are 3 to 7 times the intended rate, mostly at 3 kg.
- The animation was rendered with OSMesa and PyOpenGL 3.1.9.

## 2027-01-02: milestone 8, first piece, the second arm

**Done**

- Plan of the third part added (`docs/plan3.md`). Milestones 8 and 9 of part 2 still come first.
- KUKA LBR iiwa 14 (`residual_arm/iiwa.xml`, MuJoCo Menagerie at commit 75baad4, licence beside it), with the first arm's hand. `residual_arm/arms.py` holds each arm's limits and home posture; torque and speed limits of the iiwa from the Drake models repository.
- Model, trajectories, simulation and computed torque take the arm as an argument; the default is the first arm.

**Checks**

- Both arms: gravity torque equals the slope of the potential energy, random motions stay within joint and speed limits, computed torque with the right model follows a motion within 0.005 rad.
- The speed limits of the iiwa are lower than the first arm's, so the same seed gives slower motions on it.
- No results yet: nothing was tuned or compared on the iiwa.

**Open**

- The other controllers, the load estimator and the delayed controllers still use the first arm's model and torque limits. They need the arm as an argument before H8.
- The plan asks for the order of the controllers on the second arm: fix its true-arm disturbances (friction in Nm was chosen for the first arm) in the plan before tuning. Then the weighted experts (H7) and elastic joints.
- `ruff format` of the current version wants to reformat eight older files; done in a commit of its own.

**A mistake and its correction**

- The second arm and the formatting were pushed although the number check failed and `ruff check` found one long line: the commands did not stop on a failure. The check did not know the "14" of the iiwa's name in the README, and the long line came from the formatter. Both fixed; all tests and both ruff commands pass after the fix.

## 2027-01-02: review of parts 1 and 2, weighted experts (H7)

**Review**

- Stored rows drawn at random and computed again in fresh processes: 24 of `loads.csv` and 2 times 12 of `delay_noise.csv`, all equal. The 24 and one set of 12 ran after `delay.py` had been split for the mixture, so that change altered nothing in them.
- Weakest claim: the answer to H5 rested on one true arm, and no interval covered that. Protocol written and pushed, then 20 random arms with networks trained on each (`scripts/other_arms.py`). The pattern holds on every arm, the verdict on H5 stays.

**H7**

- `residual_arm/mixture.py`, `scripts/mixture.py`. 36 settings tried in tuning; the best is 0.3 s of memory and a width of 3.
- Open by the rule: largest loss 9 %, interval 5 to 69 %. A fixed mean of the observer and the learned features does about as well up to 2 kg. Details in the plan.

**Paper**

- Kim et al. (2026), note in `docs/papers.md`. A faster observer gains more than a network on top of the slow one (`scripts/observer_speed.py`).

**Mistakes and corrections**

- `docs/plan3.md` called the arm of part 1 planar. It has seven joints. H10 and milestone 11 are corrected, with a note in the plan.
- The first comparison for H7 had equal weights for all four experts, which is easy to beat because computed torque is among them. The mean of the two best experts was missing and is the harder test.

**Open in milestone 8**

- The other controllers and the load estimator need the arm as an argument (see the entry before), then the true-arm disturbances of the iiwa in the plan, tuning, H8, elastic joints.
- H7 with ten training seeds (milestone 9). A rule that notices a heavy load, for example by the estimated mass, would have to be tuned with loads above 2 kg.
