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
