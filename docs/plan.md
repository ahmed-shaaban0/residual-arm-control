# Research plan: a robot arm that learns what its model misses

## Question

A model-based controller tracks well only if its model is right. When the arm carries an unknown load, or friction changes, it is not. A neural network can learn the missing torque from data. **How many seconds of motion does it need before it beats good classical controllers, and can the controller notice when the network is outside what it has seen and stop trusting it?**

## Hypotheses (written before any experiment)

- **H1.** With 20 s of data or less, a learned residual tracks better than computed torque with the nominal model.
- **H2.** Outside the payloads seen in training, the plain residual is worse than classical payload estimation. Gating it by its own uncertainty removes most of that harm.
- **H3.** Updating only the last layer online is as good as classical payload estimation for a changed load, and better when the change is friction, which the classical method does not model.

A hypothesis that turns out wrong is reported as wrong.

## Robot and simulation

- Seven-joint arm in MuJoCo, with joint layout, masses and torque limits close to a Franka Panda, described in one file in this repository. Torque control at 500 Hz.
- **Nominal model:** what the controller believes. No load, no friction, link masses off by up to 10 %.
- **True arm:** a load of 0 to 3 kg with an unknown centre of mass, Coulomb and viscous joint friction, a short actuator delay, sensor noise.
- Reference motions: smooth random joint trajectories for training, and unseen ones for testing, plus circles and figure-eights of the hand.

## Controllers

1. **PD with gravity compensation.**
2. **Computed torque** with the nominal model.
3. **Computed torque with payload estimation:** recursive least squares on the load's mass and centre of mass. This is the classical adaptive baseline, and it is tuned with the same care as the learned methods.
4. **Residual network:** computed torque plus a network that predicts the missing torque from joint position, velocity and desired acceleration.
5. **Gated residual:** an ensemble of five networks. The correction shrinks as the ensemble disagrees, with the scale set on validation data, so far from the training data the controller falls back to the nominal model.
6. **Online residual:** the features stay fixed and the last layer is updated while the arm moves, with Bayesian linear regression and forgetting.

All methods use the same feedback gains, chosen once for the nominal controller on validation motions.

Settled while building milestone 1, on development motions only:

- One bandwidth sets the gains. PD uses them as matrices, scaled by the nominal mass matrix at the home posture. Gains scaled joint by joint became unstable well below the chosen bandwidth, because the joints are strongly coupled. That would have made PD a weak baseline.
- The load estimator is tuned on three development conditions: 1 kg, 1.5 kg, and 1.5 kg picked up half-way. Its tuning chose a very short memory (0.02 s, one measurement window). It then also absorbs part of the friction. H3 assumes that the classical method does not model friction, so its test has to take this into account.

Settled while building milestone 2, on development motions only:

- Networks: two tanh layers of 64 units, trained for 100 steps. On average, shorter and longer training gave a higher closed-loop error.
- The gate keeps exp(-(d/s)²) of the correction, with d the disagreement of the ensemble and s a factor times its 95 % point on validation data. The factor is the smallest that raises the error with the trained load by at most 5 %. Choosing it on the other development loads would only open the gate, since a larger correction always helps there.
- The validation data for the gate scale (50 s of motion) is not counted in the seconds of training data.
- A control was added: the online update on untrained features, tuned in the same way. It shows how much of the online result comes from the offline training.

Settled before running milestone 3, before any of its results:

- A seventh controller is added: a **disturbance observer**, computed torque plus a running estimate of the missing torque on each joint. It is the online update with a constant as its only feature. It is tuned on the same grid and development conditions as the online update.
- Changes happen at 5 s of a 10 s motion: a 2 kg load is picked up, a 2 kg load is dropped, or friction doubles with the 1 kg load. Errors after a change are taken over the last 5 s. The recovery time is the time until the error, as a running RMS over 0.1 s, stays for 0.5 s within 0.2 mm or 20 % (the larger) of a run that had the new condition from the start.
- Unfamiliar motion, with the 1 kg load: 1.6 times faster, and a region outside the training motions (joint 2 centred at 0.8 rad, training stays below 0.4 rad; half the swing, so these motions are also slower). The region is outside the training data, not cut out of it.
- The classical controllers are also run on an arm without friction, to see how much of the load estimation's gain comes from friction.
- Judging H1: with 20 s or less, the 95 % interval of residual minus computed torque lies below zero; reported for every load.
- Judging H2: outside the trained load, the residual is worse than load estimation (interval above zero), and the gate removes more than half of that difference.
- Judging H3: on the error after a change, online minus load estimation. "As good" means the interval does not lie above zero, "better" that it lies below zero.

## Experiments

- **Data:** 5, 10, 20, 40, 80 and 160 s of training motion.
- **Load:** trained with 1 kg, tested with 0, 0.5, 1, 2 and 3 kg.
- **Change during the motion:** the load is picked up or dropped, or friction doubles, half-way through.
- **Unfamiliar motion:** faster than training, and in a region of the workspace that was left out.
- Ten training seeds and 20 test motions per cell. Metrics: hand position error (mm), joint error, worst error, torque used, share of time at the torque limit, time to recover after a change. 95 % bootstrap intervals, paired by test motion.

## Milestones

- [x] **1. Arm and classical control.** MuJoCo model, nominal and true arm, trajectory generator, controllers 1 to 3, tests (inverse dynamics matches the simulator, computed torque is near perfect when the model is right, payload estimation finds a known load), continuous integration, an animation.
- [x] **2. Learning.** Data collection, residual network, ensemble and gate, online last layer, tests, first tracking results.
- [x] **3. Experiments.** The four experiments with ten seeds, statistics, figures, hypotheses checked one by one, computation time per control step.
- [x] **4. Report.** Four-page report in `paper/`, final README, every number checked against the result files.

The second part, milestones 5 to 9, is planned in [plan2.md](plan2.md).

## Working rules

- Every number in the README and the report comes from a script in this repository. Raw results are stored in `results/` as CSV or JSON, with seeds and settings.
- Settings are chosen on training or development conditions, never on test conditions, and baselines are tuned with the same care as the proposed method.
- Negative results and wrong hypotheses are reported like any other result. If the plan has to change, it is changed here, with the reason.
- `docs/log.md` is the lab log: short dated entries with what was done, the main numbers, decisions and open problems.
- `ruff` and the tests pass on every commit. Large jobs save partial results and can resume.
- The report is written in Typst (`paper/report.typ`, `paper/report.pdf`), four pages in two columns: abstract, question, related work, method, experiments, results with intervals, the hypotheses one by one, limits. It cites the works in `docs/references.bib`, each only for what it says.
- The final README starts with the main result and figure, followed by the results table, how it works, how to run it, limits and a link to the report. A script checks every number in the README and the report against the result files.

## Known limits

Simulation only. The load is rigid, contacts are not studied, and the uncertainty of an ensemble is a heuristic without a guarantee.
