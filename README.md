# A Robot Arm That Learns What Its Model Misses

Learned residual dynamics with an uncertainty gate, compared with classical adaptive control.

A model-based controller tracks well only if its model is right. When a robot arm carries an unknown load, or its friction changes, it is not. This project trains a neural network to predict the missing torque from a few seconds of motion, lets the controller notice when the network is outside what it has seen, and compares the result with well-tuned classical controllers. Everything is simulated.

## Main result

A quickly updated estimate of the missing torque matters far more than what was learned offline. A disturbance observer, which needs no training data, is as good as or better than the learned controllers in most conditions.

How many seconds does a learned method need to beat the classical ones? Against computed torque, 5 s are enough at 1 to 3 kg. Against load estimation, the fixed residual network does not get there with 160 s. The online update does with 5 s at 0 to 2 kg, but so does the observer with none.

![Tracking error against seconds of training motion](docs/figures/main.png)

Hand position error in mm (RMS), mean over 20 test motions of 10 s on the true arm: unknown load, joint friction, link masses off by up to 10 %, a 4 ms actuator delay and sensor noise. The networks are trained on motion with a 1 kg load only and averaged over ten training seeds. Where two numbers are given, they are for 20 s and 160 s of training motion. After a change the error is that of the last 5 s.

| Condition | Computed torque | Load estimation | Disturbance observer | Residual network | Gated residual | Online last layer | Online, untrained features |
|---|---|---|---|---|---|---|---|
| 0 kg | 0.71 | 0.66 | 0.10 | 2.01 / 2.02 | 1.95 / 1.96 | 0.17 / 0.17 | 0.10 |
| 0.5 kg | 1.29 | 0.50 | 0.11 | 1.16 / 1.05 | 1.11 / 1.00 | 0.14 / 0.13 | 0.12 |
| 1 kg (trained) | 2.23 | 0.37 | 0.13 | 0.93 / 0.60 | 0.93 / 0.61 | 0.14 / 0.12 | 0.16 |
| 2 kg | 4.24 | 0.29 | 0.19 | 2.51 / 2.31 | 2.56 / 2.36 | 0.21 / 0.18 | 0.29 |
| 3 kg | 6.28 | 0.28 | 0.32 | 4.50 / 4.34 | 4.56 / 4.39 | 0.38 / 0.34 | 0.52 |
| 2 kg picked up | 4.26 | 0.35 | 0.25 | 2.51 / 2.33 | 2.56 / 2.38 | 0.32 / 0.31 | 0.36 |
| 2 kg dropped | 0.83 | 0.71 | 0.20 | 2.05 / 2.05 | 1.99 / 1.99 | 0.31 / 0.31 | 0.29 |
| friction doubles (1 kg) | 2.61 | 0.88 | 0.18 | 1.33 / 1.08 | 1.34 / 1.09 | 0.21 / 0.19 | 0.23 |
| faster motion (1 kg) | 2.21 | 0.44 | 0.18 | 1.12 / 0.83 | 1.12 / 0.85 | 0.20 / 0.18 | 0.20 |
| new region (1 kg) | 3.01 | 0.46 | 0.15 | 1.23 / 0.92 | 1.25 / 1.02 | 0.15 / 0.14 | 0.18 |

PD with gravity compensation, 95 % bootstrap intervals, differences paired by test motion, worst errors, torque use and recovery times are in [results/summary.csv](results/summary.csv).

## The three hypotheses

They were written before any experiment. The rules for judging them were added to [the plan](docs/plan.md) before the final experiments, after the first results of milestone 2 had been seen.

- **H1, a residual learned from 20 s or less beats computed torque: true near and above the trained load, wrong without a load.** At 1 to 3 kg it has the lower error even with 5 s, at 0.5 kg with 10 and 20 s. At 0 kg it is much worse (2.01 against 0.71 mm with 20 s), because it adds the torque for a load that is not there.
- **H2, outside the trained load the plain residual is worse than load estimation, and gating removes most of that harm: the first part holds, the second is wrong.** The gate removes at most 9 % of the difference at 0 and 0.5 kg, and adds to the error at 2 and 3 kg. It keeps about 97 % of the correction at every load, because a new load hardly changes the network's inputs. In the new region it closes a little more (93 %), although the correction still helps there.
- **H3, updating the last layer online matches load estimation for a changed load and beats it for changed friction: mostly true, but not thanks to learning.** It is better than load estimation at 0 to 2 kg, after picking up or dropping a load and after friction doubles (0.21 against 0.88 mm). It is worse at 3 kg (0.38 against 0.28 mm with 20 s). The disturbance observer, which is the same update with nothing learned, does as well or better on most of these.

## What offline training adds

- Against the same online update on untrained features, training helps with heavy loads (0.34 against 0.52 mm at 3 kg with 160 s) and in the new region (0.14 against 0.18 mm).
- Against the disturbance observer the gain is at most 0.02 mm, in the new region, and at 1 and 2 kg and after enough training. With no load, a dropped load or a picked-up load the observer is clearly better.
- The fixed residual never reaches load estimation, at any load or amount of data.
- Friction does not explain the success of load estimation. Without friction its error is 0.08 to 0.17 mm at 0 to 3 kg; with friction it is 0.28 to 0.66 mm.

![Error over time around a change](docs/figures/changes.png)

A load picked up or dropped makes a short spike of error in the fast adaptive controllers. On average all controllers are back near their own level for the new condition within 0.25 s. That level differs a lot between them.

## Longer delays and more noise

First result of the [second part](docs/plan2.md). The delay goes from 2 to 20 ms and the sensor noise up to 30 times the level above, and every controller is tuned again in each of the 20 cells. The question is whether the disturbance observer still wins, or whether a network trained on 160 s with a 1 kg load helps when it is added to the observer.

![Change of the hand error when a network is added to the observer](docs/figures/delay_noise.png)

Each cell shows the hand error in mm of the better observer, then with the network added, on the 20 test motions. (n.s.): the 95 % interval contains zero.

- **The network helps at 1 and 2 kg, and more so with a longer delay.** The error is lower for both loads in 18 of the 20 cells. The largest gain is 29 %, at 20 ms.
- **More noise makes it help less, not more.** We expected the opposite.
- **Without a load it does harm.** Added to the same observer with the same settings, on development motions, it raises the error in every cell, by up to 46 %.
- With 20 s of training motion the gain holds for both loads in only 7 cells.

![The same comparison with equal settings, for four loads](docs/figures/delay_noise_loads.png)

## Training on many loads

Is the observer ahead because the networks saw only one load? Here the features are trained on loads drawn from 0 to 2 kg and on changing friction, and only the last layer is updated while the arm moves. The hypothesis (H5) asked for an error at least 10 % below the observer's at every load from 0 to 4 kg. **It is not supported.**

Hand error in mm with 160 s of training motion, features from an outer loop over short pieces of motion:

| Load | 0 kg | 0.5 kg | 1 kg | 2 kg | 3 kg | 4 kg |
|---|---|---|---|---|---|---|
| Disturbance observer | 0.060 | 0.063 | 0.073 | 0.102 | 0.166 | 2.14 |
| Learned features | 0.070 | 0.067 | 0.068 | 0.088 | 0.135 | 2.11 |
| Gain over the observer | -18 % | -5 % | +6 % | +14 % | +19 % | +2 % |

![Error and gain over the observer against the load](docs/figures/loads.png)

- The learned features help with heavy loads and do harm with light ones.
- Training on many loads did not help: the same features trained on the 1 kg load only are as good or better at every load.
- With 4 kg the wrist motor reaches its limit in some motions. They decide the mean for every controller.
- A filter on the ten inertial parameters of the load, with or without a learned rest, is not reliably better than the observer: the result changes with the random numbers of the tuning.

Details are in [the plan](docs/plan2.md), all gains with their intervals in [the table of gains](results/part2/loads_h5.csv).

**Is this true only for the one arm of the tests?** No. On 20 random arms, with link masses off by up to 10 % and friction between half and double, and the networks trained again on each, the features are worse than the observer without a load (-14 %) and better at 1 to 3 kg (+8 to +15 %) on every single arm ([table](results/part2/other_arms_summary.csv)).

## Feeling a push

The arm moves with a load that it does not know and is pushed on the hand or the forearm with 10 to 40 N for 0.05 to 0.5 s. A detector raises an alarm when the torque that its model cannot explain passes a threshold, set on development motions for one false alarm in ten minutes. The hypothesis (H6) was that a learned model of the ordinary torque finds pushes earlier or misses fewer.

640 test pushes, loads of 0 to 3 kg:

| Detector | Pushes found | Mean delay | False alarms in 10 minutes |
|---|---|---|---|
| Momentum observer, as it is | 46.7 % | 64 ms | 20.2 |
| Disturbance observer, as it is | 47.3 % | 61 ms | 20.2 |
| Momentum observer, slow average removed | 96.6 % | 30 ms | 6.7 |
| Disturbance observer, slow average removed | 97.5 % | 32 ms | 5.8 |
| Load estimation | 96.4 % | 32 ms | 6.3 |
| Ten load parameters | 98.6 % | 43 ms | 6.0 |
| Fixed network | 96.1 % | 32 ms | 2.9 |
| Online last layer | 98.6 % | 37 ms | 5.1 |
| Parameters and a learned rest | 99.4 % | 44 ms | 3.3 |

![Pushes found and delay against the rate of false alarms](docs/figures/contact.png)

- **The observer can tell a push from a load** once a slow average is removed from its signal. We had written that it cannot.
- **The rule for H6 is met, but the gain is too small to matter.** The learned detector with the best development score (online last layer) finds as many pushes as the best one without learning (ten load parameters), 6 ms earlier. It finds 1 to 2 points more than the two observers and load estimation, 3 to 5 ms later.
- **The thresholds do not hold on new loads.** The test motions give 3 to 7 false alarms in ten minutes instead of one, most of them with 3 kg.
- **Weaker pushes separate the detectors more.** With 3 to 10 N (added after the results above) they find 38 to 55 %; the learned rest gives the most, 55 % against 49 % without it.
- **Reacting helps, whichever detector raises the alarm.** Against a stiff obstacle the median peak force falls from 249 N to between 88 and 100 N, by stopping or by yielding.

![A push of the arm and the signals of three detectors](docs/figures/push.gif)

## One controller for everything

Nobody knows the load in advance. So four controllers (computed torque, load estimation, observer, learned features) run side by side, and their commands are averaged with weights that follow how well each predicted the last torques. The hypothesis (H7) was that this is never more than 10 % worse than the best single one. The loss is the error beyond that of the best single controller, in 12 conditions of load, friction and motion:

| Largest loss | with 4 kg | without 4 kg |
|---|---|---|
| Weighted by their predictions | 9 % | 6 % |
| Fixed mean of observer and learned features | 50 % | 10 % |
| Learned features alone | 49 % | 19 % |
| Disturbance observer alone | 51 % | 23 % |
| Load estimation alone | 371 % | 371 % |

- **H7 stays open.** The largest loss is below the limit, but its interval is wide (5 to 69 %). At 4 kg two of the 20 motions reach a torque limit and decide the mean; on a typical motion it loses 22 %.
- **The weights do little.** They hardly change between conditions. Up to 2 kg a fixed mean of the observer and the learned features does about as well. This comparison and the column without 4 kg were added after the first results.

## How it works

The arm has seven joints and is close to a Franka Panda in layout, masses and torque limits. It is simulated in MuJoCo with torque control at 500 Hz. Controllers know a nominal model; the true arm differs from it as described above and in [the plan](docs/plan.md).

- **Computed torque** turns the wanted acceleration plus feedback into torques with the nominal model. All controllers use the same feedback gains. PD with gravity compensation is the simpler reference.
- **Load estimation** fits the mass and centre of mass of the load by recursive least squares while the arm moves. It does not model friction.
- **Disturbance observer** keeps a running estimate of the missing torque on each joint. It learns nothing.
- **Residual network:** an ensemble of five small networks predicts the missing torque from joint position, velocity and wanted acceleration.
- **Gated residual** shrinks that correction when the five networks disagree.
- **Online last layer** keeps the hidden layers of one network and updates the last layer by Bayesian linear regression with forgetting. A control does the same with untrained features.

All settings were chosen on training or development motions. Each learned controller is trained with ten seeds and every cell is tested on 20 motions.

## Time per control step

One core of an Intel Xeon at 2.1 GHz; the control period is 2000 µs ([results/speed.json](results/speed.json)).

| | PD | Computed torque | Load estimation | Disturbance observer | Residual | Gated | Online |
|---|---|---|---|---|---|---|---|
| Mean (µs) | 5.3 | 5.6 | 15.1 | 10.9 | 29.2 | 30.8 | 23.6 |
| 99th percentile (µs) | 5.6 | 5.8 | 85.2 | 45.9 | 33.6 | 35.7 | 105.2 |

![Figure eight with a 3 kg load, without and with load estimation](docs/figures/load_3kg.gif)

The hand follows a figure eight while holding 3 kg that the controller does not know about. The grey line is the wanted path. The red line is the actual path, with its error drawn 10 times larger.

## Run it

Python 3.10 or newer.

```
pip install -e ".[test,figures,report]"
pytest
python scripts/tune.py        # gain and estimator, on development motions (about 10 minutes on 4 cores)
python scripts/tune_learned.py     # network, gate and online update (about 15 minutes)
python scripts/tune_observer.py    # disturbance observer (about 1 minute)
python scripts/experiments.py      # all experiments (about 1 hour on 4 cores), can resume
python scripts/analyze.py          # statistics, hypothesis checks, figures and the main table
python scripts/benchmark.py   # time per control step
MUJOCO_GL=egl python scripts/animate.py   # or MUJOCO_GL=osmesa
python scripts/build_report.py     # paper/report.pdf
python scripts/delay_noise.py tune     # delay and noise; then test, margin, swap, retune (about 3 hours in all)
python scripts/analyze_delay_noise.py
python scripts/loads.py tune          # training on many loads; then test (about 2 hours in all)
python scripts/analyze_loads.py
python scripts/contact.py record       # pushes; then tune, test, react, weak (about 1 hour in all)
python scripts/analyze_contact.py
MUJOCO_GL=osmesa python scripts/animate_contact.py
python scripts/other_arms.py           # the learning across loads on 20 random arms
python scripts/mixture.py tune         # weighted controllers; then test, analyze
python scripts/observer_speed.py       # a network added to observers of different speed
python scripts/repeat_rows.py      # computes random stored rows again
python scripts/check_numbers.py    # numbers in this file and the report against results/
```

## Layout

| Path | Contents |
|---|---|
| `residual_arm/panda.xml` | the seven-joint arm, built from simple shapes |
| `residual_arm/model.py` | nominal model, true arm and load |
| `residual_arm/trajectory.py` | random joint motions, circle and figure eight of the hand |
| `residual_arm/controllers.py` | PD, computed torque, computed torque with load estimation |
| `residual_arm/payload.py` | recursive least squares on the load |
| `residual_arm/simulate.py` | control loop and error measures |
| `residual_arm/measure.py` | short windows of motion for the estimator and the learned methods |
| `residual_arm/data.py` | training data: the torque that the nominal model misses |
| `residual_arm/network.py` | ensemble of five small networks in NumPy |
| `residual_arm/learned.py` | residual, gated residual, online last layer, disturbance observer |
| `residual_arm/delay.py` | the same controllers with a known actuator delay, network plus observer |
| `residual_arm/meta.py` | features trained for a fast last layer by an outer loop |
| `residual_arm/physics.py` | filter on the load's ten inertial parameters, offsets and a learned rest |
| `residual_arm/arms.py` | limits of both arms; the second one is a KUKA iiwa (`iiwa.xml`) |
| `residual_arm/mixture.py` | several controllers at once, weighted by their torque predictions |
| `residual_arm/contact.py` | pushes, an obstacle, and the contact detectors |
| `scripts/` | tuning, experiments, analysis, figures and checks |
| `results/` | settings and raw results as CSV and JSON |
| `paper/` | the report and its figures |
| `docs/` | plans ([next part](docs/plan3.md)), lab log, references, paper notes and figures |

## Limits

Simulation only. The arm is close to a Franka Panda in layout, masses and torque limits, but it is not a validated model of that robot. The load is rigid. Contacts are forces on the hand or forearm and one flat obstacle, and only the contact study has them. In the main table the delay is short and the noise small, which favours fast estimators such as the disturbance observer. With long delays the result of the tuning depends on the random numbers of the search. The faster motions pass the Panda's joint velocity limits in places, which the simulation does not enforce. The new region lies outside the training motions and its motions have half the swing.

## Report

Question, related work, method, results with intervals, the hypotheses and limits are in the four-page [report](paper/report.pdf).

## License

[MIT](LICENSE)
