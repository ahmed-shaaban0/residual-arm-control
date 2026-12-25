# A Robot Arm That Learns What Its Model Misses

Learned residual dynamics with an uncertainty gate, compared with classical adaptive control.

A model-based controller tracks well only if its model is right. When a robot arm carries an unknown load, or its friction changes, it is not. This project trains a neural network to predict the missing torque from a few seconds of motion, lets the controller notice when the network is outside what it has seen, and compares the result with well-tuned classical controllers.

**Status:** in progress. The arm, the classical controllers and the learned methods are built, with first tracking results. The full experiments and the report are still to come. The question, hypotheses, methods and milestones are in [docs/plan.md](docs/plan.md).

![Figure eight with a 3 kg load, without and with load estimation](docs/figures/load_3kg.gif)

The hand follows a figure eight while holding 3 kg that the controller does not know about. The grey line is the wanted path. The red line is the actual path, with its error drawn 10 times larger.

## Classical controllers so far

Hand position error in mm (RMS), mean over 20 test motions of 10 s. All runs use the true arm: unknown load, joint friction, link masses off by up to 10 %, a 4 ms actuator delay and sensor noise.

| Controller | 0 kg | 0.5 kg | 1 kg | 2 kg | 3 kg |
|---|---|---|---|---|---|
| PD with gravity compensation | 1.02 | 1.49 | 2.41 | 4.48 | 6.61 |
| Computed torque | 0.71 | 1.29 | 2.23 | 4.24 | 6.28 |
| Computed torque with load estimation | 0.66 | 0.50 | 0.37 | 0.29 | 0.28 |

![Tracking error against load](docs/figures/classical.png)

Load estimation is a strong baseline here. Its tuning chose a very short memory, so it follows the recent torque error closely. It therefore also makes up for part of the friction and the model error, and its mass estimate is noisy.

On one core, simulation and controller together run at about 42,000 control steps per second with computed torque and 24,000 with load estimation ([results/speed.json](results/speed.json)).

## Learned controllers, first results

The networks are trained on motion with a 1 kg load only. Same 20 test motions, hand error in mm (RMS), mean over 5 training seeds.

| Controller | Training motion | 0 kg | 0.5 kg | 1 kg | 2 kg | 3 kg |
|---|---|---|---|---|---|---|
| Residual network | 20 s | 2.01 | 1.17 | 0.95 | 2.53 | 4.52 |
| Residual network | 160 s | 2.02 | 1.05 | 0.60 | 2.31 | 4.34 |
| Gated residual | 20 s | 1.95 | 1.11 | 0.95 | 2.58 | 4.57 |
| Gated residual | 160 s | 1.96 | 1.00 | 0.61 | 2.36 | 4.40 |
| Online last layer | 20 s | 0.17 | 0.14 | 0.14 | 0.21 | 0.38 |
| Online last layer | 160 s | 0.17 | 0.13 | 0.12 | 0.18 | 0.33 |
| Online, untrained features | none | 0.11 | 0.12 | 0.16 | 0.29 | 0.52 |

![Tracking error against seconds of training motion](docs/figures/learned.png)

The gated and the plain residual lie almost on top of each other. Intervals are 95 % bootstrap intervals over the test motions.

- With the trained load, the fixed residual cuts the error of computed torque from 2.23 to 0.95 mm with 20 s of motion. It stays behind load estimation (0.37 mm), even with 160 s.
- With no load it is worse than computed torque: it adds the torque for a load that is not there.
- The gate does not work so far. It keeps more than 90 % of the correction on average, also for faster motions than in training ([results/gate_check.csv](results/gate_check.csv)). A changed load hardly changes the network's inputs, so the ensemble cannot be expected to see it.
- The online update has the lowest error up to 2 kg. At 3 kg load estimation is still ahead. But much of this comes from fast regression on recent torque errors: the same update on features that were never trained comes close at 0.5 and 1 kg and is better with no load. Offline training helps at heavy loads (0.18 against 0.29 mm at 2 kg, 0.33 against 0.52 mm at 3 kg, with 160 s).

These are first results. Changes during a motion, friction changes, unfamiliar motion and ten seeds are the next milestone, and the hypotheses in the plan are judged there.

## Run it

Python 3.10 or newer.

```
pip install -e ".[test,figures]"
pytest
python scripts/tune.py        # gain and estimator, on development motions (about 10 minutes on 4 cores)
python scripts/evaluate.py    # test motions, writes results/classical.csv
python scripts/tune_learned.py     # network, gate and online update (about 15 minutes)
python scripts/evaluate_learned.py # writes results/learned.csv (about 20 minutes)
python scripts/figures.py     # the figures and the tables above
python scripts/benchmark.py   # control steps per second
MUJOCO_GL=egl python scripts/animate.py   # or MUJOCO_GL=osmesa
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
| `residual_arm/learned.py` | residual, gated residual and online last layer |

## Limits

Simulation only. The arm is close to a Franka Panda in layout, masses and torque limits, but it is not a validated model of that robot. The load is rigid and contacts are not simulated.

## License

[MIT](LICENSE)
