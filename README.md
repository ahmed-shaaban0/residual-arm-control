# A Robot Arm That Learns What Its Model Misses

Learned residual dynamics with an uncertainty gate, compared with classical adaptive control.

A model-based controller tracks well only if its model is right. When a robot arm carries an unknown load, or its friction changes, it is not. This project trains a neural network to predict the missing torque from a few seconds of motion, lets the controller notice when the network is outside what it has seen, and compares the result with well-tuned classical controllers.

**Status:** in progress. The arm and the classical controllers are done. The learned methods are not built yet. The question, hypotheses, methods and milestones are in [docs/plan.md](docs/plan.md).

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

Load estimation is a strong baseline here. Its tuning chose a very short memory, so it follows the recent torque error closely. It therefore also makes up for part of the friction and the model error, and its mass estimate is noisy. The learned methods will have to beat this.

On one core, simulation and controller together run at about 42,000 control steps per second with computed torque and 24,000 with load estimation ([results/speed.json](results/speed.json)).

## Run it

Python 3.10 or newer.

```
pip install -e ".[test,figures]"
pytest
python scripts/tune.py        # gain and estimator, on development motions (about 10 minutes on 4 cores)
python scripts/evaluate.py    # test motions, writes results/classical.csv
python scripts/figures.py     # the figure and the table above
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

## Limits

Simulation only. The arm is close to a Franka Panda in layout, masses and torque limits, but it is not a validated model of that robot. The load is rigid and contacts are not simulated.

## License

[MIT](LICENSE)
