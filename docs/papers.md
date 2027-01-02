# Papers behind this work

What was read, what it claims, and what came out when it was tried here. Full references are in [references.bib](references.bib). The papers themselves are linked, not copied.

## Notes

For every paper that was read: its claim in our own words, what is used or tested here, what came out, and in which file. The newest note comes first.

### Stability-aware Residual Reinforcement Learning Framework for Robotic Manipulator Disturbance Compensation, [arXiv 2609.21307](https://arxiv.org/abs/2609.21307) (`kim2026`), read on 2 January 2027

- **Claim.** A policy trained in simulation adds what a disturbance observer misses, and a bound on its output keeps the tracking error inside an envelope. On a real arm with six joints, a sinusoidal disturbance and a 500 g weight, the error falls by 27.8 % on a circle and 16.7 % on a figure eight, compared with predictive control plus the observer. With a shaken base, which was not in the training, by 38.0 %.
- **What to question.** The observer runs at 50 Hz with a fixed filter of 1.78 Hz. The paper names the observer's lag as the reason for the gain, but shows no result for a faster observer, and lists learned observers on the same hardware as future work.
- **Tested here**, in `scripts/observer_speed.py`, on six development motions that no tuning used: one network (trained on 0 to 2 kg) added to observers of 0.32 to 15.9 Hz, nothing tuned again ([table](../results/part3/observer_speed_summary.csv)).
- **What came out.** With 2 kg the network lowers the error of a 1.78 Hz observer by 20 %. Giving the observer our tuned speed (5.7 Hz) instead, without any network, lowers it by 36 %. The gain of the network grows as the observer gets slower: 14 % at 15.9 Hz, 32 % at 0.32 Hz with 2 kg, and 2 to 31 % with 1 kg. Without a load the network does harm at every speed.
- **Limits of the comparison.** Another arm, 500 Hz instead of 50 Hz, a supervised network instead of a policy, and no sinusoidal disturbance from outside. It shows that the speed of the observer has to be reported and tuned, not that the paper's numbers are wrong.

## To read, and why

- [RoboMorph: In-Context Meta-Learning for Robot Dynamics Modeling](https://arxiv.org/abs/2409.11815) (`bazzi2024`). A transformer that learns the Panda from simulated motion without its parameters (H11).
- [Diffusion Sequence Models for Generative In-Context Meta-Learning of Robot Dynamics](https://arxiv.org/abs/2604.13366) (`moroncelli2026`). Generative models for the same task, and a newer comparison (H11).
- [Learning Nonlinear Systems In-Context: From Synthetic Data to Real-World Motor Control](https://arxiv.org/abs/2602.07173) (`jian2026`). In-context models trained on simulated motors and used on real ones (H11).
- [From system models to class models: An in-context learning paradigm](https://arxiv.org/abs/2308.13380) (`forgione2023`). The idea itself: one model for a class of systems, the data of the new one are the input (H11).
- [RMA: Rapid Motor Adaptation for Legged Robots](https://arxiv.org/abs/2107.04034) (`kumar2021`). Adaptation from the last half second, on a walking robot (H11).
- [Rapid Motor Adaptation for Robotic Manipulator Arms](https://arxiv.org/abs/2312.04670) (`liang2024`). The same idea for arms (H11).
- [Real-time Neural-MPC: Deep Learning Model Predictive Control for Quadrotors and Agile Robotic Platforms](https://arxiv.org/abs/2203.07747) (`salzmann2023`). Predictive control with a network inside, fast enough for real use (H13).
- [Making Sense of Vision and Touch: Self-Supervised Learning of Multimodal Representations for Contact-Rich Tasks](https://arxiv.org/abs/1810.10191) (`lee2019`). The recordings of the Kuka arm and how contact was measured (H14).
- [Open X-Embodiment: Robotic Learning Datasets and RT-X Models](https://arxiv.org/abs/2310.08864) (`openx2023`). The collection that hosts these recordings, format and licences.
- [Safe Planning in Dynamic Environments using Conformal Prediction](https://arxiv.org/abs/2210.10254) (`lindemann2023`). Bands around predictions that hold with a chosen probability, here for the tracking error (method 6).
- [Cautious Model Predictive Control Using Gaussian Process Regression](https://doi.org/10.1109/TCST.2019.2949757) (`hewing2020`). Predictive control that takes the doubt of a learned rest into account (H13).
- [Data-Driven Model Predictive Control for Trajectory Tracking With a Robotic Arm](https://doi.org/10.1109/LRA.2019.2929987) (`carron2019`). Predictive control with a learned rest on a real arm, close to our question (H13).
