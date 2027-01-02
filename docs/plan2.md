# Research plan, part 2: when is learning worth it?

The first part ([plan.md](plan.md)) ended with an awkward result. A disturbance observer, which learns nothing, was as good as or better than the learned controllers in most conditions. This part asks why, and looks for the conditions where that changes.

## What the first part left open

- The delay was short (4 ms) and the noise small, which favours a fast estimator. Longer delays and more noise were not tested.
- The networks saw one load only, so they could not learn how the missing torque changes with the load.
- Contacts were not simulated. An observer takes every missing torque for a model error, also a push from outside.
- One arm with rigid joints.

## Questions and hypotheses

Written on 28 December 2026, after the results of the first part and before any experiment of this one. A hypothesis that turns out wrong is reported as wrong.

- **H4, delay and noise.** The observer wins only while its information is fresh. There is a boundary in delay and noise beyond which a learned residual combined with the observer has a lower error than the observer alone, both tuned again for each cell.
- **H5, learning across loads.** Features trained on many loads, with only the last layer updated online, beat the observer by at least 10 % at every load, also at loads outside the training range. Training on one load is what held the learned controllers back.
- **H6, contact.** With an unknown load in the hand, a push of 10 to 40 N is detected earlier, or missed less often at the same rate of false alarms, when a learned model explains the ordinary torque first. The observer alone cannot tell a push from a load.
- **H7, one controller for everything.** A set of estimators, weighted online by how well each predicted the last measurements, is never more than 10 % worse than the best single controller in any condition, and nobody has to know the condition in advance.
- **H8, another arm.** The order of the controllers stays the same on a second arm with other masses and lengths, and with elastic joints.

## Methods

**Map of delay and noise (H4).** Actuator delay of 2, 4, 8, 12 and 20 ms, sensor noise of 1, 3, 10 and 30 times the present level, load 1 and 2 kg. In every cell the feedback bandwidth and the gain or memory of each estimator are tuned again on development motions, with the same number of trials for every controller. Report the map, the boundary, and where every controller becomes unstable. Add a version of the observer that uses the torque that was really applied after the delay, because an observer that ignores a known delay would be a weak baseline.

Settled before any tuning or test run of milestone 5, after a small probe on development motions:

- Eight controllers: computed torque, load estimation, observer, observer that knows the delay, fixed residual network, the network plus either observer ("combination"), and the online last layer. A controller that knows the delay evaluates its model where the reference will be when the torque arrives, and matches measured motion with the torque that was applied then. Load estimation and the online update choose by tuning whether to use the delay.
- Networks are trained in the cell itself, with its delay and noise, on 160 s of motion with the 1 kg load, as in the first part. The combinations are also tested with 20 s, with three training seeds instead of ten to save computing time (decided before any test result was read). Size and training length of the network stay as tuned in the first part.
- Tuning: 83 trials per controller and cell, on four development motions of 6 s with 1 and 1.5 kg: 36 random points (the same for all), 40 near the best so far with a shrinking spread, and the best settings of the seven other controllers. The score is the hand error, or the error with 4 ms more delay divided by 1.1 if that is larger, so a setting close to instability does not win. The 2 kg load of the test is never tuned on.
- This replaces a first protocol of 48 trials, stopped after 6 of the 20 cells and before any test run. It refined settings that its separate robustness rule then rejected, and left differences of up to 40 % between controllers that should be nearly equal.
- A run is unstable if a joint is more than 0.5 rad from the reference or a torque is at its limit for more than 10 % of the time.
- H4 compares the better observer with the better combination of each cell, better meaning the lower score in tuning. So both sides have two versions and the same number of trials. "Connected" means at least two cells that share a side.
- H4 also says where the boundary lies: the observer wins at short delay and small noise, the combination beyond. The rule below would also be met by a combination that is better everywhere, or better only at short delay and small noise. In that case the statement about the boundary is reported as wrong. The probe already hinted at this.

**Learning across loads (H5).** Training motion with loads drawn from 0 to 2 kg and random centres of mass, and with friction scales. Two ways to train features for a fast last layer:

1. an outer loop over loads, where the last layer is solved in closed form on a short window of one load and the features are trained on the error in the next window (the idea of Harrison et al., 2018, and of O'Connell et al., 2022, in a simple form),
2. ordinary training on all loads together, as a control.

A third candidate has physics built in: the regressor of the load's ten inertial parameters plus learned features for the rest. Tests at 0 to 4 kg, with the same total seconds of training motion as in the first part.

Settled before any tuning or test run of milestone 6:

- Conditions as in the first part: 4 ms delay, its noise, steady loads of 0, 0.5, 1, 2, 3 and 4 kg on the 20 test motions.
- Training motions of 5 s, tracked by computed torque, with 5 to 160 s in total and ten training seeds. Each motion has its own load, uniform in 0 to 2 kg with a random centre of mass, and its own friction factor, uniform in 0.5 to 2. A control is trained with the 1 kg load and normal friction only, as in the first part.
- Controllers: computed torque, load estimation, disturbance observer, ten load parameters plus a torque offset per joint with nothing learned, online last layer on ordinary features, the same on features from the outer loop, and ten load parameters plus offsets plus a learned rest. The rest network is trained with the load of each training motion taken as known.
- The online last layer has separate priors for its learned features and its constant. With the first one large it is the observer, so learning has to earn its place.
- The ten parameters and offsets are estimated by a filter with a separate memory and prior for load, offsets and weight of the network.
- Every controller is tuned by the same search: 150 trials of its online settings, its feedback bandwidth and, if it learns, its network settings (from a fixed list), on four development motions of 6 s with 0, 1 and 2 kg. The score is that of milestone 5 (error, or the error with 4 ms more delay over 1.1). Loads of 3 and 4 kg are not tuned on. Networks in tuning use 160 s of a separate training seed.
- H5 is judged on the candidate with the lowest development score among the three learned ones, at 160 s of training motion. The gain is 1 minus its mean error over that of the observer, with a bootstrap over test motions and training seeds. The other candidates and 20 s are reported too.
- Checks: all controllers at the observer's bandwidth, and the whole search repeated twice with other random numbers.

**Contact (H6).** Pushes on the hand and on the forearm, 10 to 40 N, 0.05 to 0.5 s long, from random directions, during motion with an unknown load. Detectors: threshold on the momentum observer (De Luca and Mattone, 2005), on the disturbance observer, on the residual after load estimation, and on the residual after the learned model. Each threshold is set on development motions for one false alarm in ten minutes. Metrics: share of pushes found, delay, and the peak contact force on a stiff obstacle when the arm reacts by stopping or by yielding.

Settled before any tuning or test run of milestone 7:

- The disturbance observer of the first part drives the arm in all runs. Every detector reads the same recorded angles, velocities and commanded torques, knows the 4 ms delay and is causal, so differences between detectors are not differences in motion.
- A push is a force on the hand tip or on the forearm (middle of link 5) with a direction drawn uniformly, a peak of 10 to 40 N and a length of 0.05 to 0.5 s, rising and falling in 20 ms. One push per motion of 10 s, between 3 and 9 s. The first 2 s of a motion are not counted.
- Detectors without learning: momentum observer, disturbance observer, residual after load estimation, and (added, as the counterpart of the learned rest) a filter on the ten load parameters and offsets. The momentum and disturbance observers are also run as written above, with no baseline removed.
- Learned detectors, with features or networks of milestone 6 trained on many loads with 160 s: a fixed network, the online last layer on the outer-loop features, and the ten load parameters with a learned rest. The one with the best development score stands for "the learned model"; ten training seeds.
- Every detector gets the same post-processing, so that a load alone does not decide: from its signal a slow average may be removed (its time constant and its gap to the present are tuned), each joint is divided by its spread on development motions, and the joints are joined by the largest or by the root mean square. The statistic is taken every 8 ms.
- Tuning: 100 trials per detector (60 random, 40 near the best) on pushes on the 10 development motions with 0, 1 and 2 kg and on 30 minutes of development motion without pushes. The score counts a found push as 1 minus its delay in seconds and a missed one as 0. The search is repeated twice with other random numbers as a check (added before any tuning run). Thresholds come from 60 further minutes of development motion without pushes, one false alarm in ten minutes, where alarms within 1 s count once.
- Test: pushes on the 20 test motions with 0, 1, 2 and 3 kg, eight per motion and load, and 60 minutes of new motion without pushes for the rate that the thresholds really give. A push is found if the statistic crosses the threshold between its start and 0.2 s after its end.
- Judging H6: the learned detector against the detector without learning that has the best development score. Supported if the 95 % interval (bootstrap over test motions and training seeds) of the difference in share found lies above zero, or that of the delay on pushes found by both lies below zero without a lower share, at the thresholds from development and also at thresholds that give both the same rate on the test motions.
- Contact with an obstacle: a plane of 20 kN/m with 100 Ns/m damping appears across the hand path on a test motion. After the alarm the arm keeps going, stops (holds its position) or yields (no position feedback, gravity and load held by the observer estimate from before the alarm). Reported: peak force and mean force 0.3 to 0.5 s after first contact.

**One controller for everything (H7).** Computed torque, load estimation, observer and learned model as experts. The weights come from the likelihood of the last torque prediction errors, with forgetting (Narendra and Balakrishnan, 1997, for the idea). The forgetting factor is tuned on development motions.

Settled on 2 January 2027, before any tuning or test run:

- The experts are four complete controllers with their settings of milestone 6 unchanged: computed torque, load estimation, disturbance observer, and the online last layer on outer-loop features (trained on many loads, 160 s). The command is the weighted mean of their commands, and all of them learn from the command that was sent.
- The log-likelihood uses the torque error on each joint divided by a tuned width times the joint scales of the load estimator, and is forgotten with a tuned time constant. Each torque is predicted with what the expert knew one measurement earlier, so that no expert is judged on motion that it has already used.
- Tuning: a grid of 36 pairs (time constant 0.01 to 3 s, width 0.03 to 10), score and development motions of milestone 6. The experts had 150 trials each.
- Test: 20 test motions in 12 conditions, those of the first part (five loads, two sudden changes of load, friction doubled from the start or suddenly, faster motion, new region) and 4 kg. After a sudden change the error of the last 5 s counts. Three training seeds now, ten in milestone 9.
- The loss in a condition is the mean error over that of the expert with the lowest mean error there, minus 1. H7 is supported if the 95 % interval (bootstrap over motions and training seeds) of the largest loss lies below 10 %, wrong if it lies above, open otherwise. Two comparisons show what the weights are worth: the same mean with equal weights, and every expert used alone everywhere.

**Another arm (H8).** KUKA LBR iiwa 14 from MuJoCo Menagerie (`https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/<commit>/kuka_iiwa_14/`), with its licence, at a fixed commit, collision and visual meshes not needed. Elastic joints on the first arm after Spong (1987), with stiffness values given with their source or as a range.

## Evaluation

- Same metrics, test motions and intervals as in the first part: hand position error in mm, 20 test motions, ten training seeds, 95 % bootstrap intervals paired by motion.
- Settings come from development motions only. Test motions are used once, at the end of a milestone.
- **Judging H4:** supported if there is a connected region of the map where the interval of combined minus observer lies below zero for both loads. **H5:** supported if the interval of the relative gain lies above 10 % at every load, partly if above zero at most loads. **H6:** the learned detector against the best of the others, by the share of pushes found at equal false alarms, and by the delay. **H7:** the largest relative loss over all conditions, with its interval. **H8:** rank correlation of the controllers between the arms, and every reversal named.

## Milestones

- [x] **5. The map of delay and noise.** Simulation options, retuning per cell, observer that knows the delay, combined controller, tests, map figure, first answer to H4.
- [x] **6. Learning across loads.** Training over loads, the two ways to train and the physics-based candidate, tests, results against the observer, first answer to H5.
- [x] **7. Contact.** Pushes, detectors, reactions, tests, detection curves, an animation of one push, first answer to H6.
- [ ] **8. One controller, two arms.** Weighted experts, the second arm, elastic joints, tests, first answers to H7 and H8.
- [ ] **9. Final runs and second report.** All open cells with ten seeds, statistics, a six-page report `paper/report2.typ` and `paper/report2.pdf`, README with both parts, every number checked against the result files.

## Answers so far

**H4: the rule is met, the reason is only half right.** Combination against observer, 160 s of training motion, ten seeds, 20 test motions:

- The combination has the lower error for both loads in 18 of 20 cells, which form one connected region. The gain is 10 to 29 % at 20 ms, but mostly below 9 % at 2 and 4 ms.
- Delay acts as expected: the longer it is, the more the network helps. Noise acts against the hypothesis: the more there is, the less the network helps.
- There is no boundary inside the map. The observer is ahead only for 2 kg at 2 ms and 30 times the noise, by 2 %. That it wins at short delay and small noise is wrong for these loads.
- With 20 s of training motion the gain holds for both loads in 7 cells, and 4 cells are worse for both.
- The intervals do not contain the luck of the tuning. So the network was also added to the observers with all settings unchanged, on the six development motions that the tuning did not use: lower error in all cells at 1 and 2 kg, in all but one at 3 kg, and **higher in all cells without a load, by up to 46 %**. The gain belongs to loads near the trained one or heavier. This is what H5 has to repair.
- Stability: after tuning, no controller tolerates clearly more delay than another (4 to 6 ms beyond the delay it was tuned for, which the tuning rule itself asks for). With the settings of the first part, the observer is unstable from 12 ms on (with 30 times the noise in some runs at 8 ms), and computed torque and load estimation at 20 ms. With 30 times the noise and 2 kg, up to 70 % of the runs of a tuned controller at 2 to 8 ms also count as unstable, because the noise drives a wrist torque to its limit; the arm keeps following the motion and the errors are used as they are.
- Knowing the delay gives the observer no steady advantage: which version is better changes from cell to cell.

Weak points: at 8 ms and less a repeated search found nearly the same errors except once (14 % worse), at 12 and 20 ms it was up to almost three times worse. Single cells there should not be read closely. A state prediction over the delay, which would help every controller, was not tried.

**H5: not supported, and its explanation is wrong.** Outer-loop features (the candidate with the best development score) against the observer, 160 s of training motion, ten seeds, 20 test motions, loads 0, 0.5, 1, 2, 3 and 4 kg:

- The error is 18 and 5 % higher than the observer's at 0 and 0.5 kg, 6 and 14 % lower at 1 and 2 kg, and 19 and 2 % lower at 3 and 4 kg with intervals that contain zero. No load has an interval above 10 %. With 20 s it is worse up to 2 kg.
- Ordinary training on all loads gives nearly the same at 2 to 4 kg. At 0 to 1 kg the outer loop is up to 7 % better with 80 s or more and up to 25 % worse with 20 s or less.
- The same features trained on the 1 kg load with normal friction are as good or better at every load (up to 3 % with 160 s, 12 % with 20 s). Training on one load was not what held the learned controllers back. Settings were tuned for the training on many loads, which favours it.
- At 3 kg one motion, at 4 kg two, run into the wrist torque limit and carry most of the mean. Leaving out motions in which a controller was at a limit for more than 1 % of the time (chosen after seeing the results), the gain is 13 % at both loads. The verdict does not change.
- Load estimation has the lowest error at 4 kg and is better than the observer at 3 kg.
- The ten load parameters: with the settings of the main search they are 9 to 12 % worse than the observer up to 3 kg, and a learned rest changes that by 1 % or less. With the best of three searches for each side they are between 4 % worse and 6 % better. The order of these two against the observer is not settled.
- Checks: all controllers at the observer's bandwidth give the same picture. In three repeated searches the learned features are always worse than the observer at 0 kg (6 to 18 %) and always better at 2 kg (12 to 20 %). In one of them their other settings equal the observer's, so the difference there is the features alone.

Weak points: the search has many dimensions for the filter and 150 trials do not settle it. Friction and load vary together in the training on many loads, so their effects are not separated. Changes of the load during a motion were not tested.

**H6: the rule is met, without a gain that matters.** 640 test pushes of 10 to 40 N, loads of 0 to 3 kg, thresholds from development (share found, mean delay of the found ones):

- Momentum observer 96.6 %, 30 ms. Disturbance observer 97.5 %, 32 ms. Load estimation 96.4 %, 32 ms. Ten load parameters 98.6 %, 43 ms. Fixed network 96.1 %, 32 ms. Online last layer 98.6 %, 37 ms. Parameters and a learned rest 99.4 %, 44 ms.
- The learned detector with the best development score (online last layer) against the best without learning (ten load parameters): the same share (difference 0.0 points, interval -0.8 to 0.9), 6 ms earlier (4 to 8). At equal false alarms on the test motions: 0.1 points (-0.7 to 0.9) and 7 ms (5 to 10). Both repeated searches also meet the rule: once 12 ms earlier than the ten parameters, once 1.4 points (0.4 to 2.6) more than the disturbance observer.
- It does not beat every detector without learning in both measures. Against the momentum observer, the disturbance observer and load estimation it finds 1 to 2 points more and is 3 to 5 ms later.
- The learned rest, added to the ten parameters, finds 0.5 to 2.5 points more in the three searches, with intervals above zero in one of them at the development thresholds.
- "The observer alone cannot tell a push from a load" is wrong. Without a baseline removed the observers find 47 % at 20 false alarms in ten minutes, with a slow average removed 97 and 98 %.
- Thresholds from loads of 0 to 2 kg give 3 to 7 false alarms in ten minutes on the test motions instead of one, mostly with 3 kg. The plain observers give 20.
- Weaker pushes of 3 to 10 N, added after these results with all settings and thresholds unchanged: 55 % for parameters and learned rest, 51 % online last layer, 49 % ten parameters, 47 % load estimation, 46 % disturbance observer, 39 % momentum observer, 38 % fixed network.
- Obstacle (80 test contacts): median peak force 249 N without a reaction, 88 to 100 N when the arm stops or yields after any detector's alarm. Force 0.3 to 0.5 s after contact: 103 N, then 10 to 14 N stopping and 0 N yielding. A reaction at the instant of contact gives 69 N peak stopping and 89 N yielding.

Weak points: at 10 to 40 N almost every detector finds almost everything, so the planned comparison is close to its ceiling. Which learned detector has the best development score changes between searches. One simulated obstacle, one kind of push, and the arm knows its delay exactly. Delays are resolved to 8 ms. Thresholds rest on six alarms in an hour of motion.

**H7: open by its rule, and the weights are not what makes it work.** Four experts, 20 test motions, three training seeds, 12 conditions ([losses](../results/part2/mixture_summary.csv), [largest losses](../results/part2/mixture_h7.csv)):

- The largest loss of the weighted mean is 9 % (interval 5 to 69 %), at 4 kg. Every expert used alone everywhere loses more: learned features 49 %, observer 51 %, load estimation 371 %, computed torque far more. Equal weights for all four lose 270 %.
- At 4 kg two motions at a torque limit decide the mean and the interval. The median loss over motions there is 22 %, so on a typical motion the promise of H7 is broken. The low mean is no evidence for it.
- Without the 4 kg load the largest loss is 6 % (5 to 9 %), at 0 kg. This split was made after seeing the results and does not change the verdict.
- The weights hardly follow the condition. Averaged over a run, the learned features get 0.50 to 0.57 and the observer 0.33 to 0.43 in every condition. Load estimation gets 0.10 at 4 kg, where it is the best expert.
- So a fixed half-and-half mean of observer and learned features was added, after the results had been seen. It is as good or better in most conditions up to 2 kg and only falls behind with 3 kg (0.148 against 0.137 mm) and 4 kg.
- The tuning explains part of it: it uses 0, 1 and 2 kg, where the two best experts are close and averaging two noisy estimates is as good as choosing. Judging the torque prediction of the last 20 ms also favours fast experts, whatever the load.

Weak points: three training seeds, the experts that are best at a load differ little, and no condition has a load estimate that is clearly right while the observer is clearly wrong except 4 kg.

## Check of 2 January 2027: one arm is not many

Written before the runs. The intervals above cover motions and training seeds, but every result of both parts comes from **one** true arm with one set of link masses and friction values. Whether the learned features beat the observer on another arm is not known, so this is the weakest point of the answer to H5.

- 20 random arms: every link mass off by up to 10 % (uniform), static and viscous friction of every joint multiplied by 0.5 to 2 (uniform on a logarithmic scale). Everything else as in milestone 6, settings unchanged, networks trained again on 160 s of motion of each arm.
- Five controllers (computed torque, load estimation, observer, both online last layers), loads of 0, 1, 2 and 3 kg, the first five test motions.
- The pattern of H5 (features help at 2 kg, harm at 0 kg) holds for arms of this kind if the interval of the gain over the observer, with a bootstrap over arms, lies above zero at 2 kg and below zero at 0 kg. Otherwise the README limits the statement to the one arm.

Result ([table](../results/part2/other_arms_summary.csv)): the pattern holds, and on every single arm. Gain of the outer-loop features over the observer, with the interval over 20 arms:

- 0 kg: -14 % (-16 to -12), worse on all 20 arms. 1 kg: 8 % (8 to 9), 2 kg: 15 % (14 to 16), 3 kg: 14 % (13 to 15), better on all 20 arms each time.
- At 3 kg the interval over motions in milestone 6 contained zero because of one motion at a torque limit. None of the five motions here reaches a limit, so this is the gain away from the limits, not a correction of that result.
- The verdict on H5 stays: without a load the features do harm.
- What this does not cover: other lengths, errors of more than 10 % in the masses, other kinds of friction. Settings were tuned on the first arm.

## Working rules

The rules of [plan.md](plan.md) stay in force. Added after the first part:

- `scripts/repeat_rows.py` draws stored result rows at random, computes them again in a fresh process and compares them. It is run before a result is reported, and its outcome goes into the log.
- No function changes a setting that another run can see. Settings are passed as arguments.
- New results get their own files (`results/part2/`). The files of the first part are not overwritten.
