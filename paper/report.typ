#import "style.typ": *

#show: report.with(
  title: "A Robot Arm That Learns What Its Model Misses",
  author: "Ahmed Shaaban",
)

#heading(numbering: none)[Abstract]

A model-based controller loses accuracy when its robot carries an unknown load or its friction changes. We ask how many seconds of motion a neural network needs to learn the missing torque before it beats classical controllers, and whether the controller can notice that the network is outside its training data. On a simulated seven-joint arm, a fixed residual network trained with a 1 kg load beats computed torque at and above that load with 5 s of data, but never reaches recursive least-squares load estimation. Updating its last layer online does better than load estimation up to 2 kg. With 20 s of data and a 3 kg load its error is 0.38 mm, against 4.50 mm for the fixed network and 0.28 mm for load estimation. A disturbance observer that learns nothing reaches 0.32 mm and matches or beats every learned controller in most conditions. An ensemble gate does not remove the harm of the fixed network under new loads, because a new load hardly changes the inputs of the network. The fast correction of recent torque errors matters far more than what was learned offline.

= Question

Computed torque control cancels the dynamics of the arm with a model and adds feedback @luh1980. It is only as good as the model. *How many seconds of motion does a learned correction need before it beats good classical controllers, and can the controller notice when the network is outside what it has seen and stop trusting it?* Three hypotheses were written before any experiment:

- *H1.* With 20 s of data or less, a learned residual tracks better than computed torque with the nominal model.
- *H2.* Outside the trained payload, the plain residual is worse than classical payload estimation. Gating it by its own uncertainty removes most of that harm.
- *H3.* Updating only the last layer online is as good as payload estimation for a changed load, and better when friction changes, which the classical method does not model.

= Related work

The torques of a manipulator are linear in the inertial parameters of its links and load. This allows the parameters of a load to be estimated by least squares from measured motion @atkeson1986, and it underlies adaptive control with stability guarantees @slotine1987. Both rely on a model of what is unknown. Learning methods instead fit the inverse dynamics from data @nguyen2011, and prior model knowledge can be built into the learner @nguyen2010. A residual network on top of a nominal model is one such design; it has been used to land a drone close to the ground @shi2019. Neural-Fly learns a representation offline, from flights in different wind conditions, and adapts only its last linear layer in flight @oconnell2022. Disagreement in an ensemble of networks is a simple estimate of predictive uncertainty @lakshminarayanan2017. Dynamic parameters of the Franka Panda have been identified on the real robot @gaz2019; our arm only resembles it and is not fitted to it.

= Method

== Arm and simulation

The arm has seven joints with a layout, masses and torque limits close to a Franka Panda, and is simulated in MuJoCo @todorov2012 with torque control at 500 Hz. The controllers know the _nominal_ model. The _true_ arm has link masses off by up to 10 %, Coulomb friction of 0.2 to 1.2 Nm and viscous friction of 0.2 to 1.0 Nm s/rad per joint, an actuator delay of 4 ms, and noise on the measured positions and velocities. It can hold a load of up to 3 kg whose centre of mass is drawn anew for every motion, within 5 cm sideways and −3 to 8 cm along the hand. The controllers are not told about the load.

Reference motions are sums of three sinusoids per joint with random amplitudes, phases and frequencies of 0.05 to 0.4 Hz. Training, development and test motions use different random seeds.

== Controllers

With the reference $q_r$ and the measured state $q, dot(q)$, computed torque commands
$ tau = hat(f)(q, dot(q), dot.double(q)_r + omega^2 (q_r - q) + 2 omega (dot(q)_r - dot(q))), $
where $hat(f)$ is the inverse dynamics of the nominal model and $omega$ = 40 rad/s. All controllers use these gains. PD with gravity compensation uses them as matrices, scaled by the nominal mass matrix at the home posture.

*Load estimation* adds the load's mass and centre of mass to $hat(f)$. They are estimated by recursive least squares with forgetting and a prior around no load, from averages over windows of 20 ms. It does not model friction.

The *residual network* is added to computed torque. It predicts the torque that the nominal model misses from $(q, dot(q), dot.double(q))$. The data come from computed torque with a 1 kg load, using only measured states and commanded torques. An ensemble of five networks, each with two tanh layers of 64 units, is trained for 100 Adam steps with weight decay 1. The residual controller adds the ensemble mean. The *gated residual* multiplies it by $exp(-(d \/ s)^2)$, where $d$ is the disagreement of the members and $s$ is 4 times its 95 % point on validation motions.

The *online* controller takes the features of one member and updates its last layer while the arm moves, by Bayesian linear regression with forgetting, with the trained weights as the prior mean. The same update on random, untrained features is a control. The *disturbance observer* is the same update with a constant as the only feature: a running estimate of the missing torque on each joint.

== Tuning

Every setting was chosen on training or development motions. The gain is the best of those that stay well behaved when the delay is tripled, for computed torque with 1 kg. The load estimator was searched over 240 settings, the online update and the observer over the same 48, all on 1 kg, 1.5 kg, and 1.5 kg picked up half-way. The network was searched over 168 settings on the closed-loop error with 1 kg. The gate takes the smallest factor that raises this error by at most 5 %. All three fast estimators ended with a memory of 0.02 s, one measurement window.

= Experiments

The learned controllers are trained on 5, 10, 20, 40, 80 and 160 s of motion, with ten training seeds. Every controller runs 20 unseen motions of 10 s under each condition. (i) *Load:* 0, 0.5, 1, 2 and 3 kg. (ii) *Change at 5 s:* a 2 kg load is picked up or dropped, or friction doubles with the 1 kg load; the error is that of the last 5 s. (iii) *Unfamiliar motion* with 1 kg: 1.6 times faster, or in a region of joint space outside the training motions, with half the swing. (iv) Classical controllers without friction.

The measure is the RMS error of the hand position. It is averaged over training seeds for each motion, then over motions. Intervals are 95 % bootstrap intervals over the motions from 10,000 resamples, and differences are paired by motion. The rules for judging the hypotheses were fixed before the final experiments, after first results with five seeds had been seen: a difference counts when its interval excludes zero, and "as good as" means the interval does not lie above zero.

= Results

#figure(
  placement: top,
  scope: "parent",
  table(
    columns: 8,
    align: (left, right, right, right, right, right, right, right),
    table.hline(),
    table.header(
      [Condition], [Computed\ torque], [Load\ estimation], [Disturbance\ observer],
      [Residual\ network], [Gated\ residual], [Online\ last layer], [Online,\ untrained],
    ),
    table.hline(stroke: 0.5pt),
    ..conditions.map(((key, label)) => (
      label,
      ..("computed_torque", "adaptive", "observer").map(c => two(entry(c, 20, key).rms_mm)),
      ..("residual", "gated", "online").map(c => (
        two(entry(c, 20, key).rms_mm) + " / " + two(entry(c, 160, key).rms_mm)
      )),
      two(entry("online_untrained", 20, key).rms_mm),
    )).flatten(),
    table.hline(),
  ),
  caption: [Hand position error in mm (RMS). Learned controllers: 20 s / 160 s of training motion. After a change: the last 5 s.],
) <errors>

#figure(
  placement: top,
  scope: "parent",
  image("figures/main.png", width: 92%),
  caption: [Error against seconds of training motion, with 95 % intervals for the learned controllers. Classical controllers and untrained features use no training data.],
) <curves>

@errors and @curves give the errors. Without a load, the disturbance observer and the two online updates reach 0.10 to 0.17 mm. PD with gravity compensation, not shown, is slightly worse than computed torque: 2.41 against 2.23 mm with 1 kg.

*How much data.* With 1, 2 or 3 kg, 5 s of data are enough for the residual network to beat computed torque. More data helps at the trained load, where the error falls from 1.32 mm with 5 s to 0.60 mm with 160 s, but it stays above the 0.37 mm of load estimation. The online controller is below load estimation from 5 s on at 0 to 2 kg, and its error changes little with more data.

*Online adaptation.* @paired gives paired differences. Against load estimation the online controller gains most without a load, after a drop and after friction doubles. At 3 kg it loses. Against the disturbance observer it gains at most 0.02 mm: in the new region, and at 1 and 2 kg when it has more training data.

#figure(
  placement: top,
  scope: "parent",
  table(
    columns: 4,
    align: (left, center, center, center),
    table.hline(),
    table.header(
      [Condition], [Residual − computed torque], [Online − load estimation], [Online − observer],
    ),
    table.hline(stroke: 0.5pt),
    ..conditions.map(((key, label)) => {
      let r = entry("residual", 20, key)
      let o = entry("online", 20, key)
      (
        label,
        interval(r.minus_computed_torque, r.minus_computed_torque_low, r.minus_computed_torque_high),
        interval(o.minus_adaptive, o.minus_adaptive_low, o.minus_adaptive_high),
        interval(o.minus_observer, o.minus_observer_low, o.minus_observer_high),
      )
    }).flatten(),
    table.hline(),
  ),
  caption: [Paired differences in mm with 95 % intervals, 20 s of training motion. Negative means the first controller is better.],
) <paired>

*What offline training adds.* The online update on untrained features separates the value of training from that of fast regression. With 160 s, trained features help with heavy loads, 0.34 against 0.52 mm at 3 kg, and in the new region, 0.14 against 0.18 mm. Without a load they are worse, 0.17 against 0.10 mm, perhaps because they were trained with a load on the arm.

*Changes during the motion.* @changes shows the error around each change. A load picked up or dropped makes a short spike in the fast controllers. The worst error after a pick-up, averaged over motions, is 2.31 mm for the online controller, 1.85 mm for the observer and 1.72 mm for load estimation, against 6.02 mm for computed torque. On average every controller is back near its own level under the new condition within 0.25 s, but those levels differ widely.

#figure(
  placement: top,
  scope: "parent",
  image("figures/changes.png", width: 100%),
  caption: [Error over time around a change at 5 s, averaged over the test motions (first training seed, 20 s of data).],
) <changes>

*After a change.* @after compares the controllers after the two load changes and after friction doubles. The fast controllers need about 0.2 s to settle after a change of load, load estimation less after a drop. A short recovery time does not mean a small error: computed torque does not adapt and needs no time after a pick-up or a friction change, but its error stays high.

#figure(
  placement: top,
  scope: "parent",
  table(
    columns: 7,
    align: (left, right, right, right, right, right, right),
    table.hline(),
    table.header(
      [], table.cell(colspan: 3, align: center)[Worst error after the change (mm)],
      table.cell(colspan: 3, align: center)[Recovery time (s)],
      [Controller], [picked up], [dropped], [friction], [picked up], [dropped], [friction],
    ),
    table.hline(stroke: 0.5pt),
    ..(
      ("computed_torque", [Computed torque]),
      ("adaptive", [Load estimation]),
      ("observer", [Disturbance observer]),
      ("residual", [Residual network]),
      ("gated", [Gated residual]),
      ("online", [Online last layer]),
      ("online_untrained", [Online, untrained features]),
    ).map(((c, label)) => (
      label,
      ..("picked up", "dropped", "friction doubles").map(k => two(entry(c, 20, k).after_max_mm)),
      ..("picked up", "dropped", "friction doubles").map(k => two(entry(c, 20, k).recovery_s)),
    )).flatten(),
    table.hline(),
  ),
  caption: [Changes during the motion, averaged over the test motions, learned controllers with 20 s of data. Recovery ends when the error, as a running RMS over 0.1 s, stays for 0.5 s within 0.2 mm or 20 % (the larger) of a run that had the new condition from the start.],
) <after>

*Friction.* Without friction, load estimation has 0.09, 0.08, 0.10 and 0.17 mm at 0, 1, 2 and 3 kg. With friction it has 0.28 to 0.66 mm. Friction therefore hurts the classical method and does not explain its advantage over computed torque.

*Computation.* On one core of an Intel Xeon at 2.1 GHz, the mean time per control step is 15.1 µs for load estimation, 10.9 µs for the observer, 29.2 µs for the residual, 30.8 µs for the gated residual and 23.6 µs for the online controller. The largest 99th percentile, 105.2 µs, is far below the period of 2000 µs.

= The hypotheses

*H1: true near and above the trained load, wrong without a load.* With 1 to 3 kg the residual beats computed torque with 5 s of data, and with 0.5 kg with 10 and 20 s. Without a load it is much worse, 2.01 against 0.71 mm with 20 s, because it adds the torque for a load that is not there.

*H2: the first part holds, the second is wrong.* Away from 1 kg the fixed residual is worse than load estimation at every tested load (@gate). The gate removes at most 9 % of the difference at 0 and 0.5 kg and adds to the error at 2 and 3 kg. It keeps about 97 % of the correction at every load. The network sees only position, velocity and acceleration, and a new load changes the torque much more than these inputs, so the members have no reason to disagree. In the new region the gate closes a little more and keeps 93 %, although the correction still helps there.

#figure(
  table(
    columns: 4,
    align: (left, center, center, right),
    table.hline(),
    table.header([Load], [Residual − estimation], [Gated − residual], [Removed]),
    table.hline(stroke: 0.5pt),
    ..("load 0", "load 0.5", "load 2", "load 3").map(key => {
      let pick(name) = checks.find(r => r.check == name and r.seconds == "20" and r.condition == key)
      let harm = pick("H2 harm")
      let gate = pick("H2 gate")
      (
        key.replace("load ", "") + " kg",
        interval(harm.difference_mm, harm.low, harm.high),
        interval(gate.difference_mm, gate.low, gate.high),
        str(calc.round(100 * float(gate.share_removed))).replace("-", "−") + " %",
      )
    }).flatten(),
    table.hline(),
  ),
  caption: [H2 with 20 s of data: differences in mm with 95 % intervals, and the share of the harm that the gate removes.],
) <gate>

*H3: mostly true, but not thanks to learning.* The online controller is better than load estimation at 0 to 2 kg, after picking up or dropping a load, and after friction doubles, 0.21 against 0.88 mm with 20 s. It is worse at 3 kg, 0.38 against 0.28 mm. The disturbance observer, the same update with nothing learned, does as well or better in most of these cases, so this result is not evidence that learning is needed.

= Discussion

The question was how much data learning needs. The answer depends on the baseline. Against a nominal model, very little: 5 s of motion cover the friction, the mass errors and the trained load well enough to beat computed torque. Against a classical method that adapts while the arm moves, more offline data did not close the gap, up to 160 s, because the fixed network cannot follow a load that it was not trained with.

What closes the gap is adaptation. Both the online last layer and the disturbance observer fit the torque error of the last moments. The observer does this with one number per joint. With a short memory, a constant is already a good description of the error over the next few milliseconds, so there is little left for features to explain. Trained features help over untrained ones with heavy loads and in the new region, but against the plain constant they give only a small gain.

For this arm and these disturbances the simplest choice is therefore the observer. It needs no data, costs little computation and has few settings. A learned model would have to earn its place in conditions that make a short memory fail, such as long delays or noisy sensors. That was not tested here.

The gate shows a limit of uncertainty from ensembles used in this way. Disagreement answers whether the inputs are unfamiliar, not whether the arm has changed. A safeguard against a changed load has to look at what the arm actually does.

= Limits

*Simulation only.* The arm resembles a Franka Panda but is not a validated model of it. The load is rigid and there are no contacts.

*Delay and noise.* The delay of 4 ms is short and the noise small. Both favour fast estimators such as the observer and the online update. Longer delays and more noise were not tested, and the ranking may change there.

*Tuning at the edge.* The three fast estimators chose the shortest memory in their grids, which equals one measurement window, and the observer also the weakest prior. A better setting may lie beyond these edges.

*Narrow training data.* The features were learned with one load. Neural-Fly trains its representation across conditions @oconnell2022; we did not test that, so the results do not say how much it would add here. The gate was also tested with inputs that do not show the load. Recent torque errors as inputs, or a test of the prediction against the measured torque, might detect it.

*Statistics.* The intervals cover the variation between test motions, not between training seeds or between arms: there is one true arm.

*Motions.* The faster motions pass the joint velocity limits of the Panda in places, which the simulation does not enforce. The new region lies outside the training motions, and its motions are also slower.

#bibliography("/docs/references.bib", title: "References", style: "ieee")
