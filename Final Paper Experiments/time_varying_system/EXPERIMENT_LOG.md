# Time-Varying System Experiment Log

This log summarizes the main design choices tested for the time-varying third-order system

```text
y''' + 3 y'' + 2 y' + (6 + sin(5t)) y
  = 5 u' + (5 + 2 cos(2.5t)) u,
```

with state `x = [y, ydot, yddot, u]`, phase `theta = 2.5t`, control `v = du/dt`, and tracking target `y = 1`.

The goal was to find a setting where direct multi-step Koopman MPC produces meaningfully better closed-loop trajectories than one-step EDMD MPC.

## Core Lessons

1. Better open-loop prediction does not automatically produce better closed-loop control. Early full-state dictionaries often gave multi-step better prediction but similar closed-loop trajectories.
2. The cleanest single-vs-multi control separation came from output-delay dictionaries. One-step had to iterate an imperfect delay closure; multi-step directly learned the finite-horizon input-output map.
3. The remaining multi-step offset from `y = 1` was caused mostly by plan-conditioned prediction bias, not by too much control penalty or control saturation.
4. More broad random data helped only slightly. Near-target operating-region data helped substantially.
5. Policy-targeted data alone was unstable and over-specialized. Random coverage plus near-target data was the successful pattern.
6. Non-policy near-target random data worked almost as well as policy-targeted data, giving a cleaner story.

## Observable Dictionaries

### Full-State / Phase Dictionaries

The early ladder used full state information such as `y`, `ydot`, `yddot`, `u`, phase features, and products of state with phase features. These dictionaries were useful for understanding the system but did not give a clean closed-loop advantage.

Observed behavior:

- With enough state/phase closure, both one-step and multi-step controlled well.
- With important closure terms removed, both often became poor.
- Multi-step often had lower plan-conditioned or open-loop error, but MPC still used similar first controls, so closed-loop trajectories stayed similar.

Interpretation:

- Rich full-state dictionaries reduced the structural difference between one-step and multi-step.
- Badly pruned full-state dictionaries hurt both models.
- Receding-horizon MPC can hide prediction differences because it applies only the first planned control and replans immediately.

### Output-Delay Dictionaries

The successful family used output delays rather than explicit derivatives:

```text
y_k, y_{k-1}, y_{k-2}, y_{k-3}, u_k, phase features.
```

Two important variants:

```text
delay_phase:
  [1, y_k, y_{k-1}, y_{k-2}, y_{k-3}, u_k,
   sin(h theta), cos(h theta), h=1..4]

delay_phase_product:
  delay_phase plus y_delay * sin/cos(h theta)
```

This was the first setup where one-step clearly failed while multi-step controlled well.

Why it worked:

- One-step must learn and iterate a delay-shift closure.
- The learned one-step `A` was not an exact shift register; delay columns/rows were spread across correlated features.
- Multi-step avoided repeatedly feeding its own imperfect delay predictions back into the model.

### Actuator-Phase Observables

Adding actuator-phase observables improved multi-step tracking:

```text
u_k * sin(h theta), u_k * cos(h theta), h=1..4.
```

This produced:

```text
delay_phase_actuator
delay_phase_product_actuator
```

The best dictionary became:

```text
delay_phase_product_actuator
```

Why this helped:

- The true equation contains `(5 + 2 cos(theta)) u`.
- Actuator-phase terms improve representation of how actuator state enters the time-varying dynamics.
- This improved absolute tracking without eliminating the one-step failure.

### Feedforward / Steady-State Observables

We tried adding features based on the periodic actuator profile that holds `y = 1`:

```text
u_ss(theta), v_ss(theta), u - u_ss(theta),
(u - u_ss(theta)) * phase,
(y_delay - 1) * phase.
```

Result:

- Almost no change.
- These features were effectively redundant with existing Fourier and actuator-phase features.

## Control Lifts

Several lifted control sets were tested.

Weak or inconclusive:

```text
[v]
[v, v*cos(theta)]
[v, v*sin(theta)]
```

Main successful control lift:

```text
[v, v*sin(theta), v*cos(theta)]
```

Second-harmonic controls:

```text
[v, v*sin(theta), v*cos(theta), v*sin(2theta), v*cos(2theta)]
```

Result:

- Adding second-harmonic controls did not materially improve tracking.
- The bottleneck was not missing `v*sin(2theta)` or `v*cos(2theta)`.

Interpretation:

- First-harmonic phase-lifted controls were enough.
- The important missing representation was in output/actuator state features and training distribution, not in richer online control channels.

## Horizon

Tested horizons included `H = 20`, `40`, and `60`.

Important outcomes:

- `H = 20` was too short for the output-delay multi-step model. Multi-step often became worse than one-step.
- `H = 40` was the best working setting.
- `H = 60` still showed multi-step advantage in some cases, but the contrast and tracking behavior were not clearly better than `H = 40`.

Interpretation:

- The system has delayed control effect from `v` through `u` into `y`.
- `H = 20` does not give the multi-step model enough planning horizon.
- `H = 40` is long enough to capture the delayed actuation while avoiding some longer-horizon prediction/calibration issues.

## MPC Penalty R

Control penalty is on `v`, not directly on `u`.

Important values:

```text
R = 1e-1
R = 5e-2
R = 2e-2
```

Findings:

- Lowering `R` from `1e-1` to `2e-2` slightly improved multi-step tracking.
- But it also improved one-step substantially, making the single-vs-multi contrast less clean.
- At `R = 1e-1`, one-step remained clearly poor while multi-step could be made good through better training data.

Conclusion:

- `R = 1e-1` is the best storytelling setting.
- The multi-step offset at `R = 1e-1` was not mainly caused by too much control penalty.

## Model Fitting Parameters

Both one-step EDMD and direct multi-step ridge used the same ridge penalty:

```text
ridge beta = 1e-5
```

For one-step EDMD, ridge is applied when fitting the one-step lifted dynamics:

```text
z_{k+1} = A z_k + B gamma(theta_k) v_k.
```

For direct multi-step ridge, the same ridge value is used horizon-by-horizon:

```text
y_{k+h} = E_h z_k + sum_j F_{h,j} gamma(theta_{k+j}) v_{k+j}.
```

The intercept/constant feature is left unpenalized.

## Terminal Weight

We tested terminal tracking weights greater than `1`, including values such as `2`, `5`, `10`, and `25`.

Result:

- Increasing terminal weight worsened multi-step tracking.
- It did not fix the offset from `y = 1`.

Interpretation:

- The terminal prediction itself was biased.
- Weighting a biased terminal prediction more strongly made the controller trust the wrong signal more, rather than correcting the plant.

## Diagnostics

The decisive diagnostic compared, at each MPC solve:

1. the model-predicted planned `y` trajectory,
2. the true plant rollout under that same planned control sequence,
3. the realized receding-horizon trajectory.

For the best pre-data-fix model at `R = 1e-1`, multi-step had:

```text
model planned RMSE:      about 0.054
true plan RMSE:          about 0.087
prediction RMSE:         about 0.068
terminal prediction bias: about 0.124
```

Interpretation:

- MPC believed the plan would bring `y` closer to `1` than the true plant did.
- The plant remained below target while the model predicted it was closer to target or slightly high.
- This was plan-conditioned model bias, not saturation.

## Why One-Step Fails In The Output-Delay Dictionary

The key one-step failure is not merely that one-step has worse open-loop error. It fails because the learned output-delay `A` matrix does not preserve the delay-coordinate shift structure. In an exact delay-coordinate model, we would expect rows like:

```text
y1_next <- y0 with coefficient 1
y2_next <- y1 with coefficient 1
y3_next <- y2 with coefficient 1
```

For `delay_phase_product_actuator` trained on the successful A dataset, the learned one-step `A` instead had:

```text
y1 <- y0: 0.694563   row L2 error from ideal: 0.545326
y2 <- y1: 0.299675   row L2 error from ideal: 0.835895
y3 <- y2: 0.300635   row L2 error from ideal: 0.835333
```

The corresponding columns also show that a change in one delay coordinate is spread through several highly correlated delay coordinates rather than passed cleanly to the next delay slot:

```text
column y0 expected row y1: 0.694563, but column max is y0: 0.994982
column y1 expected row y2: 0.299675, but column max is y0: 0.491628
column y2 expected row y3: 0.300635, with off-expected L2: 0.225469
column y3 has no shift target but still has column L2: 0.664420
```

This happens because the delay coordinates are nearly collinear on the training distribution:

```text
corr(y0, y1) = 0.999813
corr(y0, y2) = 0.999268
corr(y0, y3) = 0.998383
corr(y1, y2) = 0.999820
corr(y1, y3) = 0.999294
corr(y2, y3) = 0.999827
```

The standardized output-delay feature matrix had condition number about `3.60e5`. The full-state D4 feature matrix had condition number about `7.75`.

This explains why ridge does not recover the intuitive shift register. Many coefficient patterns fit the highly correlated delay features almost equally well, and ridge chooses a distributed, low-norm representation rather than the exact shift. That distributed representation can be adequate for one-step prediction, but when iterated 40 times inside MPC it corrupts the delay state.

By comparison, the full-state D4 one-step `A` learned the physical integrator rows almost exactly:

```text
y_next row:    y = 0.999834, ydot = 0.0199985, yddot = 0.0001191
ydot_next row: ydot = 0.999579, yddot = 0.0194106
u_next row:    u = 0.999854
```

The row L2 errors from the low-order RK-style integrator structure were only:

```text
y row:    2.36e-4
ydot row: 1.75e-3
u row:    2.22e-4
```

This is the practical difference between full-state and output-delay dictionaries. In theory, delays can represent derivatives locally. In this experiment, the sampled delays are extremely correlated because `dt = 0.02`, so the derivative information is hidden in small differences between nearly identical columns. The full-state dictionary gives `ydot` and `yddot` directly, so one-step does not need to infer a fragile shift/difference structure from collinear outputs.

The A-matrix diagnostic is saved here:

```text
results/one_step_a_analysis/H40_dppa_R1em1_A_near_target_random/report.md
```

## Training Data

### Broad Random Data

Baseline random trajectories:

```text
y     ~ Uniform(-1.2, 1.2)
ydot  ~ Uniform(-0.8, 0.8)
yddot ~ Uniform(-0.8, 0.8)
u     ~ Uniform(-0.4, 0.4)
theta ~ Uniform(0, 2pi)
v     = held PRBS, amp 1.5, hold 2..9 steps
```

Results:

- `random900` gave multi-step advantage but left a persistent offset.
- `random1800` helped only slightly.

Conclusion:

- More generic random data did not solve the closed-loop calibration problem.

### Pure Policy-Targeted Data

Pure policy-targeted data, without random anchoring, failed badly.

Interpretation:

- It was too narrow.
- It lacked broad excitation and produced fragile extrapolation.

### Mixed Policy-Targeted Data

The strong policy-targeted mixture was:

```text
random900 + one-step-policy450 + multi-step-policy450
```

This was option C. It worked very well:

```text
multi-step RMSE:        about 0.047
multi-step final error: about 0.005
```

and one-step remained poor.

Interpretation:

- Random data anchors the dynamics globally.
- Policy data calibrates the model in the closed-loop operating region.
- Including one-step policy data addressed the fairness concern that the data was generated only by multi-step.

### Near-Target Random Data

The cleaner non-policy training set was:

```text
random900 + near-target-random900
```

Near-target-random design:

```text
theta0 ~ Uniform(0, 2pi)
y0     ~ Uniform(0.72, 1.28)
ydot0  ~ Uniform(-0.45, 0.45)
yddot0 ~ Uniform(-0.35, 0.35)
```

Actuator state:

```text
60%: u0 = u_ss(theta0) + Normal(0, 0.22)
40%: u0 ~ Uniform(-0.35, 0.35)
```

Controls:

```text
held PRBS, amp 0.55, hold 4..14 steps
55% add v_ss(theta)
clip |v| <= 3
```

This was not generated by MPC.

Results:

- It worked nearly as well as option C.
- It generalized well to held-out near-target cases, phase-grid cases, and new target-regulation families.

Conclusion:

- The essential ingredient was near-target operating-region coverage, not policy targeting itself.

## Generalization Results

Evaluation sets:

1. original six cases,
2. held-out near-target box,
3. phase grid over unseen states,
4. new initial-condition families.

At `R = 1e-1`, `H = 40`, `delay_phase_product_actuator`:

```text
A = random900 + near-target-random900
B = random900 + one-step-policy450 + multi-step-policy450
C = random900
D = random1800
```

Main pattern:

- A and B both gave strong multi-step tracking.
- A was cleaner because it was non-policy.
- C and D retained the multi-step offset.
- One-step stayed poor under A and B, preserving the contrast.

Representative multi-step RMSE:

```text
A original six:          about 0.051
A heldout near-target:   about 0.032
A phase grid:            about 0.025
A new families:          about 0.032

B original six:          about 0.048
B heldout near-target:   about 0.030
B phase grid:            about 0.022
B new families:          about 0.029

C/D broad random only:   about 0.077 to 0.088
```

## What Worked

- Output-delay dictionaries.
- `delay_phase_product_actuator`.
- First-harmonic lifted controls `[v, v*sin(theta), v*cos(theta)]`.
- Horizon `H = 40`.
- `R = 1e-1` for a clean single-vs-multi contrast.
- Random data plus near-target operating-region data.
- Plan-conditioned diagnostics to identify model bias.

## What Did Not Work

- Relying on open-loop error alone.
- Full-state dictionaries for producing a clean closed-loop contrast.
- Simply pruning full-state closure terms.
- `H = 20`.
- Adding second-harmonic control channels.
- Large terminal weights.
- More broad random data alone.
- Pure policy-targeted data without random anchoring.
- Feedforward steady-state observables added on top of actuator-phase features.

## Recommended Default Experiment

Use:

```text
dictionary: delay_phase_product_actuator
controls:   [v, v*sin(theta), v*cos(theta)]
H:          40
R:          1e-1
data:       random900 + near-target-random900
target:     y = 1
rollout:    500 MPC steps
```

Report:

- closed-loop y RMSE,
- final absolute y error,
- control magnitude,
- plan-conditioned prediction RMSE,
- terminal prediction bias,
- evaluation on original, held-out near-target, phase-grid, and new-family cases.
