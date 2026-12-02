# Scientific audit — Multi-step Koopman website

Audit date: 2026-12-02. Primary scientific source: **arXiv:2601.11901v1**, submitted 17 January 2026. Read all 17 PDF pages, Sections 1–7, and Appendices A–C, cross-checked against the complete TeX source. The arXiv record exposes only v1 at the time of this audit.

## Sources and version selection

- Record: https://arxiv.org/abs/2601.11901
- Fixed PDF: https://arxiv.org/pdf/2601.11901v1
- Fixed HTML: https://arxiv.org/html/2601.11901v1
- Original source archive: https://arxiv.org/src/2601.11901v1
- Local source: `source/root.tex`; PDF `paper.pdf`; extracted searchable text `paper.txt`; HTML `paper.html`; archive `source.tar.gz`.
- Author-maintained publication list: https://sites.google.com/view/liangdot/homepage — lists this work as **submitted to Automatica**, not accepted/published. The PDF footer also says “Preprint submitted to Automatica.” An official publisher publication record was not located. Public page should say **arXiv preprint · 2026**; do not present Automatica as an accepted venue.
- Code inspected by the companion code audit at `SOLARIS-JHU/Multi-step-Koopman` commit `760f873f9ccddacdf1e7d001dc3d1cf43a72df9b` contains later/different experiments under `Final Paper Experiments/` (Duffing H=20, Allen–Cahn, time-varying system), whereas v1 evaluates only van der Pol and Duffing. These results must not silently be substituted for the v1 results. Use the original five figure PDFs supplied with the fixed arXiv version.

## Bibliography and affiliations

The exact **arXiv record title** is **Least-Squares Multi-Step Koopman Operator Learning for Model Predictive Control**. The **PDF/TeX title differs**: **A Least-Squares Multi-Step Koopman Operator for Model Predictive Control**. Use the arXiv record title for the website and bibliographic metadata, and retain this discrepancy here. Do not combine the two into a fabricated title.

Ordered authors, as both arXiv and manuscript state:

| Order | Author | Manuscript affiliation | Note |
|---|---|---|---|
| 1 | Liang Wu | Johns Hopkins University; Massachusetts Institute of Technology | Equal contribution; corresponding author |
| 2 | Wallace Gian Yion Tan | Massachusetts Institute of Technology | Equal contribution |
| 3 | Leqi Zhou | Massachusetts Institute of Technology | |
| 4 | Richard D. Braatz | Massachusetts Institute of Technology | |
| 5 | Jan Drgona | Johns Hopkins University | Author's institutional presentation may use Ján Drgoňa; manuscript/arXiv spelling is Jan Drgona. |

Exact institutional addresses in the manuscript: Johns Hopkins University, MD 21218, USA; Massachusetts Institute of Technology, MA 02139, USA. No department is given; do not invent departmental affiliations.

Verified author links: Liang Wu https://sites.google.com/view/liangdot/homepage (paper appears in his publication list); Jan Drgona https://drgona.github.io (linked from Wu’s primary author page). Other authors can remain plain text unless their links are separately verified.

Suggested citation:

```bibtex
@misc{wu2026leastsquaresmultistepkoopmanoperator,
  title = {Least-Squares Multi-Step Koopman Operator Learning for Model Predictive Control},
  author = {Liang Wu and Wallace Gian Yion Tan and Leqi Zhou and Richard D. Braatz and Jan Drgona},
  year = {2026},
  eprint = {2601.11901},
  archivePrefix = {arXiv},
  primaryClass = {eess.SY},
  doi = {10.48550/arXiv.2601.11901},
  url = {https://arxiv.org/abs/2601.11901}
}
```

## Page-ready scientific narrative and source map

| Proposed statement | Primary source | Necessary qualification |
|---|---|---|
| Learn the prediction horizon directly for Koopman model predictive control. | §3, Eq. (12) | A concise explanatory punchline, not a measured performance claim. |
| Conventional one-step extended dynamic mode decomposition (EDMD) fits a lifted linear model and repeatedly applies it to predict a horizon. Repeated application can amplify approximation errors. | §§2.1–2.2, Eqs. (6)–(9); §4, Eqs. (41)–(42) | “Can” is essential: this is not a claim all one-step models diverge. |
| Multi-step EDMD learns the condensed state–control mapping required by MPC directly, avoiding explicit identification and subsequent condensation of A, B, C. | §3, Eq. (12) | It remains an approximate predictor of the nonlinear dynamics. |
| The identification problem is convex least squares; fitting a single A and B through their matrix powers instead produces a nonconvex objective. | §3, Eqs. (11)–(12) | The convexity is of the stated fixed-dictionary identification problem. Do not imply exact nonlinear identification. |
| Each prediction horizon and state coordinate can be fit independently. Only earlier control inputs enter a given prediction step, preserving the causal lower-block-triangular structure of F. | §3.1, Eqs. (14)–(15) | Parallelizable is supported; no measured training speedup is reported. |
| Optional elastic-net regularization improves conditioning and promotes sparse observable coefficients; low-contribution observables can then be pruned. | §5, Eq. (61), Appendix C Algorithm 1 | Optional; do not imply a universal accuracy-preservation guarantee. |
| At deployment, lift the measured state once, solve the condensed QP, apply the first control, then repeat with new state feedback. | §2 MPC construction, Eq. (10); §5 “Offline learning, Online MPC” | Online QP optimization still occurs. This is not neural-policy forward-pass control. |
| The error analysis avoids factors arising from repeated composition of an estimated one-step operator. | §4.3, Theorem 2 / Eq. (56), compared with Eq. (42) | Autonomous-system, compact-domain, sampling and regularity assumptions apply. Target-map smoothness can still depend on horizon; do not claim horizon-independent error. |
| The reported numerical evidence comprises simulations of van der Pol and Duffing oscillators. | §6, Figures 1–5 | No hardware experiment, PDE experiment, fleet experiment, online timing, CPU/GPU benchmark, or physical application is reported in v1. |
| Pruning reduced the observable dimension from 66 to 25 for van der Pol and 120 to 13 for Duffing, with nearly overlapping plotted prediction error. | §§6.1.1, 6.2.1; Figures 1 and 3 | These are two reported configurations, not a universal compression ratio. |
| Multi-step MPC and its pruned variant regulate the two simulated oscillators to the origin in the displayed experiments. | §§6.1.2, 6.2.2; Figures 2, 4, 5 | This is an empirical observation, not a general nonlinear closed-loop stability guarantee. |

Suggested short summary: “Multi-step EDMD learns the future state trajectory needed by model predictive control directly from data. With a fixed nonlinear observable dictionary, the horizon prediction model is identified through convex least squares and can be trained independently across prediction steps and state coordinates. The resulting predictor is used in a condensed quadratic program, with optional regularization and observable pruning. The paper demonstrates the approach in two nonlinear oscillator simulations.”

## Essential algorithm and equations

Use `\psi` for the state lifting (the abstract/introduction sometimes uses `\phi`; the algorithm uses `\psi`). Let `H` be the prediction horizon, `n_x` the number of states, `n_u` controls, `N` observable count, and `M_m` training trajectories.

1. **Offline data:** collect trajectories `(x_{j,0}, x_{j,1}, …, x_{j,H}; u_{j,0}, …, u_{j,H-1})`. Specify a dictionary `\psi(x)∈R^N` and compute it at each trajectory’s initial state. The dictionary is prescribed; it is not jointly trained as a neural encoder.
2. **Fit causal horizon maps:** for each `k=1,…,H` and `i=1,…,n_x`, fit state coordinate `x^i_{j,k}` from `\psi(x_{j,0})` and controls `u_{j,0:k-1}`. This gives Eq. (15). Zero-padding controls after `k−1` gives a lower-block-triangular `\mathbf F`.
3. **Optionally regularize and prune:** Eq. (61) adds an L2 penalty to both E and F coefficients and an L1 penalty to E coefficients only. Appendix C discards observables whose corresponding E columns have infinity norm below `\epsilon_E`. Describe this mathematically; the printed pseudocode has row/column indexing inconsistencies (see notes below).
4. **Assemble predictor:** original Eq. (8), learned directly through Eq. (12):

```latex
X = \mathbf E\psi(x_t)+\mathbf F U,
\qquad X=[x_{t+1}^{\top},\ldots,x_{t+H}^{\top}]^{\top},
\quad U=[u_t^{\top},\ldots,u_{t+H-1}^{\top}]^{\top}.
```

For predicted, not true, states the website may explicitly use `\widehat X` and explain that this marks the approximation; it should not silently change meaning.

5. **Training objective**, Eq. (12), with causal structure as §3.1:

```latex
\min_{\mathbf E,\mathbf F}\sum_{j=1}^{M_m}
\left\|X_j-\mathbf E\psi(x_{j,0})-\mathbf F U_j\right\|_2^2.
```

6. **Optional regularized row objective**, Eq. (61):

```latex
\min_{E_{k,i},F_{k,i}}
\|\mathbf G E_{k,i}+\mathbf H_k F_{k,i}-h_k^i\|_2^2
+\beta\|[E_{k,i}^{\top},F_{k,i}^{\top}]^{\top}\|_2^2
+\tau\|E_{k,i}\|_1.
```

Here `\mathbf G` contains lifted initial states, `\mathbf H_k` contains each trajectory’s first k controls, and `h_k^i` contains target coordinate i at step k. G can be reused across every horizon; H_k across every state coordinate. `\beta,\tau≥0` in Algorithm 1; §5 describes positive values.

7. **Online QP**, Eq. (10):

```latex
\min_U\ U^\top\bar R U+
(\mathbf E\psi(x_t)+\mathbf F U)^\top\bar Q(\mathbf E\psi(x_t)+\mathbf F U),
```

subject to box bounds on the predicted state vector and control vector. `Q,P` are positive semidefinite; `R` is positive definite. The QP has `H n_u` control decision variables; the lifted state dimension does not add online decision variables. The lift is evaluated once per MPC solve, not once per QP iteration. State feedback must remain in the graphical abstract description.

## Theory: exact scope and maintenance cautions

Theorem 2’s bound, Eq. (56), for a coordinate i and horizon step k:

```latex
\|f_i^{(k)}-E_{k,i}^{\top}\boldsymbol\psi\|_{\mathcal H}
\le C_{\mathrm{ms}}\left[
p^{-s}\|f_i^{(k)}\|_{H^s_\mu(\Omega)}+
\sqrt{N^2\log M_m/M_m}\right].
```

The first term is finite-dictionary approximation; the second is finite-data estimation. The theorem does not iterate a learned one-step operator. It does **not** eliminate all dependence on k, since `\|f_i^{(k)}\|_{H^s}` may grow with k. Avoid the text’s broad “does not degrade with horizon” paraphrase.

Assumptions in §4 and Appendix A:

- Autonomous `x_{t+1}=f(x_t)` for the theorem, continuous `f:Ω→Ω`, compact `Ω=[−1,1]^{n_x}` with uniform measure.
- A bounded Koopman operator on `L²(μ)`; regularity of target maps `f^(k)∈H^s_μ(Ω)`, `s≥2`.
- Complete orthonormal Legendre basis; theory dictionary is a tensor product of maximum degree p in **each coordinate**, so `N=(p+1)^{n_x}`. Numerical examples instead use **total-degree** dictionaries. Do not conflate these dictionary sizes.
- I.i.d. sampled initial states, no statistical treatment of measurement noise in the stated theorem; one trajectory contributes one sample per horizon-map regression.
- Appendix A controls empirical Gram conditioning and assumes `η<1`; simplified regression bound uses `M≫N²`. This qualification is not explicit in the short Lemma 2 statement but is required in its proof.
- Regression lemma probability is at least `1−2M^−2`; per-coordinate/per-step bound does not automatically establish a single simultaneous uniform safety guarantee over all time/operating conditions.
- Boundedness on Sobolev spaces is also assumed in the single-step comparison.

Neither theorem proves nonlinear closed-loop MPC stability, recursive feasibility, robustness to arbitrary disturbances, a safety guarantee, or execution-time certification for this implementation.

Internal transcription issues, not for prominent public discussion:

- Theorem 2’s proof swaps the starred and empirical coefficients in a displayed excess-risk subtraction/next norm; reproduce the stated theorem only with assumptions, not the typo-bearing proof.
- Appendix C calls `E_{l,:}` a column and then writes E/F row pruning. Conceptually pruning refers to observable columns of E and corresponding entries of ψ; F is indexed by controls, not observable columns. Do not reproduce this malformed indexing in an explanatory diagram.
- Eq. (27) matrix solution orientation may not match the preceding correlation-matrix convention. Avoid using it in the website.
- Closed-loop Q/R settings are written `Q=I_N`, `R=.01I_m`, despite output-state cost and notation dimensional ambiguity. Public prose can say “quadratic state/input cost” rather than silently changing matrix dimensions.

## Numerical results and context

No numeric table of exact MSE, objective values, solve times, training times, hardware, batch size, repeated-seed statistics, confidence intervals, or performance speedup appears in v1. Do not manufacture these from plot pixel readings or later code results. The MSE definition averages squared Euclidean state error, Eq. (63); plots show `log10(MSE(k))`.

| Setting | van der Pol (§6.1) | Duffing (§6.2) |
|---|---|---|
| Dynamics | `xdot1=x2`; `xdot2=μ(1−x1²)x2−ω0²x1+u` | `xdot1=x2`; `xdot2=−δx2−αx1−βx1³+u` |
| Parameters | μ=5; ω0=.8 | δ=.2; α=−1; β=1 |
| Training trajectories | 200,000 | 2,000 |
| Prediction horizon | 20 steps | 50 steps |
| Time step | .01 s | .025 s |
| Integration | fourth-order Runge–Kutta | fourth-order Runge–Kutta |
| Initial states | Uniform in [−2,2]² | Same initial-state sampling as van der Pol |
| Training inputs | Pseudorandom binary sequence, ±.5 | Pseudorandom binary sequence, ±1 |
| Dictionary | Scaled Legendre, total degree ≤10 | Scaled Legendre, total degree ≤14 |
| Observable count | 66 → 25 with pruning | 120 → 13 with pruning |
| Pruning threshold εE | 10^−3 | 10^−2 |
| One-step spectral radius reported | 1.38 | 2.5 |
| MPC input bounds | −10≤u≤10 | −1≤u≤1 |
| MPC state constraints | None | None |
| Closed-loop comparisons | Multi-step and pruned multi-step only; one-step excluded after unstable open-loop prediction | Multi-step and pruned multi-step, H=50; one-step EDMD shortened to H=10 after long-horizon instability |

Derived dictionary reductions are 62.1% and 89.2% (respectively `(66−25)/66` and `(120−13)/120`), but prefer the exact before/after counts so the result is directly source-matched. No need to introduce extra derived statistics.

Important plot interpretation:

- Figure 1: one-step model has **lower** MSE over the early part of the VDP horizon; multi-step is better near the long-horizon blow-up. Do not say multi-step is uniformly more accurate at every step.
- Figure 3: paper prose says one-step predictions diverge after k=20, but the plotted red curve shoots upward around k≈13. Do not state an exact divergence step in website copy. Say the plotted one-step error grows sharply over the horizon.
- Figures 2 and 4 are example state/control trajectories, not multi-seed aggregate results. Input bounds were satisfied in these simulations; no state constraints were imposed.
- Figure 5 shows Duffing trajectories and separatrix, with one-step crossing between basins while both multi-step variants approach the origin. Closed-loop baseline horizon differs, so keep that caveat next to the comparison.
- There is no separate pruning plot. Pruned/unpruned traces appear together in the original figures; the dictionary counts are reported in prose.

Suggested punchline: **“Learn the horizon directly. Keep the MPC problem quadratic.”** Or **“Long-horizon prediction, learned through convex least squares.”** Results heading: **“Smaller dictionaries. Stronger long-horizon predictions in two nonlinear oscillators.”** Avoid “faster by X,” “guaranteed stable,” or “near-optimal” here.

## Original figure assets

The original vector PDFs below come unchanged from the source archive for arXiv v1. `figures/` contains direct 440-dpi Poppler rasterizations, without recoloring, tracing, or redrawing data. Preserve PDFs as source assets when copying into the website repository. Reproduce these renders using `render-figures.py`; `figures/manifest.json` records dimensions and SHA-256 checksums.

| Paper figure | Original file under `source/Figures/` | PNG under `figures/` | Raster dimensions |
|---|---|---|---|
| 1 | `vdp_mse_and_traj.pdf` | `vdp_mse_and_traj.png` | 1424×1730 |
| 2 | `vdp_closedloop2.pdf` | `vdp_closedloop2.png` | 1424×1822 |
| 3 | `duffing_log_mse.pdf` | `duffing_log_mse.png` | 1901×899 |
| 4 | `duffing_closedloop.pdf` | `duffing_closedloop.png` | 2035×1822 |
| 5 | `duffing_mpc_phase_portrait_with_separatrix.pdf` | `duffing_mpc_phase_portrait_with_separatrix.png` | 2518×1907 |

**Source quality limitation:** original PDF figures already truncate some right-edge title/legend glyphs, especially Figures 1/2; these are not website CSS crops. Test renders after expanding MediaBox/CropBox did not restore missing glyphs; text was already truncated inside the vector content. Test-only files in `expanded-pdf/` and `*-expanded.png` should not be deployed. Figure 3 has an original 50-step tick-placement artifact. Preserve the original assets and explain their content in accurate accessible captions, or use a later author-supplied corrected version only after verification that its data still match v1. Do not reconstruct missing chart content from guesses.

Suggested captions:

- Figure 1: “Van der Pol prediction error and an example one-step rollout. The multi-step models retain similar accuracy after pruning from 66 to 25 observables; the one-step predictor’s error grows sharply late in the 20-step horizon. The vertical error scale is logarithmic.”
- Figure 2: “Van der Pol state and control trajectories for multi-step MPC and its pruned variant. Both regulate the displayed simulation to the origin with input bounds −10≤u≤10; no state constraints were imposed.”
- Figure 3: “Duffing prediction error over a 50-step horizon. The pruned model uses 13 of the original 120 observables and closely follows the full multi-step model. The one-step predictor becomes inaccurate over the longer horizon.”
- Figure 4: “Duffing closed-loop state and input trajectories. The multi-step controllers use H=50; the one-step baseline is shortened to H=10 because of long-horizon prediction instability. Input bounds are −1≤u≤1 and no state constraints are imposed.”
- Figure 5: “Duffing phase trajectories. Multi-step MPC and its pruned variant approach the origin in this simulation; the one-step controller moves between the two attraction basins. The baseline uses a shorter prediction horizon.”

arXiv’s record links its nonexclusive distribution license (`https://arxiv.org/licenses/nonexclusive-distrib/1.0/`), which is not a general Creative Commons reuse license. Assets are author materials incorporated into the user-authorized project page; retain provenance and do not relabel them as MIT-licensed code. No external stock imagery is needed.

## Verification record

- Read entire manuscript and every appendix from source; checked original plotted figures visually.
- Verified paper record, submission date, author order, affiliations, equal-contribution statement, corresponding author, and DOI.
- Checked official author publication list; no accepted/published journal record verified.
- Inspected every numeric value proposed above against §6 and original figures.
- Identified later code-version experiments and preserved v1 scientific content separately.
- Flagged manuscript title discrepancy, theorem assumptions, baseline-horizon difference, proof/pseudocode indexing issues, and existing figure clipping for maintenance.
