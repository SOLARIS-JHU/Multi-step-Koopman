# Website scientific source map

Audit date: 2026-12-02. Primary source: [arXiv:2601.11901v1](https://arxiv.org/abs/2601.11901v1), submitted 2026-01-17. Read the entire 17-page manuscript, Sections 1–7 and Appendices A–C, and inspect the original TeX/figure assets. Research code is pinned for this audit to [`760f873f9ccddacdf1e7d001dc3d1cf43a72df9b`](https://github.com/SOLARIS-JHU/Multi-step-Koopman/tree/760f873f9ccddacdf1e7d001dc3d1cf43a72df9b).

Detailed records: [paper audit](paper-audit.md), [code audit](code-audit.md), [asset provenance](ASSETS.md), [design review](design-reference-review.md).

| Website content | Primary evidence | Interpretation retained |
| --- | --- | --- |
| Exact title, ordered authors, date, DOI, citation | arXiv record; manuscript first page | arXiv record title used; see title discrepancy below |
| JHU/MIT affiliations, equal contributions, corresponding author | Manuscript p. 1 | University-level affiliations only; no invented departments |
| Preprint status | arXiv record; author publication list; PDF footer | Submission to Automatica is not acceptance or publication |
| Hero punchline and summary | Sections 2.2–3, Eq. (12) | Convex fixed-dictionary identification and online QP; no timing claim |
| One-step error propagation and nonconvex matrix-power fitting | Sections 2.1–3, Eqs. (6)–(11); Section 4.3 | Errors can compound; no claim all one-step models diverge |
| Direct mapping and causal input structure | Eqs. (8), (12), (14)–(15) | Future states are surrogate predictions; F is block lower triangular |
| Offline data, independent horizon/coordinate regressions | Section 3.1 | Parallelizable structure, no measured parallel speedup |
| Elastic-net penalties and optional pruning | Section 5, Eq. (61); Appendix C | L2 on E/F, L1 on E; prune E columns/observable entries, not F control columns |
| State lifting, online QP, first-action feedback | Sections 2.2 and 5, Eq. (10) | Online optimization remains; fixed learned model |
| Finite-sample theory comparison | Sections 4.1–4.3, Theorems 1–2, Eqs. (42)–(43), (56), Appendix A | Autonomous compact-domain theory, Legendre basis, regularity and sufficient i.i.d. samples; no closed-loop safety theorem |
| VDP detailed experiment settings (H20; 200,000 training trajectories) | Section 6.1, Figures 1–2 | van der Pol simulation; nearly overlapping multi-step MSE; one-step omitted from closed-loop test |
| VDP dt .01 s, degree10, initial box, threshold, PRBS and dynamics | Section 6.1.1 | Fourth-order Runge–Kutta; exact manuscript settings |
| VDP control bounds -10 to10; no state constraints | Section 6.1.2 | Empirical closed-loop regulation, not general stability |
| 120 to13 observables; H50; 2,000 training trajectories | Section 6.2, Figure 3 | Duffing simulation; no pixel-derived MSE or speedup |
| Duffing dt .025 s, degree14, threshold, PRBS and dynamics | Section 6.2.1 | Initial-state sampling as VDP; exact manuscript settings |
| Duffing closed-loop state/input and phase curves | Section 6.2.2, Figures 4–5 | One-step H10 vs multi-step H50, input bounds -1 to1, no state bounds |
| MSE metric and missing statistical context | Eq. (63) and Section 6 | Mean squared Euclidean state error, log10 plot; no reported confidence intervals or runtime hardware |
| Conceptual animated graphical abstract | SOLARIS v13 opt25, pinned separately | Original illustrative geometry/updater; no fabricated measured results |
| Current code resources | Pinned code tree, Final Paper Experiments/README.md and reproduce.py | Later Duffing H20 / Allen–Cahn / time-varying suite separated from v1 |

## Version and transcription discrepancies

- The arXiv record title is “Least-Squares Multi-Step Koopman Operator Learning for Model Predictive Control.” The PDF/TeX title is “A Least-Squares Multi-Step Koopman Operator for Model Predictive Control.” Use the record title consistently for the website and citation; do not merge titles.
- Root README BibTeX originally had incorrect author order and malformed separators. Website integration corrects it to the arXiv author list and uses a preprint entry instead of an unverified conference entry.
- Current code contains later experiments and should not be treated as a reproduction of every v1 figure. No later-code metrics were imported into the public results.
- Appendix C's row/column pruning notation is inconsistent. The explanatory page states the dimensionally consistent observable-column interpretation described in Section 5, and does not copy the malformed pseudocode.
- Duffing prose and plot differ on the exact step at which one-step errors grow sharply. The page makes no exact divergence-step claim.
- Original vector figures clip some right-edge glyphs. Expanding page boundaries did not restore missing glyphs; retain the original data and use complete captions. These are source-asset limitations, not CSS clipping.

## Checks

Scientific review verified the final page's author order, affiliations, numerical settings, equations, algorithm stages, and qualifications against v1. Structural/playback checks and the publication workflow are recorded in `verification.md`. No physical experiment or research rerun was performed. No browser visual inspection is implied by automated source checks.

## December 2 follow-up

The results lead now emphasizes long-horizon prediction and closed-loop regulation in the reported oscillator simulations. Example-specific metric cards were removed; detailed settings and original figures remain. Direct Google Colab links open the three current experiment notebooks. Their setup cells fetch the released repository before unchanged scientific cells run. The original graphical abstract is retained with visible markers sampling its existing illustrative trajectories; the updater and sampling motion share playback controls and reduced-motion behavior. Returning from a background tab now resumes playback only if the user had not paused it.
