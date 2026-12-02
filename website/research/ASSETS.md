# Asset provenance

| Asset | Source and treatment | Rights |
| --- | --- | --- |
| Graphical abstract | SOLARIS papers v13, opt25/arXiv2601.11901, commit10dc6cf1322ff572efabf3ee1ea5c5dd49c7787c. Original geometry and updater preserved; standalone playback wrapper and three moving sampling markers on the existing illustrative trajectories added. See abstract-source/README.md. | Original SOLARIS artwork, reused at project owner's request; no new license applied |
| Five figure PDFs | Unchanged `Figures/` files in https://arxiv.org/src/2601.11901v1 | Author paper assets; arXiv nonexclusive distribution license is not a general CC license |
| Figure PNGs | Poppler440dpi renders of the original PDFs; no curve/axis reconstruction. Checksums in figure-manifest.json. | Same rights as source figures |
| JHU Whiting logo | Reused from SOLARIS Battery-MI-DPC template via Battery-Safe-RH-MI-DPC website/static/logos/jhu-whiting.svg | Johns Hopkins institutional mark |
| MIT logo | Exact inline `.mit-logo` SVG from https://www.mit.edu/, retrieved2026-12-02. Self-contained vector paths; default black fill. | MIT institutional mark |
| SOLARIS logo | Existing SOLARIS website logo, reused from Battery-MI-DPC template | SOLARIS |
| Inter/Fraunces | Locally hosted template fonts; sources.json and OFL files kept beside fonts | SIL Open Font License |
| KaTeX0.16.22 | Locally hosted renderer/styles/fonts inherited from verified template | MIT license retained in static/vendor/katex/LICENSE |
| Social image | scripts/generate-social.mjs combines original static abstract with page title in a1200x630 layout | Website layout plus original abstract rights |
| HTML/CSS/JS foundation | Battery-MI-DPC and TQPNet via Safe Battery adaptation | Apache2.0; LICENSE and NOTICE retained |

Figure source names: vdp_mse_and_traj.pdf (paper Fig.1), vdp_closedloop2.pdf (Fig.2), duffing_log_mse.pdf (Fig.3), duffing_closedloop.pdf (Fig.4), duffing_mpc_phase_portrait_with_separatrix.pdf (Fig.5). All numerical curves are author-provided; no benchmark curves were generated for the website.

The local original renderer is saved only in the source tree. The public deployment includes the compact standalone SVG, not the entire papers-gallery renderer.
