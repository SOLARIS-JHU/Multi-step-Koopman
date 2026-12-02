# Website verification

Date: 2026-12-02.

- Scientific audit: full arXiv v1 manuscript, appendices, and original figure assets read. Independent content review corrected equation references and confirmed all displayed experiment values and horizon qualifications.
- Source checks: local paths, anchor targets, duplicate IDs, image alternatives, button types, five-author scholarly metadata, structured data, matching BibTeX, and placeholder checks pass.
- Mathematics: all 27 displayed/inline LaTeX expressions render with local KaTeX in strict error mode.
- Animation: original SOLARIS v13 geometry preserved byte-for-byte; 312 original IDs and 174 local references verified (the later sampling-marker adaptation adds four IDs). Full-cycle updates, pause, restart, reduced-motion startup/change, and parent controls pass simulated-DOM tests.
- Interaction: citation clipboard content/status verified with a mocked clipboard. Focus rules, skip link, native links/buttons/details, overflow containers, and mobile breakpoints inspected in source.
- Visual assets: original paper plots, graphical abstract Sharp preview, and1200x630 social image inspected. Some paper labels are clipped in the author-supplied originals; complete explanatory captions retained.
- External resources: arXiv, code, experiment directory, author sites, university links, and SOLARIS reference pages checked by HTTP. Website-source link becomes available with the publishing commit.
- Build: clean artifact includes only public assets. Internal research notes, scripts, notebooks, and source renderer remain in the repository, outside the Pages artifact.
- Deployment: the workflow validates, publishes the exact artifact, requests a Pages build, and byte-compares core live assets. Its green completed run is the deployment verification record; a commit alone is insufficient.

## Explicit limits

A supported browser-control connection was unavailable during the initial deployment; the follow-up below records subsequent browser checks. Mobile rendered layout and full keyboard traversal remain unverified. Source checks and simulated-DOM tests do not replace those checks. The original research simulations were not rerun. The current code suite differs from the primary arXiv v1 experiment settings, as documented in source-map.md.

## Initial live deployment

- Main source commit: c9e145a5ca1ef6a6938a978af720da1de1486008.
- Initial gh-pages commit: bf59ffc6a8540bbf71dd0de3c7056183f2ddaf93.
- GitHub Pages build/deployment run46939950172 completed successfully.
- Live homepage returned HTTP200; all56 public files returned HTTP200 and matched the locally validated artifact byte-for-byte.
- All177 pre-existing research files other than the intentionally updated root README retain their original Git blob hashes.

## Colab, animation, and results follow-up — 2026-12-02

- Replaced the example-specific statistic cards with a qualitative results lead, retaining the original plots and their experimental qualifications.
- Added direct Colab links for all three released notebooks and Colab-only repository setup cells. Notebook format validation, local no-op behavior, and mocked Colab clone/change-directory/rerun checks pass; original notebook cells, outputs, and metadata are preserved. Google-hosted execution and the research experiments were not rerun.
- Added three visible sampling markers along the original illustrative trajectories. Byte comparison confirms the original artwork and updater remain intact. Native SVG motion is driven by the same clock as pause, restart, and reduced-motion handling.
- Regression checks verify automatic resume after returning to the page and preservation of an explicit user pause.
- Desktop preview inspected in Chrome: the new results text and three Colab links render; animation controls toggle correctly; the sampling marker changes rendered position between observations. No application console errors were observed (only an unrelated browser-extension metadata error).
- Local source/metadata/asset checks, all 27 KaTeX expressions, animation/controller checks, and clean static build pass. The deployment workflow records the corresponding published commit and performs live byte verification.

- Post-commit browser resource check: the direct Duffing Colab URL loads the published notebook, including the new instruction and setup cells, without a sign-in requirement for viewing. Runtime execution was not performed.
