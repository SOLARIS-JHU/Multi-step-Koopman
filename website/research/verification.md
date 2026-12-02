# Website verification

Date: 2026-12-02.

- Scientific audit: full arXiv v1 manuscript, appendices, and original figure assets read. Independent content review corrected equation references and confirmed all displayed experiment values and horizon qualifications.
- Source checks: local paths, anchor targets, duplicate IDs, image alternatives, button types, five-author scholarly metadata, structured data, matching BibTeX, and placeholder checks pass.
- Mathematics: all 27 displayed/inline LaTeX expressions render with local KaTeX in strict error mode.
- Animation: original SOLARIS v13 geometry preserved byte-for-byte; 312 unique IDs and 174 local references verified. Full-cycle updates, pause, restart, reduced-motion startup/change, and parent controls pass simulated-DOM tests.
- Interaction: citation clipboard content/status verified with a mocked clipboard. Focus rules, skip link, native links/buttons/details, overflow containers, and mobile breakpoints inspected in source.
- Visual assets: original paper plots, graphical abstract Sharp preview, and1200x630 social image inspected. Some paper labels are clipped in the author-supplied originals; complete explanatory captions retained.
- External resources: arXiv, code, experiment directory, author sites, university links, and SOLARIS reference pages checked by HTTP. Website-source link becomes available with the publishing commit.
- Build: clean artifact includes only public assets. Internal research notes, scripts, notebooks, and source renderer remain in the repository, outside the Pages artifact.
- Deployment: the workflow validates, publishes the exact artifact, requests a Pages build, and byte-compares core live assets. Its green completed run is the deployment verification record; a commit alone is insufficient.

## Explicit limits

A supported browser-control connection was not available in this session. Desktop/mobile rendered layout, keyboard traversal, browser console, and animation appearance in the live browser have not been directly inspected. Source checks and simulated-DOM tests do not replace those checks. The original research simulations were not rerun. The current code suite differs from the primary arXiv v1 experiment settings, as documented in source-map.md.

## Initial live deployment

- Main source commit: c9e145a5ca1ef6a6938a978af720da1de1486008.
- Initial gh-pages commit: bf59ffc6a8540bbf71dd0de3c7056183f2ddaf93.
- GitHub Pages build/deployment run46939950172 completed successfully.
- Live homepage returned HTTP200; all56 public files returned HTTP200 and matched the locally validated artifact byte-for-byte.
- All177 pre-existing research files other than the intentionally updated root README retain their original Git blob hashes.
