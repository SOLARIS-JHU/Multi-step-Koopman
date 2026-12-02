# SOLARIS Multi-step Koopman graphical abstract

This directory preserves the existing SOLARIS graphical abstract for **Least-Squares Multi-Step Koopman Operator Learning for Model Predictive Control**, arXiv:2601.11901. It is a method illustration, not a measured experimental plot.

## Pinned upstream sources

Retrieved December 2, 2026 from the SOLARIS papers site and repository, at commit [`10dc6cf1322ff572efabf3ee1ea5c5dd49c7787c`](https://github.com/SOLARIS-JHU/solaris-website/commit/10dc6cf1322ff572efabf3ee1ea5c5dd49c7787c).

| Local file | Original source |
| --- | --- |
| `graphical-abstract-static.svg` | [`static/images/papers/v13/arxiv-2601.11901.svg`](https://github.com/SOLARIS-JHU/solaris-website/blob/10dc6cf1322ff572efabf3ee1ea5c5dd49c7787c/static/images/papers/v13/arxiv-2601.11901.svg) |
| `paper-abstracts-v13.js` | [`static/js/paper-abstracts-v13.js`](https://github.com/SOLARIS-JHU/solaris-website/blob/10dc6cf1322ff572efabf3ee1ea5c5dd49c7787c/static/js/paper-abstracts-v13.js) |
| `abstracts_v13.json` | [`data/abstracts_v13.json`](https://github.com/SOLARIS-JHU/solaris-website/blob/10dc6cf1322ff572efabf3ee1ea5c5dd49c7787c/data/abstracts_v13.json) |

The authoritative mapping is `key: opt25`, `number: 25`, `preview: images/papers/v13/arxiv-2601.11901.svg`. The SVG retains an internal `data-design-system="solaris-v9"` attribute from its source; the current approved gallery revision is v13. Do not substitute the older v6 paper preview.

The renderer's Git blob SHA is `ad22efa8b90b6bd40580744a7e9c1626ce8f447a`. The local copy was verified against this upstream blob.

SHA-256 checksums:

| Input | SHA-256 |
| --- | --- |
| Original SVG | `903cd6703e42450e95a44f13fd6055a1d490e2ccae24db964c6f439e47d06d8f` |
| Original renderer | `0ebc68d020f061708cd6f66ca51dd781da64c88ad08325b1c2f946ac009167d0` |
| Generated animated SVG | `c3dea1c1260e4ddfd2d40891ba94ee20cc761e7eda5fb248b38cd9ca127d5e7b` |

## Generation and preservation

```sh
node build-animated-abstract.mjs
node verify-abstract.mjs
```

The build script reads the unchanged original SVG and extracts the exact `opt25` function from the pinned renderer. `koopman-updater.js` records the extracted function. The script appends a standalone playback controller; original geometry, mathematical glyph paths, labels, arrows, colors, and updater code remain unchanged. Three visible sampling markers follow the three existing trajectory paths; the native SVG motion uses the same pause/restart clock. These markers clarify sampling without adding numerical curves. Regeneration requires only Node.js built-ins. Checksums prevent silent replacement with a different upstream revision.

The original updater has an 11-second cycle. It varies the stroke widths of the three prediction paths and lowers the opacity of three dictionary bars, illustrating direct multi-step prediction and optional pruning. The trajectory curves are illustrative source geometry and are not recreated or treated as paper results. No synthetic benchmark data have been added.

## Integration and playback

Embed `graphical-abstract-animated.svg` with an HTML `<object type="image/svg+xml">` served from the same origin. Scripted SVG does not animate when embedded with `<img>`. Include `graphical-abstract-static.svg` as the object fallback. Give the object a descriptive accessible label and provide page-level playback controls.

After the object's load event, access `object.contentWindow.SolarisKoopmanAbstract`:

- `play()` resumes playback unless reduced motion is requested.
- `pause()` stops playback.
- `restart()` returns to time zero and plays unless reduced motion is requested.
- `isPlaying()`, `reducedMotion()`, and `currentTime()` report state.

The object window emits `solaris-animation-state` events with `{playing, reducedMotion, seconds}`. It starts at two seconds so the reduced-motion view remains informative. A change to reduced-motion mode pauses playback. Hidden documents do not accumulate animation time.

## Checks and preview

`verify-abstract.mjs` confirms that removing the added script and sampling-marker group reproduces the source SVG byte-for-byte, all 312 original IDs are unique, all 174 local SVG references resolve, animation attributes remain finite, playback changes the intended elements, pause holds time, restart resets time, and reduced motion prevents playback. The playback tests use a DOM mock and do not substitute for final browser testing.

`graphical-abstract-preview.png` was rendered from the original SVG at 1520 pixels wide with Sharp 0.35.5, then visually inspected. Mathematical glyphs, arrows, and labels render intact without overlaps. Use Sharp or a browser for future previews; ImageMagick's SVG renderer has clipped the glyph paths in other SOLARIS figures.

## Attribution

Graphical abstract and original updater: SOLARIS, reused at the project owner's request from the existing SOLARIS papers page. The upstream repository has no `LICENSE` file at the pinned revision; this record does not apply a new license to the source artwork. Keep this provenance when copying the assets into the website.
