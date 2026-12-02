# Multi-step Koopman project website

Live page: https://solaris-jhu.github.io/Multi-step-Koopman/

This lightweight static page presents arXiv:2601.11901v1. The visual foundation is Battery-MI-DPC / TQPNet: Inter and Fraunces typography, SOLARIS navy, pill resource links, institutional logos, and responsive scientific figures. The animated abstract is the existing SOLARIS v13 artwork for this paper, with visible sampling markers tracing its original trajectory paths.

## Preview and validation

From the repository root, run:

```sh
python -m http.server 8000 --directory website
node --check website/main.js
node website/scripts/validate.mjs
node website/research/abstract-source/verify-abstract.mjs
node website/scripts/build.mjs
```

Open `http://localhost:8000/`. Use HTTP rather than opening a local file so the embedded SVG and playback controls share an origin. All fonts, mathematics rendering, logos, figures, and animation assets are hosted locally. No framework or package installation is required to serve, validate, or build the site.

## Editing

- `index.html`: research narrative, accessible figure captions, citation and scholarly metadata.
- `style.css`: shared SOLARIS visual language and responsive layouts.
- `main.js`: local KaTeX rendering, citation copying, animation controls, including resuming previously active playback when returning to the tab.
- `static/figures/`: original arXiv figure PDFs and faithful PNG renders, plus the SOLARIS graphical abstract.
- `research/source-map.md`: statement-to-source mapping and version decisions.
- `research/ASSETS.md`: asset provenance and rights.

Update the citation in both `citation.bib` and the HTML together. Preserve the distinction between arXiv v1 and the newer experiment suite in the research code. The root README citation uses the verified arXiv author order.

## Reproduce assets

```sh
node website/research/abstract-source/build-animated-abstract.mjs
node website/scripts/sync-abstract.mjs
python website/scripts/render-figures.py --source website/static/figures --output website/static/figures --dpi 440
node website/scripts/generate-social.mjs
```

Figure rasterization requires Poppler `pdftoppm` (or supply `--pdftoppm PATH`). Social preview generation requires Sharp 0.35.5; install it in a separate tooling directory or set `SHARP_MODULE` to its absolute module directory. Regular builds do not regenerate images or require these tools. The original paper plots contain some clipped title/legend glyphs; the website preserves the author assets and supplies complete descriptive captions.

## GitHub Pages

`.github/workflows/pages.yml` validates source and playback behavior, builds a clean artifact, updates `gh-pages`, requests a Pages build, and verifies the live files against that artifact. Repository Pages settings publish `gh-pages` at `/ (root)`. Source changes belong on `main`; the publishing branch contains only public site assets.

The workflow uses its repository-scoped `GITHUB_TOKEN` with `contents: write` and `pages: write` only in the deploy job. Pull requests validate without deployment. Build output (`_site/`), research notes, scripts, and experiment code are excluded from the public artifact. Relative asset paths support the `/Multi-step-Koopman/` project URL.

## Verification limits

Automated checks cover file references, equation rendering, SVG structure, animation playback and reduced motion, citation copying, metadata, and deployment bytes. A supported browser is needed to inspect the final rendered desktop/mobile layouts, keyboard operation, and browser console; static checks do not replace that inspection. The research simulations were not rerun as part of website creation.

The page links the three released experiment notebooks directly in Google Colab. Their Colab-only setup cells clone the public repository and select the experiment directory; the original scientific cells are preserved.
