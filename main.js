'use strict';
document.addEventListener('DOMContentLoaded', () => {
  if (typeof renderMathInElement === 'function') {
    renderMathInElement(document.body, {
      delimiters: [{left:'$$',right:'$$',display:true},{left:'\\(',right:'\\)',display:false}],
      throwOnError: false
    });
  }
  const copy = document.getElementById('copy-bibtex');
  copy.addEventListener('click', async () => {
    const citation = document.getElementById('bibtex');
    const status = document.getElementById('copy-status');
    try {
      await navigator.clipboard.writeText(citation.textContent);
      status.textContent = 'Citation copied.';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(citation);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      status.textContent = 'Citation selected. Use your browser’s Copy command.';
    }
  });
  const object = document.getElementById('abstract-animation');
  const toggle = document.getElementById('toggle-animation');
  const restart = document.getElementById('restart-animation');
  const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
  let api = null;
  let resumeOnVisible = false;
  function sync() {
    if (!api) return;
    const reduced = motion.matches || api.reducedMotion();
    if (reduced && api.isPlaying()) api.pause();
    toggle.disabled = reduced;
    restart.disabled = reduced;
    toggle.textContent = reduced ? 'Reduced motion enabled' : api.isPlaying() ? 'Pause animation' : 'Play animation';
    toggle.setAttribute('aria-label', toggle.textContent);
  }
  function connect() {
    try {
      const view = object.contentWindow;
      api = view?.SolarisKoopmanAbstract;
      if (!api) return;
      view.addEventListener('solaris-animation-state', sync);
      sync();
    } catch {
      // The static fallback and the full-size link remain available.
    }
  }
  object.addEventListener('load', connect);
  connect();
  toggle.addEventListener('click', () => {
    if (!api || motion.matches) return;
    resumeOnVisible = false;
    api.isPlaying() ? api.pause() : api.play();
    sync();
  });
  restart.addEventListener('click', () => { if (api && !motion.matches) { api.restart(); sync(); } });
  motion.addEventListener('change', sync);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      resumeOnVisible = Boolean(api?.isPlaying());
      if (resumeOnVisible) api.pause();
    } else if (resumeOnVisible) {
      resumeOnVisible = false;
      if (!motion.matches) api?.play();
    }
    sync();
  });
});

