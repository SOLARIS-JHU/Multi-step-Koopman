/**
 * Wrap the unchanged SOLARIS v13 SVG and exact opt25 updater.
 * Inputs are the original files saved beside this script.
 * Preserve scientific geometry; add sampling markers on existing trajectories.
 */
import { readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { createHash } from 'node:crypto';

const here = dirname(fileURLToPath(import.meta.url));
const svg = await readFile(join(here, 'graphical-abstract-static.svg'), 'utf8');
const source = await readFile(join(here, 'paper-abstracts-v13.js'), 'utf8');
const sha256 = value => createHash('sha256').update(value).digest('hex');
if (sha256(svg) !== '903cd6703e42450e95a44f13fd6055a1d490e2ccae24db964c6f439e47d06d8f')
  throw new Error('Original SVG checksum differs; review the pinned source before updating.');
if (sha256(source) !== '0ebc68d020f061708cd6f66ca51dd781da64c88ad08325b1c2f946ac009167d0')
  throw new Error('Original renderer checksum differs; review the pinned source before updating.');
const marker = '"opt25":';
const start = source.indexOf(marker) + marker.length;
const end = source.indexOf('\n"math-ipm":', start);
if (start < marker.length || end < start) throw new Error('Original updater markers not found.');
const updater = source.slice(start, end).trim().replace(/,$/, '');
await writeFile(join(here, 'koopman-updater.js'), '/* Exact opt25 updater from the pinned SOLARIS v13 renderer. */\n' + updater + '\n');
// Trace the existing illustrative trajectories; do not invent experiment data.
const trajectories = [...svg.matchAll(/<path d="(M43\.[^"]+)"/g)].map(match => match[1]);
if (trajectories.length !== 3) throw new Error('Expected three source trajectory paths.');
const markers = '<g id="opt25-sampling-markers" aria-hidden="true">' + trajectories.map((d, i) =>
  '<circle id="opt25-sample-' + i + '" r="3.6" fill="' + (i === 1 ? '#148F87' : '#286F9C') +
  '" stroke="#ffffff" stroke-width="1.2"><animateMotion dur="6s" repeatCount="indefinite" path="' + d +
  '"/></circle>').join('') + '</g>';
const controller = `
(() => {
  'use strict';
  const svg = document.documentElement;
  const originalRender = ${updater};
  // Drive native SVG motion with the same controllable clock as the source updater.
  svg.pauseAnimations();
  const render = (element, time) => {
    originalRender(element, time);
    element.setCurrentTime(time);
  };
  const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
  let seconds = 2, running = false, frameId = 0, previous = null;
  function announce() {
    window.dispatchEvent(new CustomEvent('solaris-animation-state', {
      detail: {playing: running, reducedMotion: motion.matches, seconds}
    }));
  }
  function frame(timestamp) {
    if (!running) return;
    if (document.hidden) previous = null;
    else {
      if (previous !== null) seconds += Math.min(0.1, Math.max(0, (timestamp - previous) / 1000));
      previous = timestamp;
      render(svg, seconds);
    }
    frameId = requestAnimationFrame(frame);
  }
  function play() {
    if (motion.matches || running) return;
    running = true; previous = null;
    frameId = requestAnimationFrame(frame); announce();
  }
  function pause() {
    running = false; previous = null;
    cancelAnimationFrame(frameId); announce();
  }
  function restart() {
    seconds = 0; previous = null; render(svg, seconds);
    if (!motion.matches) play();
    announce();
  }
  motion.addEventListener('change', () => {if (motion.matches) pause(); announce();});
  window.SolarisKoopmanAbstract = Object.freeze({
    play, pause, restart,
    isPlaying: () => running,
    reducedMotion: () => motion.matches,
    currentTime: () => seconds
  });
  render(svg, seconds);
  if (!motion.matches) play();
})();
`;
if (controller.includes(']]>')) throw new Error('Unexpected CDATA terminator.');
const animated = svg.replace(/<\/svg>\s*$/, markers + '<script><![CDATA[' + controller + ']]></script></svg>');
await writeFile(join(here, 'graphical-abstract-animated.svg'), animated);
console.log('Created animated SVG with original geometry/updater and visible trajectory sampling.');
