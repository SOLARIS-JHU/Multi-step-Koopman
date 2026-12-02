/** Structural and playback checks; does not substitute for browser QA. */
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import vm from 'node:vm';
const here = dirname(fileURLToPath(import.meta.url));
const original = await readFile(join(here, 'graphical-abstract-static.svg'), 'utf8');
const animated = await readFile(join(here, 'graphical-abstract-animated.svg'), 'utf8');
const originalIds = [...original.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]);
assert.equal(new Set(originalIds).size, originalIds.length, 'SVG IDs must be unique');
const references = [...original.matchAll(/(?:href="#|url\(#)([^"\)]+)/g)].map(m => m[1]);
for (const reference of references) assert(originalIds.includes(reference), 'Unresolved SVG reference: ' + reference);
const controller = animated.match(/<script><!\[CDATA\[([\s\S]*?)\]\]><\/script>/)?.[1];
assert(controller, 'Standalone controller must exist');
assert.equal(animated.replace(/<g id="opt25-sampling-markers"[\s\S]*?<\/g>/, '').replace(/<script><!\[CDATA\[[\s\S]*?\]\]><\/script>/, ''), original, 'Original geometry must remain byte-for-byte unchanged');

function createPlayer(reducedMotion = false) {
  const attributes = new Map(originalIds.map(id => [id, {}]));
  const nodes = new Map(originalIds.map(id => [id, {setAttribute: (key, value) => {
    assert(Number.isFinite(Number(value)), 'Updater must write finite attributes');
    attributes.get(id)[key] = value;
  }}]));
  const frames = new Map();
  let frameId = 0, changeListener;
  const events = [];
  const media = {matches: reducedMotion, addEventListener: (_, callback) => changeListener = callback};
  const context = {
    document: {hidden: false, documentElement: {querySelector: selector => nodes.get(selector.slice(1)), pauseAnimations() {}, setCurrentTime(seconds) {assert(Number.isFinite(seconds));}}},
    window: {matchMedia: () => media, dispatchEvent: event => events.push(event)},
    CustomEvent: class {constructor(type, options) {this.type = type; this.detail = options.detail;}},
    requestAnimationFrame: callback => {frames.set(++frameId, callback); return frameId;},
    cancelAnimationFrame: id => frames.delete(id)
  };
  vm.runInNewContext(controller, context);
  return {
    api: context.window.SolarisKoopmanAbstract, attributes, events, media,
    tick(timestamp) {const queue = [...frames.values()]; frames.clear(); queue.forEach(callback => callback(timestamp));},
    reduce(value) {media.matches = value; changeListener();}
  };
}
const player = createPlayer();
assert(player.api.isPlaying());
const initial = JSON.stringify([...player.attributes]);
for (let i = 0; i < 80; ++i) player.tick(i * 100);
assert.notEqual(JSON.stringify([...player.attributes]), initial, 'Dictionary and prediction emphasis must animate');
player.api.pause();
assert(!player.api.isPlaying());
const pausedAt = player.api.currentTime();
player.tick(9000);
assert.equal(player.api.currentTime(), pausedAt);
player.api.restart();
assert.equal(player.api.currentTime(), 0);
assert(player.api.isPlaying());
player.reduce(true);
assert(!player.api.isPlaying());
player.api.play();
assert(!player.api.isPlaying());
player.api.restart();
assert(!player.api.isPlaying());
const reduced = createPlayer(true);
assert(!reduced.api.isPlaying());
assert(reduced.api.reducedMotion());
assert.equal(reduced.api.currentTime(), 2);
console.log(JSON.stringify({ids: originalIds.length, references: references.length, geometry: 'original artwork preserved; sampling markers added', playback: 'pass', reducedMotion: 'pass'}, null, 2));
