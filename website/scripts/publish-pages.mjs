import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';

const website = path.resolve(fileURLToPath(new URL('..', import.meta.url)));
const root = path.dirname(website);
const output = path.join(website, '_site');
const repository = 'SOLARIS-JHU/Multi-step-Koopman';
const base = 'https://solaris-jhu.github.io/Multi-step-Koopman/';
if (process.env.GITHUB_REPOSITORY !== repository || process.env.GITHUB_REF !== 'refs/heads/main') {
  throw new Error('Publishing is restricted to this repository and its main branch.');
}
for (const file of ['index.html', '.nojekyll', 'static/figures/graphical-abstract-animated.svg']) {
  if (!fs.existsSync(path.join(output, file))) throw new Error('Incomplete website artifact: ' + file);
}
const git = (args, options = {}) => execFileSync('git', args, {cwd: root, encoding: 'utf8', ...options}).trim();
git(['fetch', '--depth=1', 'origin', 'gh-pages']);
const parent = git(['rev-parse', 'FETCH_HEAD']);
const gitDirectory = git(['rev-parse', '--absolute-git-dir']);
const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'koopman-pages-'));
const indexFile = path.join(temp, 'index');
const environment = {...process.env, GIT_DIR: gitDirectory, GIT_WORK_TREE: output, GIT_INDEX_FILE: indexFile,
  GIT_AUTHOR_NAME: 'github-actions[bot]', GIT_AUTHOR_EMAIL: '41898282+github-actions[bot]@users.noreply.github.com',
  GIT_COMMITTER_NAME: 'github-actions[bot]', GIT_COMMITTER_EMAIL: '41898282+github-actions[bot]@users.noreply.github.com'};
let revision = parent;
try {
  git(['read-tree', '--empty'], {env: environment});
  git(['add', '--all'], {cwd: output, env: environment});
  const tree = git(['write-tree'], {env: environment});
  if (tree !== git(['rev-parse', parent + '^{tree}'])) {
    revision = git(['commit-tree', tree, '-p', parent], {env: environment,
      input: 'Publish website from ' + process.env.GITHUB_SHA + '\n'});
    git(['push', 'origin', revision + ':refs/heads/gh-pages']);
  }
} finally {
  for (const name of ['index', 'index.lock']) {
    const target = path.join(temp, name);
    if (fs.existsSync(target)) fs.unlinkSync(target);
  }
  fs.rmdirSync(temp);
}
const api = async (endpoint, method = 'GET') => {
  const response = await fetch('https://api.github.com/repos/' + repository + endpoint, {
    method, headers: {Accept: 'application/vnd.github+json', Authorization: 'Bearer ' + process.env.GH_TOKEN,
      'X-GitHub-Api-Version': '2022-11-28'}, signal: AbortSignal.timeout(30000)
  });
  if (!response.ok) throw new Error('GitHub Pages API ' + response.status + ': ' + await response.text());
  return response.json();
};
const settings = await api('/pages');
if (settings.source?.branch !== 'gh-pages' || settings.source?.path !== '/') {
  throw new Error('Pages must publish the gh-pages branch at /(root).');
}
await api('/pages/builds', 'POST');
let built = false;
let lastBuildStatus;
for (let attempt = 0; attempt < 30; attempt++) {
  const status = await api('/pages/builds/latest');
  lastBuildStatus = status;
  if (status.commit === revision && status.status === 'built') { built = true; break; }
  // A branch push and explicit build request can supersede one another.
  // GitHub may briefly report the cancelled build as errored for this same
  // revision while its replacement is queued or running. Keep polling.
  await new Promise(resolve => setTimeout(resolve, 10000));
}
if (!built) throw new Error('Pages did not publish the requested revision: ' + JSON.stringify(lastBuildStatus));
const files = ['index.html', 'style.css', 'main.js', 'citation.bib', 'static/og.png',
  'static/figures/graphical-abstract-animated.svg', 'static/figures/duffing_closedloop.png',
  'static/vendor/katex/katex.min.js'];
for (const file of files) {
  const expected = fs.readFileSync(path.join(output, file));
  let matched = false;
  for (let attempt = 0; attempt < 12; attempt++) {
    const response = await fetch(base + file + '?revision=' + revision, {signal: AbortSignal.timeout(30000)});
    if (response.ok && Buffer.from(await response.arrayBuffer()).equals(expected)) { matched = true; break; }
    await new Promise(resolve => setTimeout(resolve, 5000));
  }
  if (!matched) throw new Error('Live file does not match the deployed artifact: ' + file);
}
console.log('Published and verified:', base, 'revision', revision);
