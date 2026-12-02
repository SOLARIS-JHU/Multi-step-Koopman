import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const root=path.resolve(fileURLToPath(new URL('..',import.meta.url)));
for(const [from,to] of [['graphical-abstract-static.svg','graphical-abstract.svg'],['graphical-abstract-animated.svg','graphical-abstract-animated.svg']]) {
  fs.copyFileSync(path.join(root,'research/abstract-source',from),path.join(root,'static/figures',to));
}
console.log('Copied reproducible graphical abstract into public assets.');
