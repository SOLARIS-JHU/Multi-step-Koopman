import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const root=path.resolve(fileURLToPath(new URL('..',import.meta.url)));
const out=path.join(root,'_site');
if(path.dirname(out)!==root||path.basename(out)!=='_site')throw new Error('Unsafe output directory');
fs.rmSync(out,{recursive:true,force:true});
fs.mkdirSync(out);
for(const name of ['index.html','style.css','main.js','citation.bib','robots.txt','sitemap.xml','.nojekyll','LICENSE','NOTICE','static']){
  fs.cpSync(path.join(root,name),path.join(out,name),{recursive:true});
}
console.log('Built clean GitHub Pages artifact in _site.');

