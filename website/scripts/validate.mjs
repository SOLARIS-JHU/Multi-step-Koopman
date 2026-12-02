import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';
const root=path.resolve(fileURLToPath(new URL('..',import.meta.url)));
const read=p=>fs.readFileSync(path.join(root,p),'utf8');
const html=read('index.html'),body=html.replace(/<script\b[\s\S]*?<\/script>/gi,'');
const errors=[],check=(v,m)=>{if(!v)errors.push(m);};
const walk=d=>fs.readdirSync(d,{withFileTypes:true}).flatMap(e=>e.isDirectory()?walk(path.join(d,e.name)):[path.join(d,e.name)]);
function reference(file,url){
  if(/^(https?:|mailto:|data:|#|\/\/)/.test(url))return;
  const target=path.resolve(path.dirname(file),decodeURIComponent(url.split(/[?#]/)[0]));
  check(target.startsWith(root+path.sep)&&fs.existsSync(target),'Missing or escaping reference: '+url);
}
for(const m of html.matchAll(/\b(?:href|src|data)="([^"]+)"/g))reference(path.join(root,'index.html'),m[1]);
const ids=[...body.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);
check(new Set(ids).size===ids.length,'Duplicate HTML IDs');
for(const m of body.matchAll(/href="#([^"]+)"/g))check(ids.includes(m[1]),'Missing anchor '+m[1]);
for(const m of body.matchAll(/<img\b[^>]*>/g))check(/\balt="[^"]*"/.test(m[0]),'Missing image alternative');
for(const m of body.matchAll(/<button\b[^>]*>/g))check(/type="button"/.test(m[0]),'Missing button type');
check((html.match(/name="citation_author"/g)||[]).length===5,'Wrong citation author count');
const structured=JSON.parse(html.match(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/)[1]);
check(structured.author.length===5,'Wrong JSON-LD author count');
check(structured.url==='https://solaris-jhu.github.io/Multi-step-Koopman/','Wrong canonical URL');
check(structured.identifier==='arXiv:2601.11901v1','Wrong primary version');
check(body.match(/<code id="bibtex">([\s\S]*?)<\/code>/)[1].trim()===read('citation.bib').trim(),'BibTeX mismatch');
check(!/TODO|PLACEHOLDER|\[PAPER\]|\[CODE URL\]|3,650|3\.33%|936×/.test(body),'Placeholder or unrelated experimental result');
const katex=createRequire(import.meta.url)(path.join(root,'static/vendor/katex/katex.min.js'));
let mathCount=0;
for(const m of body.matchAll(/\$\$([\s\S]*?)\$\$|\\\(([\s\S]*?)\\\)/g)){
  try{katex.renderToString((m[1]??m[2]).replaceAll('&amp;','&'),{throwOnError:true,displayMode:!!m[1]});mathCount++;}
  catch(e){errors.push(e.message);}
}
let svgCount=0;
for(const file of walk(path.join(root,'static'))){
  if(file.endsWith('.css'))for(const m of fs.readFileSync(file,'utf8').matchAll(/url\(["']?([^"')]+)["']?\)/g))reference(file,m[1]);
  if(!file.endsWith('.svg'))continue;
  svgCount++;
  const svg=fs.readFileSync(file,'utf8'),svgIds=[...svg.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);
  check(new Set(svgIds).size===svgIds.length,'Duplicate SVG IDs: '+file);
  for(const m of svg.matchAll(/(?:href="#|url\(#)([^")]+)/g))check(svgIds.includes(m[1]),'Unresolved SVG reference '+m[1]);
  const scripts=[...svg.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)];
  if(scripts.length)check(file.endsWith('graphical-abstract-animated.svg')&&scripts.length===1,'Unexpected active SVG');
}
const svg=read('static/figures/graphical-abstract-animated.svg');
const script=svg.match(/<script><!\[CDATA\[([\s\S]*?)\]\]><\/script>/)[1];
new vm.Script(script);
function runAnimation(reduced=false){
  const writes=new Map(),handlers={},frames=new Map(),motionHandlers=[];
  let nextFrame=0;
  const motion={matches:reduced,addEventListener:(type,fn)=>motionHandlers.push(fn)};
  const svgNode={pauseAnimations(){},setCurrentTime(seconds){check(Number.isFinite(seconds),'Invalid SVG timeline');},querySelector(selector){
    check(svg.includes('id="'+selector.slice(1)+'"'),'Missing animation target '+selector);
    return {setAttribute(key,value){check(!/NaN|Infinity|undefined/.test(String(value)),'Nonfinite SVG update');writes.set(selector+':'+key,String(value));},
      getTotalLength:()=>120,getPointAtLength:d=>({x:d,y:d/2})};
  }};
  const context={document:{documentElement:svgNode,hidden:false},window:{
    matchMedia:()=>motion,
    addEventListener:(type,fn)=>{(handlers[type]??=[]).push(fn);},
    dispatchEvent:e=>{for(const fn of handlers[e.type]||[])fn(e);}
  },CustomEvent:class{constructor(type,options){this.type=type;this.detail=options.detail;}},
  requestAnimationFrame:fn=>{frames.set(++nextFrame,fn);return nextFrame;},
  cancelAnimationFrame:id=>frames.delete(id)};
  vm.runInNewContext(script,context);
  return {api:context.window.SolarisKoopmanAbstract,writes,frames,motion,motionHandlers,context};
}
const a=runAnimation();
check(a.api.isPlaying(),'Animation did not start');
const before=JSON.stringify([...a.writes]);
for(let t=0;t<=12000;t+=100){const pair=[...a.frames][0];if(pair){a.frames.delete(pair[0]);pair[1](t);}}
check(before!==JSON.stringify([...a.writes]),'Animation did not update');
a.api.pause();check(!a.api.isPlaying()&&a.frames.size===0,'Pause did not stop animation');
a.api.restart();check(a.api.isPlaying()&&a.api.currentTime()===0,'Restart failed');
a.motion.matches=true;for(const fn of a.motionHandlers)fn();
check(!a.api.isPlaying(),'Reduced-motion change did not pause');
a.api.play();check(!a.api.isPlaying(),'Reduced-motion preference ignored');
const reduced=runAnimation(true);check(!reduced.api.isPlaying()&&reduced.frames.size===0,'Reduced-motion initial autoplay');
const handlers={},elements={};
for(const id of ['copy-bibtex','bibtex','copy-status','abstract-animation','toggle-animation','restart-animation']){
  elements[id]={textContent:id==='bibtex'?read('citation.bib'):'',disabled:true,events:{},addEventListener(t,f){this.events[t]=f;},setAttribute(k,v){this[k]=v;}};
}
elements['abstract-animation'].contentWindow=reduced.context.window;
const mainContext={document:{body:{},hidden:false,addEventListener:(t,f)=>{handlers[t]=f;},getElementById:id=>elements[id]},
window:{matchMedia:()=>reduced.motion},navigator:{clipboard:{writeText:async t=>{mainContext.copied=t;}}},renderMathInElement:()=>{}};
vm.runInNewContext(read('main.js'),mainContext);
handlers.DOMContentLoaded();
check(elements['toggle-animation'].disabled,'Reduced-motion parent button not disabled');
check(elements['toggle-animation'].textContent==='Reduced motion enabled','Wrong reduced-motion label');
await elements['copy-bibtex'].events.click();
check(mainContext.copied===read('citation.bib'),'Clipboard content mismatch');
check(elements['copy-status'].textContent==='Citation copied.','Clipboard status missing');
// A background tab must resume only if playback was active before hiding.
reduced.motion.matches=false;
elements['toggle-animation'].events.click();
check(reduced.api.isPlaying(),'Manual play failed');
mainContext.document.hidden=true; handlers.visibilitychange();
check(!reduced.api.isPlaying(),'Background tab did not pause');
mainContext.document.hidden=false; handlers.visibilitychange();
check(reduced.api.isPlaying(),'Returning to tab did not resume prior playback');
elements['toggle-animation'].events.click();
mainContext.document.hidden=true; handlers.visibilitychange();
mainContext.document.hidden=false; handlers.visibilitychange();
check(!reduced.api.isPlaying(),'Explicit user pause was not preserved');

const png=fs.readFileSync(path.join(root,'static/og.png'));
check(png.readUInt32BE(16)===1200&&png.readUInt32BE(20)===630,'Social preview dimensions');
const css=read('style.css');
for(const marker of ['@media(max-width:900px)','@media(max-width:600px)','prefers-reduced-motion',':focus-visible','overflow-x:auto'])check(css.includes(marker),'Missing responsive/accessibility rule '+marker);
if(errors.length){console.error(errors.join('\n'));process.exit(1);}
console.log('PASS: local references, anchors, 5-author metadata, BibTeX, '+mathCount+' equations, '+svgCount+' SVGs, animation playback/reduced motion, clipboard, social preview, and responsive/accessibility rules.');
console.log('Browser layout and keyboard inspection still require a supported browser.');

