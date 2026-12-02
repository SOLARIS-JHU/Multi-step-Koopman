/* Exact opt25 updater from the pinned SOLARIS v13 renderer. */
(svg,t)=>{
const key='opt25',get=n=>svg.querySelector('#'+key+'-'+n),put=(e,o)=>{if(e)Object.entries(o).forEach(([k,v])=>e.setAttribute(k,v))},q=(t%11)/11,u=Math.min(q/.87,1),fade=q<.96?1:(1-q)/.04;
const phase=Math.floor(u*5);for(let k=0;k<3;k++)put(get('prediction'+k),{'stroke-width':phase>=2?1.6:.9});for(let j=1;j<4;j++)put(get('dict-'+j),{opacity:1-.8*Math.max(0,Math.min(1,(u-.25)/.3))});
}
