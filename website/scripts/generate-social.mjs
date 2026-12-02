import fs from 'node:fs';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';
const root=path.resolve(fileURLToPath(new URL('..',import.meta.url)));
const sharp=createRequire(import.meta.url)(process.env.SHARP_MODULE || 'sharp');
const abstract=fs.readFileSync(path.join(root,'static/figures/graphical-abstract.svg'),'utf8');
const image=Buffer.from(abstract).toString('base64');
const svg=`<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1200" height="630" viewBox="0 0 1200 630">
<rect width="1200" height="630" fill="#f4f6fa"/><rect width="1200" height="12" fill="#002d72"/>
<text x="56" y="65" fill="#002d72" font-family="Arial,sans-serif" font-size="22" font-weight="bold" letter-spacing="3">SOLARIS · JOHNS HOPKINS · MIT</text>
<text x="56" y="132" fill="#002d72" font-family="Georgia,serif" font-size="45">Multi-Step Koopman Learning for MPC</text>
<text x="56" y="180" fill="#34445c" font-family="Arial,sans-serif" font-size="25">Learn the prediction horizon directly.</text>
<text x="56" y="296" fill="#002d72" font-family="Arial,sans-serif" font-size="24">Convex least squares</text>
<text x="56" y="346" fill="#002d72" font-family="Arial,sans-serif" font-size="24">Dictionary pruning</text>
<text x="56" y="396" fill="#002d72" font-family="Arial,sans-serif" font-size="24">Quadratic-program MPC</text>
<text x="56" y="552" fill="#5b6470" font-family="Arial,sans-serif" font-size="21">arXiv:2601.11901</text>
<image x="420" y="226" width="740" height="382" xlink:href="data:image/svg+xml;base64,${image}"/>
</svg>`;
fs.writeFileSync(path.join(root,'static/og.svg'),svg);
await sharp(Buffer.from(svg)).png().toFile(path.join(root,'static/og.png'));
console.log('Generated social preview: 1200 × 630.');
