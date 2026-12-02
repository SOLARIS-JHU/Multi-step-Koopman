"""Rasterize unchanged arXiv-v1 figure PDFs; no chart reconstruction.

Requires Python 3 and Poppler's pdftoppm on PATH, or --pdftoppm PATH.
Usage: python render-figures.py --dpi 440 --pdftoppm /path/to/pdftoppm
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--dpi', type=int, default=440)
parser.add_argument('--pdftoppm', default=shutil.which('pdftoppm'))
parser.add_argument('--source', type=Path, default=Path(__file__).parent / 'source' / 'Figures')
parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'figures')
args = parser.parse_args()
if not args.pdftoppm:
    parser.error('Install Poppler or pass --pdftoppm.')
args.output.mkdir(parents=True, exist_ok=True)
manifest = []
for source in sorted(args.source.glob('*.pdf')):
    target = args.output / source.stem
    subprocess.run([args.pdftoppm, '-png', '-singlefile', '-r', str(args.dpi), str(source), str(target)], check=True)
    png = target.with_suffix('.png')
    data = png.read_bytes()
    # PNG IHDR width/height are the first two 4-byte integers after its type.
    width = int.from_bytes(data[16:20], 'big')
    height = int.from_bytes(data[20:24], 'big')
    manifest.append({'source': source.name, 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                     'output': png.name, 'png_sha256': hashlib.sha256(data).hexdigest(),
                     'width': width, 'height': height, 'dpi': args.dpi})
(args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
print(json.dumps(manifest, indent=2))
