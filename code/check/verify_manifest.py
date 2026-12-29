"""Compares this folder with MANIFEST.csv; with a second argument also the large files, wherever they lie below that folder (found by size and SHA-256).
python -P check/verify_manifest.py [folder with the large files]"""
import csv, hashlib, os, sys
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = list(csv.DictReader(open(os.path.join(P, 'MANIFEST.csv'), encoding='utf-8'))); bad = 0


def sha(f):
    h = hashlib.sha256()
    with open(f, 'rb') as q:
        for b in iter(lambda: q.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


here = [r for r in R if r['kind'] == 'in this folder']
for r in here:
    f = os.path.join(P, r['path']); s = 'missing' if not os.path.exists(f) else 'other content' if sha(f) != r['sha256'] else ''
    if s: bad += 1; print(s, r['path'])
print(len(here) - bad, 'of', len(here), 'files as listed')
if len(sys.argv) > 1:
    big = {r['sha256']: r for r in R if r['kind'] != 'in this folder' and len(r['sha256']) == 64}; size = {int(r['bytes']) for r in big.values()}; seen = {sha(os.path.join(d, x)) for d, _, fs in os.walk(sys.argv[1]) for x in fs if os.path.getsize(os.path.join(d, x)) in size}
    for h, r in big.items(): print('found  ' if h in seen else 'missing', r['kind'], '|', r['path'])
sys.exit(bad > 0)
