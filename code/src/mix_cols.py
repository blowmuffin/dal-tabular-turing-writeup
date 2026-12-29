"""Take the file `base` and replace the generator columns `cols` by the mean over the files `files` (as src/bag.py does for G columns).
Run: .venv/Scripts/python.exe -P src/mix_cols.py base=<csv> files=<csv,csv,...> cols=G1,G2,... name=<out>"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, common as C
kw = dict(a.split('=') for a in sys.argv[1:]); cols = kw['cols'].split(',')
out = pd.read_csv(os.path.join(C.SUBS, kw['base']), dtype={'row_id': str})
S = [pd.read_csv(os.path.join(C.SUBS, f), dtype={'row_id': str}).set_index('row_id') for f in kw['files'].split(',')]
for g in cols:
    out[g] = sum(s[g].reindex(out.row_id).to_numpy() for s in S) / len(S)
path, sha = C.write_submission(out, kw['name']); print(f'wrote {path}\nsha256 {sha}')
