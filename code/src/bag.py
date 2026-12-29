"""Average submission files of the same method built with different seeds (IDEAS A46).
`synthetic` = mean of within-table percentile ranks; G columns = mean probability.
Run: .venv/Scripts/python.exe -P src/bag.py name=<out> files=a.csv,b.csv,c.csv   (names inside subs/)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import common as C

if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[1:])
    ids = C.test_ids(); ids['row_id'] = ids.row_id.astype(str)
    subs = [ids.merge(pd.read_csv(os.path.join(C.SUBS, f), dtype={'row_id': str}), on='row_id', validate='1:1') for f in kw['files'].split(',')]
    out = pd.DataFrame({'row_id': ids.row_id})
    out['synthetic'] = np.mean([s.groupby('table').synthetic.rank(pct=True).to_numpy() for s in subs], axis=0)
    for g in C.GENS:
        out[g] = np.mean([s[g].to_numpy() for s in subs], axis=0)
    path, sha = C.write_submission(out, kw['name'])
    print(f'wrote {path}\nsha256 {sha}')
