"""A rebuilt submission file against the uploaded one: format, SHA-256, rank correlation inside every table.
TT_DATA=<folder of the competition files> python -P check/cmp_final.py <rebuilt csv> <uploaded csv>
`synthetic` over all rows of a table; the G columns over the quarter of the table that the uploaded file ranks most synthetic, because only synthetic rows count for them."""
import hashlib, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')); import common as C
f, g = sys.argv[1:3]; sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest(); a, b = (pd.read_csv(p, dtype={'row_id': str}) for p in (f, g)); T = C.test_ids().reset_index(drop=True); cols = ['synthetic'] + C.GENS
assert (a.row_id == b.row_id).all() and list(a.columns) == list(b.columns) and not a.isna().any().any(), 'rows, columns or missing values'; print('same SHA-256' if sha(f) == sha(g) else f'other SHA-256: {sha(f)[:12]} against {sha(g)[:12]}', '| rows', len(a))
R = []
for t, i in T.groupby('table').indices.items():
    s = b.synthetic.to_numpy()[i]; k = i[s >= np.quantile(s, .75)]; r = {'synthetic': a.synthetic[i].rank().corr(b.synthetic[i].rank())}
    for c in C.GENS: r[c] = a[c][k].rank().corr(b[c][k].rank())
    r['top'] = (a[C.GENS].to_numpy()[k].argmax(1) == b[C.GENS].to_numpy()[k].argmax(1)).mean(); R.append(dict(t=t, **r))
R = pd.DataFrame(R).set_index('t'); print('mean inside tables ', R[cols].mean().round(4).to_dict()); print('lowest table       ', {c: f'{R[c].idxmin()} {R[c].min():.3f}' for c in cols}); print('same name on top: mean %.4f, lowest %s %.3f' % (R.top.mean(), R.top.idxmin(), R.top.min()))
