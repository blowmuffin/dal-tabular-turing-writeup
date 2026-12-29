"""Families of parallel lines: b - al x a takes few repeated values e among real rows. Slopes: most frequent slope among random row pairs (log bins of 4e-5, both signs). For a slope: share of held-out real rows whose e is met by a mining row (tolerance 1.5e-6 x (1 + |al|)), against the same after a permutation of b (mean of 5). Mined on 60 % of the real rows, judged on 40 %. Run: tables=T22,.. """
import os, sys, time, itertools; import numpy as np, common as C
def met(e, E, tol): i = np.searchsorted(E, e); d = np.minimum(np.abs(e - E[np.clip(i, 0, len(E) - 1)]), np.abs(e - E[np.clip(i - 1, 0, len(E) - 1)])); return d <= tol
def slopes(a, b, r, m=150000, top=6):
    i, j = r.integers(0, len(a), (2, m)); da, db = a[i] - a[j], b[i] - b[j]; k = (np.abs(da) > .03) & (np.abs(db) > .03 * 1e-2); s = db[k] / da[k]; s = s[(np.abs(s) > .01) & (np.abs(s) < 100)]
    if len(s) < 1000: return []
    q = np.round(np.log(np.abs(s)) / 4e-5).astype(np.int64) * np.sign(s).astype(np.int64) ; u, c = np.unique(q, return_counts=True); o = []
    for x in u[np.argsort(-c)[:top * 3]]:
        v = np.median(s[np.abs(q - x) <= 1])
        if all(abs(v / w - 1) > 5e-4 for w in o): o.append(v)
        if len(o) == top: break
    return o
def refine(a, b, al, r):  # slope to full precision: least squares inside groups of equal e
    for tol in (4e-5, 8e-6, 3e-6):
        e = b - al * a; o = np.argsort(e); g = np.r_[0, np.cumsum(np.diff(e[o]) > tol * (1 + abs(al)))]; gi = np.empty(len(e), int); gi[o] = g; n = np.bincount(gi); k = n[gi] >= 2
        if k.sum() < 8: return al
        ma, mb = np.bincount(gi, a) / n, np.bincount(gi, b) / n; x, y = (a - ma[gi])[k], (b - mb[gi])[k]; sx = (x * x).sum()
        if sx < 1e-6: return al
        w = np.abs(y - al * x) <= tol * (1 + abs(al)); sx = (x[w] ** 2).sum(); al = (x[w] * y[w]).sum() / sx if sx > 1e-6 else al
    return al
def one(t):
    t0 = time.time(); tr, te, num, cat = C.load(t); X = tr.loc[tr.label == 'real', num].to_numpy(float); r = np.random.default_rng(C.tnum(t)); X = X[r.permutation(len(X))]; n = int(.6 * len(X)); o = []
    for ia, ib in itertools.combinations(range(len(num)), 2):
        ok = np.isfinite(X[:, [ia, ib]]).all(1); f = np.arange(len(X)) < n; a, b = X[ok & f, ia], X[ok & f, ib]; ah, bh = X[ok & ~f, ia], X[ok & ~f, ib]
        if min(len(np.unique(a)), len(np.unique(b))) < 15 or len(ah) < 60: continue
        for al in slopes(a, b, r):
            al = refine(a, b, al, r); tol = 1.5e-6 * (1 + abs(al)); E = np.sort(b - al * a); h = met(bh - al * ah, E, tol); same = met(ah, np.sort(a), 1e-7) & met(bh, np.sort(b), 1e-7); nl = np.mean([met(bh[p := r.permutation(len(bh))] - al * ah, E, tol).mean() for _ in range(5)]); o.append((num[ia], num[ib], round(al, 5), round(h.mean(), 3), round(nl, 3), len(np.unique(np.round(E[met(E, np.sort(bh - al * ah), tol)], 5)))))
    o.sort(key=lambda x: -(x[3] - x[4])); return t, o, time.time() - t0
if __name__ == '__main__':
    for t in dict(a.split('=') for a in sys.argv[1:])['tables'].split(','):
        t, o, s = one(t); q = [x for x in o if x[3] - x[4] >= .05 and x[3] >= 2 * x[4]]; print(f'{t} {s:.0f} s: {len(q)} families' + ''.join('\n   ' + ' '.join(map(str, x)) for x in (q[:5] or o[:1])), flush=True)
