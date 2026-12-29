"""A249: exact pair structure of numeric columns. A relation = (ia, ib, slope): the value e = b - al x a, met when a reference row has the same e to the last decimal; slope nan = the exact pair (a, b) itself. mine() picks relations on a reference of real rows (60 / 40 split: sup = share of held-out real rows met, nl = the same after b is permuted); feats() scores rows against a reference that does not hold them."""
import sys, itertools; import numpy as np
from d14_family import slopes, refine
def cnt(e, E, tol): return np.searchsorted(E, e + tol, 'right') - np.searchsorted(E, e - tol, 'left')
def key(a, b, al):  # exact pair: one number per pair of 6-decimal values, tolerance below 1
    return (np.round(a * 1e6) * 1000003. + np.round(b * 1e6) * 7919., .4) if np.isnan(al) else (b - al * a, 1.5e-6 * (1 + abs(al)))
def ent(p, q): p, q = np.clip(p, 1e-3, 1 - 1e-3), np.clip(q, 1e-3, 1 - 1e-3); return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
def mine(X, r, per=2, gap=.08, nn=None):  # nn: number of numeric columns; the ones after it are category codes, used only as exact pairs with a numeric column
    X = X[r.permutation(len(X))]; n = int(.6 * len(X)); out = []
    for ia, ib in itertools.combinations(range(X.shape[1]), 2):
        if nn is not None and ia >= nn: continue
        ok = np.isfinite(X[:, [ia, ib]]).all(1); f = np.arange(len(X)) < n; a, b, ah, bh = X[ok & f, ia], X[ok & f, ib], X[ok & ~f, ia], X[ok & ~f, ib]
        cc = nn is not None and ib >= nn
        if min(len(np.unique(a)), 99 if cc else len(np.unique(b))) < 12 or len(ah) < 60: continue
        c = []
        for al in [np.nan] + [refine(a, b, s, r) for s in ([] if cc else slopes(a, b, r, 80000, 4))]:
            E, tol = key(a, b, al); E = np.sort(E); h = cnt(key(ah, bh, al)[0], E, tol) > 0; nl = np.mean([(cnt(key(ah, bh[r.permutation(len(bh))], al)[0], E, tol) > 0).mean() for _ in range(4)]); s = h.mean()
            if s - nl >= gap and s >= 1.6 * nl: c.append((ent(s, nl), ia, ib, al, s, nl, h))
        c.sort(key=lambda x: -x[0]); keep = []
        for x in c:  # a further relation of the pair must tell something new: few rows met by exactly the same rule
            if len(keep) < per and all((x[6] != y[6]).mean() > .05 for y in keep): keep.append(x)
        out += [x[:6] for x in keep]
    return sorted(out, key=lambda x: -x[0])
def feats(X, ref, R, r, K=10):  # sums: n met, llr, miss; then the log lift of the K strongest relations
    m = np.zeros((len(X), 3)); T = np.zeros((len(X), K))
    for j, (_, ia, ib, al, s, nl) in enumerate(R[:40]):
        ok = np.isfinite(ref[:, [ia, ib]]).all(1); a, b = ref[ok, ia], ref[ok, ib]; E, tol = key(a, b, al); E = np.sort(E); fin = np.isfinite(X[:, [ia, ib]]).all(1); e = np.where(fin, key(np.nan_to_num(X[:, ia]), np.nan_to_num(X[:, ib]), al)[0], 1e30); c = cnt(e, E, tol); c0 = np.mean([cnt(e, np.sort(key(a, b[r.permutation(len(b))], al)[0]), tol) for _ in range(4)], 0); h = c > 0
        m[:, 0] += h; m[:, 1] += np.where(fin, np.where(h, np.log((s + .01) / (nl + .01)), np.log((1 - s + .01) / (1 - nl + .01))), 0); m[:, 2] += np.where(fin & ~h, -np.log(1 - s + .01), 0)
        if j < K: T[:, j] = np.where(fin, np.log((c + .5) / (c0 + .5)), 0)
    return np.column_stack([m, T])
