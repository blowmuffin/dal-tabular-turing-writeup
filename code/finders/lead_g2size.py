"""Lead's own check of the engineer's rule: G2 = two real rows glued together, how many columns come from the second one?
Labeled G2 rows only. Score of a split = sum over column pairs INSIDE a block of the pair's log lift (from the real training rows, 5 bins, shrunk); best split of every size by swaps from many starts.
Beside it: the same search on own rows glued at a known size, to see that the ruler finds the size at 50 rows."""
import os, sys; sys.path.insert(0, 'src'); import numpy as np, pandas as pd, common as C
def codes(R, X, num, cat):
    A, B = [], []
    for c in num: q = np.unique(np.quantile(R[c], [.2, .4, .6, .8])); A.append(np.searchsorted(q, R[c])); B.append(np.searchsorted(q, X[c]))
    for c in cat: v = R[c].astype(str).value_counts().index[:7]; m = {k: i for i, k in enumerate(v)}; A.append(R[c].astype(str).map(m).fillna(7).astype(int).values); B.append(X[c].astype(str).map(m).fillna(7).astype(int).values)
    return np.array(A).T, np.array(B).T
def lifts(A, B):
    d = A.shape[1]; S = np.zeros((d, d)); n = len(A)
    for i in range(d):
        for j in range(i):
            T = np.zeros((8, 8)); np.add.at(T, (A[:, i], A[:, j]), 1); e = np.outer(T.sum(1), T.sum(0)) / n; L = np.log((T + 3 * e / max(1, e.max()) + .5) / (e + 3 * e / max(1, e.max()) + .5)); S[i, j] = S[j, i] = L[B[:, i], B[:, j]].sum()
    return S
def best(S, k, rng, starts=60):
    d = len(S); top = -1e9
    for _ in range(starts):
        s = -np.ones(d); s[rng.permutation(d)[:k]] = 1; f = lambda s: (S * (np.outer(s, s) > 0)).sum() / 2; v = f(s)
        while True:
            g = S @ s; a, b = np.flatnonzero(s > 0), np.flatnonzero(s < 0); D = -g[a][:, None] + g[b][None] - 2 * S[np.ix_(a, b)]; i, j = np.unravel_index(D.argmax(), D.shape)
            if D[i, j] <= 1e-9: break
            s[a[i]], s[b[j]] = -1, 1
        top = max(top, f(s))
    return top
rng = np.random.default_rng(0)
for t in ['T05', 'T06', 'T22', 'T29']:
    tr, te, num, cat = C.load(t); R = tr[tr.label == 'real']; X = tr[tr.label == 'G2']; d = len(num) + len(cat); A, B = codes(R, X, num, cat); S = lifts(A, B); K = range(1, d // 2 + 1); v = np.array([best(S, k, rng) for k in K]); r4 = int(np.floor(.4 * d + .5)); print(t, 'columns', d, 'rule .4 ->', r4, '| best size', K[v.argmax()], '| loss by size', {k: round(float(v.max() - x), 1) for k, x in zip(K, v) if abs(k - r4) <= 3}, flush=True)
    hit = []
    for true in (r4 - 1, r4, r4 + 1):
        for _ in range(6):
            if not 0 < true <= d // 2: continue
            m = np.zeros(d, bool); m[rng.permutation(d)[:true]] = True; G = np.where(m, A[rng.integers(len(A), size=50)], A[rng.integers(len(A), size=50)]); Sg = lifts(A, G); w = np.array([best(Sg, k, rng, 15) for k in K]); hit.append((true, K[w.argmax()]))
    print('   own rows, true size -> found', {a: [b for x, b in hit if x == a] for a in sorted({x for x, _ in hit})}, flush=True)
