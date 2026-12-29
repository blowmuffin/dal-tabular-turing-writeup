"""G2's column split (IDEAS A121; idea I1 of research_notes/dp5). G2 rows look like a real sub-row on one block of columns and an independent real sub-row on the rest, with the same two blocks for the whole table.
find(t): recovers the blocks from the UNLABELED test file: pairs of columns with strong dependence are edges; an edge of a row is broken if its log lift is negative and below the 2nd percentile on the real rows. Over two-block
splits we maximise the number of test rows with no broken edge inside a block and at least two across, minus the number expected from held-out real rows, minus 0.5 per cut bridge. No label enters.
score(...): mean misfit over the cross edges minus mean misfit over the edges inside the blocks. Seeded; competition files only."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C


def codes(R, X, num, cat, nb=8, atom=.05):
    """R (reference) defines the levels; -> list of integer codes for R and X, number of levels per column"""
    a, b, K = [], [], []
    for c in num + cat:
        r, x = (R[c].to_numpy(float), X[c].to_numpy(float)) if c in num else (R[c].cat.codes.to_numpy(float), X[c].cat.codes.to_numpy(float))
        v, n = np.unique(r, return_counts=True); at = v[n >= atom * len(r)] if c in num else v; rest = r[~np.isin(r, at)]; q = np.unique(np.quantile(rest, np.linspace(0, 1, nb + 1)[1:-1])) if len(rest) >= 5 * nb else np.array([])
        def f(z): i = np.searchsorted(at, z); i = np.minimum(i, max(len(at) - 1, 0)); hit = at[i] == z if len(at) else np.zeros(len(z), bool); return np.where(hit, i, len(at) + np.searchsorted(q, z, 'right'))
        a.append(f(r)); b.append(f(x)); K.append(len(at) + len(q) + 1)
    return a, b, K


def edges(F, X, num, cat, mi_min=.15, most=80):
    """strong pairs on F and the log lift of every row of F and X on them"""
    a, b, K = codes(F, X, num, cat); d, N, out = len(K), len(F), []
    for i in range(d):
        for j in range(i + 1, d):
            n = np.zeros((K[i], K[j])); np.add.at(n, (a[i], a[j]), 1); pi, pj = (n.sum(1) + .5) / (N + .5 * K[i]), (n.sum(0) + .5) / (N + .5 * K[j]); ind = np.outer(pi, pj); L = np.log((n + 20 * ind) / (N + 20) / ind); mi = float((n / N * L).sum())
            if mi >= mi_min: out.append((mi, i, j, L[a[i], a[j]], L[b[i], b[j]]))
    out = sorted(out, key=lambda e: -e[0])[:most]
    if not out: return None
    return dict(mi=np.array([e[0] for e in out]), i=np.array([e[1] for e in out]), j=np.array([e[2] for e in out]), LF=np.column_stack([e[3] for e in out]), LX=np.column_stack([e[4] for e in out]), d=d)


def search(E, BT, BH, seed=0, starts=50):
    """-> (best J, block of each column) over two-block splits by hill climbing on single columns and connected components of the edge graph"""
    d, i, j = E['d'], E['i'], E['j']; rng = np.random.default_rng(seed); r = len(BT) / max(len(BH), 1); BT, BH = BT.astype(np.float32), BH.astype(np.float32); used = np.unique(np.r_[i, j])
    def comp(skip=-1):
        p = np.arange(d)
        for k in range(len(i)):
            if k != skip: p[p == p[j[k]]] = p[i[k]]
        return p
    base = comp(); n0 = len(np.unique(base[used])); bridge = np.array([len(np.unique(comp(k)[used])) > n0 for k in range(len(i))])
    def J(S):  # S: candidates x d
        X = (S[:, i] != S[:, j]).astype(np.float32).T; f = lambda B: ((B @ (1 - X) < .5) & (B @ X > 1.5)).sum(0); return f(BT) - r * f(BH) - .5 * (X * bridge[:, None]).sum(0)
    # strong neighbourhoods as extra moves: a column with its strongest partner
    best = (-1e9, None); allr = []
    moves = [np.array([c]) for c in used] + [np.array([i[k], j[k]]) for k in range(len(i))]
    for _ in range(starts):
        s = rng.integers(0, 2, d); v = J(s[None])[0]
        while True:
            S = np.repeat(s[None], len(moves), 0)
            for k, m in enumerate(moves): S[k, m] ^= 1
            q = J(S); k = int(q.argmax())
            if q[k] <= v + 1e-6: break
            s, v = S[k], q[k]
        allr.append((float(v), tuple((s ^ s[used[0]])[used])))
        if v > best[0]: best = (float(v), s ^ s[used[0]])
    top = [a for a in set(allr) if a[0] > best[0] - 1e-6]
    return best[0], best[1], used, len(top)


def row_score(L, i, j, s):
    M = np.maximum(0, -L); x = s[i] != s[j]
    return (M[:, x].mean(1) if x.any() else np.zeros(len(L))) - (M[:, ~x].mean(1) if (~x).any() else 0.)


def find(t, seed=0, frac=.7):
    """split of table t from its unlabeled test file, plus everything needed to score rows"""
    import pandas as pd
    tr, te, num, cat = C.load(t); real = tr[tr.label == 'real'].reset_index(drop=True); syn = tr[tr.label != 'real'].reset_index(drop=True); p = np.random.default_rng(seed + C.tnum(t)).permutation(len(real)); F, H = real.iloc[p[:int(frac * len(p))]], real.iloc[p[int(frac * len(p)):]]
    X = pd.concat([H[num + cat], te[num + cat], syn[num + cat]], ignore_index=True); E = edges(F, X, num, cat)
    if E is None: return None
    q = np.quantile(E['LF'], .02, 0); B = (E['LX'] < 0) & (E['LX'] < q); h, n = len(H), len(te); J, s, used, ties = search(E, B[h:h + n], B[:h], seed); sc = row_score(E['LX'], E['i'], E['j'], s)
    return dict(t=t, J=J, s=s, used=used, ties=ties, E=E, B=B, h=h, n=n, H=sc[:h], T=sc[h:h + n], S=sc[h + n:], lab=syn.label.to_numpy(), cols=num + cat)


def forest(E, ok):
    """maximum spanning forest over the allowed edges (Chow-Liu), as a boolean mask; edges come sorted by mutual information"""
    p = np.arange(E['d']); m = np.zeros(len(E['i']), bool)
    for k in np.flatnonzero(ok):
        a, b = p[E['i'][k]], p[E['j'][k]]
        if a != b: p[p == b] = a; m[k] = True
    return m


def search_mix(E, L, seed=0, starts=8, it=25, rw=None):  # rw: weight of every row (IDEAS A138)
    """second objective: the test rows are a mixture of real rows (tree density), independent columns, columns whose links break one by one, and G2 (tree density inside each block); the split with the highest likelihood wins"""
    d, i, j = E['d'], E['i'], E['j']; rng = np.random.default_rng(seed); used = np.unique(np.r_[i, j]); full = forest(E, np.ones(len(i), bool)); Lf = L[:, full]; base = np.column_stack([Lf.sum(1), np.zeros(len(L)), np.log(.5 * np.exp(Lf) + .5).sum(1), np.log(.8 * np.exp(Lf) + .2).sum(1)]); memo = {}; rw = np.ones(len(L)) if rw is None else rw
    def ll(s):
        key = tuple((s ^ s[used[0]])[used])
        if key in memo: return memo[key]
        X = np.column_stack([base, L[:, forest(E, s[i] == s[j])].sum(1)]); X = X - X.max(1, keepdims=True); P = np.exp(X); w = np.full(5, .2)
        for _ in range(it): R = P * w; R /= R.sum(1, keepdims=True); w = rw @ R / rw.sum()
        memo[key] = float(rw @ np.log(P @ w) + rw @ np.column_stack([base, L[:, forest(E, s[i] == s[j])].sum(1)]).max(1)), float(w[4]); return memo[key]
    moves = [np.array([c]) for c in used] + [np.array([i[k], j[k]]) for k in np.flatnonzero(full)]; best = (-1e18, None, 0)
    for _ in range(starts):
        s = rng.integers(0, 2, d); v = ll(s)[0]
        while True:
            c = []
            for m in moves: z = s.copy(); z[m] ^= 1; c.append((ll(z)[0], z))
            q = max(c, key=lambda a: a[0])
            if q[0] <= v + 1e-6: break
            v, s = q
        if v > best[0]: best = (v, s ^ s[used[0]], ll(s)[1])
    one = ll(np.zeros(d, int))[0]; return best[0] - one, best[1], used, best[2]


def score_mix(E, L, s):
    """log density ratio: G2 with these blocks against real rows, and against independent columns"""
    full, blk = forest(E, np.ones(len(E['i']), bool)), forest(E, s[E['i']] == s[E['j']]); g = L[:, blk].sum(1); return g - L[:, full].sum(1), g


# ---- row features (option spl=1): the split of a table is found once from its unlabeled test file, every row is then described against the real reference without its own fold (folds of b2.build)
SPL_COLS = ['g2_lr', 'g2_in', 'g2_mf', 'g2_po']


def table_split(t, R, num, cat, te, seed):
    """blocks + mixture weights from the test file; cached because cv and test use different references"""
    E = edges(R, te, num, cat)
    if E is None: return None
    gain, s, used, share = search_mix(E, E['LX'], seed); return dict(s=s, used=used, share=share, gain=gain)


def _fold_scores(F, X, num, cat, sp):
    E = edges(F, X, num, cat)
    if E is None: return np.full((len(X), 4), np.nan)
    ok = np.isin(E['i'], sp['used']) & np.isin(E['j'], sp['used'])
    if not ok.any(): return np.full((len(X), 4), np.nan)
    E = dict(mi=E['mi'][ok], i=E['i'][ok], j=E['j'][ok], LF=E['LF'][:, ok], LX=E['LX'][:, ok], d=E['d']); L = E['LX']; lr, ind = score_mix(E, L, sp['s']); full = forest(E, np.ones(len(E['i']), bool)); Lf = L[:, full]
    other = np.column_stack([Lf.sum(1), np.zeros(len(L)), np.log(.5 * np.exp(Lf) + .5).sum(1), np.log(.8 * np.exp(Lf) + .2).sum(1)]); m = other.max(1); po = ind - (m + np.log(np.exp(other - m[:, None]).mean(1)))
    return np.column_stack([lr, ind, row_score(L, E['i'], E['j'], sp['s']), po])


def addon(t, mode, seed):
    import pandas as pd
    from feats import assign_folds
    from feats_ssl import split
    path = os.path.join(C.CACHE, f'b2spl_{mode}_s{seed}_{t}.parquet')
    if os.path.exists(path): return pd.read_parquet(path)
    sp = split(t, mode, seed)
    if sp is None: return None
    R, T, num, cat = sp; R, T = R.reset_index(drop=True), T.reset_index(drop=True); te = C.load(t)[1]; z = table_split(t, R, num, cat, te, seed); fr, ft = assign_folds(len(R), 5, seed + 1000), assign_folds(len(T), 5, seed + 1002); VR, VT = np.full((len(R), 4), np.nan), np.full((len(T), 4), np.nan)
    if z is not None:
        for k in range(5):
            a = _fold_scores(R[fr != k].reset_index(drop=True), pd.concat([R.loc[fr == k, num + cat], T.loc[ft == k, num + cat]], ignore_index=True), num, cat, z); n = int((fr == k).sum()); VR[fr == k], VT[ft == k] = a[:n], a[n:]
    B = np.concatenate([VR, VT]); d = pd.DataFrame(B, columns=SPL_COLS); d.insert(0, 'role', ['R'] * len(R) + ['T'] * len(T)); d.insert(0, 'row_id', np.r_[R.row_id.astype(str).to_numpy(), T.row_id.astype(str).to_numpy()])
    for i, c in enumerate(SPL_COLS): r = np.sort(VR[np.isfinite(VR[:, i]), i]); d['p_' + c] = np.where(np.isfinite(B[:, i]), (np.searchsorted(r, B[:, i], 'left') + np.searchsorted(r, B[:, i], 'right')) / (2 * len(r)), np.nan) if len(r) else np.nan
    d.to_parquet(path); return d


def attach(D, mode, seed):
    import pandas as pd
    A = pd.concat([a.assign(table=t) for t in D.table.unique() if (a := addon(t, mode, seed)) is not None], ignore_index=True); return D.merge(A, on=['table', 'row_id', 'role'], how='left', validate='many_to_one')


if __name__ == '__main__':
    from joblib import Parallel, delayed
    kw = dict(a.split('=') for a in sys.argv[1:]); r = Parallel(n_jobs=int(kw.get('jobs', 4)))(delayed(addon)(t, kw['mode'], int(kw['seed'])) for t in C.TABLES); print('tables', sum(x is not None for x in r))
