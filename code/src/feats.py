"""Row-level features of rows X against a reference set R of real rows (IDEAS A1, A3, A8).

Families (names used in the `feats=` option of the drivers, joined with '+'):
  grid   per numeric column: does the value occur among the reference values of that column;
         row: share of hits, number of misses; per categorical column: log frequency of the level in
         the reference, row min and mean.
  match  exact matches against single reference rows: for each reference row the number of equal
         columns (numerics compared exactly as parsed from the 6-decimal CSV, categoricals by level);
         row: max, second max (as fractions of the column count), their gap, number of rows at the max.
  dist   Gower-like distance to reference rows (mean |difference| over numeric columns, which are
         standardized, plus the share of differing categoricals); row: nearest, second nearest, ratio.

Symmetric reference (fix of 12-16 16:25, see EXPERIMENTS): every row gets a fold id (`fold_x`), every
R row has one (`fold_r`); the reference of a row in fold j is R without fold j. R rows never see
themselves, and real rows outside R see a reference of the same size and kind, so a model cannot tell
the two apart from the features. (Leave-self-out alone gave R rows a fixed per-value offset that trees
combined with the raw value to separate held-out real rows from R rows: det fell to 0.50.)
"""
import numpy as np
import pandas as pd

FAMILIES = ('grid', 'match', 'dist')


def _codes(df, num, cat):
    a = [df[c].to_numpy(dtype='float64') for c in num]
    a += [df[c].cat.codes.to_numpy().astype('float64') for c in cat]
    return np.column_stack(a) if a else np.zeros((len(df), 0))


def _count_excl(xv, rv, fold_x, fold_r, K):
    """For each x value: number of R values equal to it, excluding R rows in the fold of x."""
    tot = pd.Series(rv).value_counts()
    cnt = np.array(pd.Series(xv).map(tot).fillna(0), dtype='float64')
    for j in range(K):
        sx = fold_x == j
        if sx.any():
            vj = pd.Series(rv[fold_r == j]).value_counts()
            cnt[sx] -= pd.Series(xv[sx]).map(vj).fillna(0).to_numpy(dtype='float64')
    return cnt


def assign_folds(n, K, seed):
    return np.random.default_rng(seed).integers(0, K, n)


def row_feats(X, R, num, cat, fams, fold_x, fold_r, K, chunk=None):
    fams = [f for f in fams if f]
    for f in fams:
        if f not in FAMILIES:
            raise ValueError(f'unknown feature family {f}')
    n = len(X)
    fold_x, fold_r = np.asarray(fold_x), np.asarray(fold_r)
    out = {}
    if 'grid' in fams:
        hits = []
        for c in num:
            cnt = _count_excl(X[c].to_numpy(dtype='float64'), R[c].to_numpy(dtype='float64'), fold_x, fold_r, K)
            h = (cnt > 0).astype('float64')
            out[f'gh_{c}'] = h
            hits.append(h)
        if hits:
            H = np.column_stack(hits)
            out['g_hit_share'] = H.mean(1)
            out['g_miss_n'] = (1 - H).sum(1)
        lf = []
        for c in cat:
            cnt = _count_excl(X[c].cat.codes.to_numpy(), R[c].cat.codes.to_numpy(), fold_x, fold_r, K)
            v = np.log1p(cnt)
            out[f'gf_{c}'] = v
            lf.append(v)
        if lf:
            L = np.column_stack(lf)
            out['g_cat_logf_min'] = L.min(1)
            out['g_cat_logf_mean'] = L.mean(1)
    if 'match' in fams or 'dist' in fams:
        XA, RA = _codes(X, num, cat), _codes(R, num, cat)
        nf, nn_ = XA.shape[1], len(num)
        chunk = chunk or max(8, int(1e7 / max(len(RA) * nf, 1)))
        m1 = np.zeros(n); m2 = np.zeros(n); mk = np.zeros(n)
        d1 = np.zeros(n); d2 = np.zeros(n)
        for s in range(0, n, chunk):
            xa = XA[s:s + chunk]
            excl = fold_x[s:s + chunk, None] == fold_r[None, :]
            if 'match' in fams:
                eq = (xa[:, None, :] == RA[None, :, :]).sum(-1).astype('float64')
                eq[excl] = -1
                part = np.sort(eq, axis=1)
                m1[s:s + chunk] = part[:, -1]
                m2[s:s + chunk] = part[:, -2]
                mk[s:s + chunk] = (eq == part[:, -1:]).sum(1)
            if 'dist' in fams:
                d = np.zeros((len(xa), len(RA)))
                if nn_:
                    d += np.abs(xa[:, None, :nn_] - RA[None, :, :nn_]).mean(-1) * (nn_ / nf)
                if nf > nn_:
                    d += (xa[:, None, nn_:] != RA[None, :, nn_:]).mean(-1) * ((nf - nn_) / nf)
                d[excl] = np.inf
                part = np.partition(d, 1, axis=1)[:, :2]
                part.sort(axis=1)
                d1[s:s + chunk], d2[s:s + chunk] = part[:, 0], part[:, 1]
        if 'match' in fams:
            out['m_max'] = m1 / nf
            out['m_2nd'] = m2 / nf
            out['m_gap'] = (m1 - m2) / nf
            out['m_n_at_max'] = np.log1p(mk)
        if 'dist' in fams:
            out['d_nn1'] = d1
            out['d_nn2'] = d2
            out['d_ratio'] = d1 / np.maximum(d2, 1e-12)
    return pd.DataFrame(out, index=X.index)
