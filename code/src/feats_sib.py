"""Rarity-weighted best sibling (IDEAS A87; forensic probe p08 of 12-21). Real tables hold several rows of one entity:
a real row usually has another real row that shares several rare values exactly; a generated row has none.
w_j(v) = -log((count of v in column j among the reference + 1) / (n + 1)). For a row x and a reference row r:
s(x, r) = sum of w_j(x_j) over cells with x_j == r_j. Features: sb_best = max_r s / sum_j w_j(x_j), sb_top5 = mean of the
five largest / the same total, sb_raw = max_r s. Reference = train-real without the row's fold (same split and folds
as b2.build), so a row is never its own sibling. Cache: cache/b2sib_<mode>_s<seed>_<t>.parquet."""
import os
import numpy as np, pandas as pd
import common as C
from feats import assign_folds
from feats_ssl import split

SIB_COLS = ['sb_best', 'sb_top5', 'sb_raw']


def addon(t, mode, seed, K=5):
    path = os.path.join(C.CACHE, f'b2sib_{mode}_s{seed}_{t}.parquet')
    if os.path.exists(path):
        return pd.read_parquet(path)
    sp = split(t, mode, seed)
    if sp is None:
        return None
    R, T, num, cat = sp; cs = num + cat
    fold_r, fold_t = assign_folds(len(R), K, seed + 1000), assign_folds(len(T), K, seed + 1002)
    A = pd.concat([R[cs], T[cs]], ignore_index=True)
    M = np.column_stack([pd.factorize(A[c].astype(str) if c in cat else A[c], use_na_sentinel=True)[0] for c in cs]).astype(np.int32)
    MR, MT = M[:len(R)], M[len(R):]; res = {'R': np.full((len(R), 3), np.nan), 'T': np.full((len(T), 3), np.nan)}
    for f in range(K):
        P = MR[fold_r != f]; n = len(P)
        idf = [-np.log((np.bincount(P[:, j][P[:, j] >= 0], minlength=M[:, j].max() + 2) + 1) / (n + 1)) for j in range(len(cs))]
        for role, X, fx in (('R', MR, fold_r), ('T', MT, fold_t)):
            for i in np.flatnonzero(fx == f):
                x = X[i]; w = np.array([idf[j][x[j]] if x[j] >= 0 else 0.0 for j in range(len(cs))], np.float32); sc = ((P == x) & (x >= 0)) @ w
                top = np.partition(sc, -5)[-5:] if n >= 5 else sc; tot = max(float(w.sum()), 1e-9)
                res[role][i] = (top.max() / tot, top.mean() / tot, top.max())
    out = []
    for role, X in (('R', R), ('T', T)):
        d = pd.DataFrame({'row_id': X.row_id.to_numpy(), 'role': role})
        for i, c in enumerate(SIB_COLS):
            v = res[role][:, i]; d[c] = v; ref = np.sort(res['R'][:, i][~np.isnan(res['R'][:, i])])
            d['p_' + c] = np.where(np.isnan(v), np.nan, (np.searchsorted(ref, v, 'left') + np.searchsorted(ref, v, 'right')) / (2 * max(len(ref), 1)))
        out.append(d)
    out = pd.concat(out, ignore_index=True); out.to_parquet(path)
    return out


def attach(D, mode, seed):
    A = pd.concat([a.assign(table=t) for t in D.table.unique() if (a := addon(t, mode, seed)) is not None], ignore_index=True)
    return D.merge(A, on=['table', 'row_id', 'role'], how='left', validate='many_to_one')
