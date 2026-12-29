"""Soft siblings in rank space and local rank-pair residuals (IDEAS A88; forensic probes p28, p19 of 12-21).
Numeric columns become ECDF ranks among the reference real rows (undoes the compression of outlier-heavy columns).
 rn1_02, rn2_02: smallest and second smallest over reference rows of sum_j min(|rank diff_j|, 0.02) / 0.02 + categorical
                 mismatches (a soft count of cells that differ from the closest real row);  rn1_003: the same with cap 0.003.
 rp_ml: for column pairs with |rank correlation| >= 0.7: |rank_b - median rank_b of the 6 reference rows nearest in rank_a|
        over their MAD, mean of log(z + 0.05) over pairs (0 when the table has no such pair);  rp_n: number of such pairs.
Reference = train-real without the row's fold (same split and folds as b2.build). Cache: cache/b2rnn_<mode>_s<seed>_<t>.parquet."""
import os
import numpy as np, pandas as pd
import common as C
from feats import assign_folds
from feats_ssl import split

RNN_COLS = ['rn1_02', 'rn2_02', 'rn1_003', 'rp_ml', 'rp_n']


def _ranks(S, X):
    n = len(S); return np.column_stack([(np.searchsorted(S[:, j], X[:, j], 'left') + np.searchsorted(S[:, j], X[:, j], 'right')) / (2 * n) for j in range(S.shape[1])]).astype(np.float32)


def _pair(Rr, Er, thr=0.7, k=3):
    n, d = Rr.shape
    if d < 2 or n < 4 * k: return np.zeros(len(Er)), 0
    rho = np.abs(np.corrcoef(Rr.T)); Z = []
    for a in range(d):
        bs = [b for b in range(d) if b != a and rho[a, b] >= thr]
        if not bs: continue
        o = np.argsort(Rr[:, a]); idx = np.searchsorted(Rr[o, a], Er[:, a]).clip(k, n - k - 1)[:, None] + np.arange(-k, k)[None, :]
        for b in bs:
            yb = Rr[o, b][idx]; med = np.median(yb, 1); loc = np.median(np.abs(yb - med[:, None]), 1) + 1e-4; Z.append(np.abs(Er[:, b] - med) / loc)
    return (np.log(np.array(Z).T + 0.05).mean(1), len(Z)) if Z else (np.zeros(len(Er)), 0)


def addon(t, mode, seed, K=5):
    path = os.path.join(C.CACHE, f'b2rnn_{mode}_s{seed}_{t}.parquet')
    if os.path.exists(path):
        return pd.read_parquet(path)
    sp = split(t, mode, seed)
    if sp is None:
        return None
    R, T, num, cat = sp
    fold_r, fold_t = assign_folds(len(R), K, seed + 1000), assign_folds(len(T), K, seed + 1002)
    res = {'R': np.full((len(R), 5), np.nan), 'T': np.full((len(T), 5), np.nan)}
    RN, TN = np.nan_to_num(R[num].to_numpy(float), nan=0.0), np.nan_to_num(T[num].to_numpy(float), nan=0.0)
    if cat:
        A = pd.concat([R[cat], T[cat]], ignore_index=True); M = np.column_stack([pd.factorize(A[c].astype(str))[0] for c in cat]).astype(np.int32); CR, CT = M[:len(R)], M[len(R):]
    for f in range(K):
        m = fold_r != f; S = np.sort(RN[m], axis=0); Pr = _ranks(S, RN[m]) if num else np.zeros((m.sum(), 0), np.float32)
        for role, XN, fx, XC in (('R', RN, fold_r, CR if cat else None), ('T', TN, fold_t, CT if cat else None)):
            ii = np.flatnonzero(fx == f)
            if not len(ii): continue
            Er = _ranks(S, XN[ii]) if num else np.zeros((len(ii), 0), np.float32); Pc = CR[m] if cat else None
            for q, i in enumerate(ii):
                mis = (Pc != XC[i]).sum(1) if cat else 0.0; ad = np.abs(Pr - Er[q])
                d = np.minimum(ad, 0.02).sum(1) / 0.02 + mis; p = np.partition(d, 1)[:2]; p.sort()
                res[role][i, :3] = (p[0], p[1], (np.minimum(ad, 0.003).sum(1) / 0.003 + mis).min())
            ml, npair = _pair(Pr, Er); res[role][ii, 3] = ml; res[role][ii, 4] = npair
    out = []
    for role, X in (('R', R), ('T', T)):
        d = pd.DataFrame({'row_id': X.row_id.to_numpy(), 'role': role})
        for i, c in enumerate(RNN_COLS):
            v = res[role][:, i]; d[c] = v; ref = np.sort(res['R'][:, i][~np.isnan(res['R'][:, i])])
            d['p_' + c] = np.where(np.isnan(v), np.nan, (np.searchsorted(ref, v, 'left') + np.searchsorted(ref, v, 'right')) / (2 * max(len(ref), 1)))
        out.append(d)
    out = pd.concat(out, ignore_index=True); out.to_parquet(path)
    return out


def attach(D, mode, seed):
    A = pd.concat([a.assign(table=t) for t in D.table.unique() if (a := addon(t, mode, seed)) is not None], ignore_index=True)
    return D.merge(A, on=['table', 'row_id', 'role'], how='left', validate='many_to_one')
