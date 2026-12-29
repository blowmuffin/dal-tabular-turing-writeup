"""Latent-normal features (IDEAS A55). Numeric columns -> normal scores through the ECDF of the reference rows;
a Gaussian-copula generator makes rows that are exactly Gaussian in this space, other generators do not.
Features per row: l_d2 (squared Mahalanobis distance under the reference's normal-score correlation, shrunk 0.1
to the identity, divided by the number of columns), l_s2 (the same ignoring correlation), l_ratio (l_d2 / l_s2),
l_wmax (largest absolute whitened coordinate), l_w2 (share of whitened coordinates beyond 2).
Same split and folds as b2.build: a row is described against the reference without the fold that has its index.
Cache: cache/b2lat_<mode>_s<seed>_<t>.parquet."""
import os
import numpy as np, pandas as pd
from scipy.stats import norm
import common as C
from feats import assign_folds
from feats_ssl import split

LAT_COLS = ['l_d2', 'l_s2', 'l_ratio', 'l_wmax', 'l_w2']


def _z(ref_sorted, x):
    n = len(ref_sorted)
    u = (np.searchsorted(ref_sorted, x, 'left') + np.searchsorted(ref_sorted, x, 'right')) / (2 * n)
    return norm.ppf(np.clip(u, 0.5 / n, 1 - 0.5 / n))


def addon(t, mode, seed, K=5):
    path = os.path.join(C.CACHE, f'b2lat_{mode}_s{seed}_{t}.parquet')
    if os.path.exists(path):
        return pd.read_parquet(path)
    sp = split(t, mode, seed)
    if sp is None:
        return None
    R, T, num, cat = sp
    fold_r, fold_t = assign_folds(len(R), K, seed + 1000), assign_folds(len(T), K, seed + 1002)
    res = {'R': np.full((len(R), 5), np.nan), 'T': np.full((len(T), 5), np.nan)}
    if len(num) >= 2:
        RN = R[num].to_numpy(float); TN = T[num].to_numpy(float); k = len(num)
        for f in range(K):
            ref = RN[fold_r != f]; srt = np.sort(ref, axis=0)
            Zr = np.column_stack([_z(srt[:, j], ref[:, j]) for j in range(k)])
            S = np.corrcoef(Zr, rowvar=False); S = np.nan_to_num(S, nan=0.0); np.fill_diagonal(S, 1.0)
            S = 0.9 * S + 0.1 * np.eye(k)
            W = np.linalg.inv(np.linalg.cholesky(S))  # whitening: W z has identity covariance on the reference
            for role, XN, fx in (('R', RN, fold_r), ('T', TN, fold_t)):
                m = fx == f
                if not m.any():
                    continue
                Z = np.column_stack([_z(srt[:, j], XN[m, j]) for j in range(k)]); Wz = Z @ W.T
                d2 = (Wz ** 2).sum(1) / k; s2 = (Z ** 2).sum(1) / k
                res[role][m] = np.c_[d2, s2, d2 / np.maximum(s2, 1e-9), np.abs(Wz).max(1), (np.abs(Wz) > 2).mean(1)]
    out = []
    for role, X in (('R', R), ('T', T)):
        d = pd.DataFrame({'row_id': X.row_id.to_numpy(), 'role': role})
        for i, c in enumerate(LAT_COLS):
            v = res[role][:, i]; d[c] = v
            if len(num) >= 2:
                ref = np.sort(res['R'][:, i]); d['p_' + c] = (np.searchsorted(ref, v, 'left') + np.searchsorted(ref, v, 'right')) / (2 * len(ref))
            else:
                d['p_' + c] = np.nan
        out.append(d)
    out = pd.concat(out, ignore_index=True); out.to_parquet(path)
    return out


def attach(D, mode, seed):
    A = pd.concat([a.assign(table=t) for t in D.table.unique() if (a := addon(t, mode, seed)) is not None], ignore_index=True)
    return D.merge(A, on=['table', 'row_id', 'role'], how='left', validate='many_to_one')
