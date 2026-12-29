"""Joint tail features (IDEAS A62; dp3 #7). Tail events of a row: a numeric value in the lowest / highest 10 % of its
column among the reference rows (two events per column; events with reference frequency outside 2-30 % are dropped).
lift_ij = P(both) / (p_i p_j) on the reference, smoothed. Features per row:
 x_n (number of events), x_ll (mean log lift over the row's pairs of events), x_lt (sum of log lifts),
 x_odd (pairs of events with lift < 1), x_miss (events the row lacks although a linked event, lift > 3, is present).
A Gaussian copula has no tail dependence, independent noise destroys it, real rows often have strong joint extremes.
Same split and folds as b2.build. Cache: cache/b2tail_<mode>_s<seed>_<t>.parquet."""
import os
import numpy as np, pandas as pd
import common as C
from feats import assign_folds
from feats_ssl import split

TAIL_COLS = ['x_n', 'x_ll', 'x_lt', 'x_odd', 'x_miss']


def addon(t, mode, seed, K=5):
    path = os.path.join(C.CACHE, f'b2tail_{mode}_s{seed}_{t}.parquet')
    if os.path.exists(path):
        return pd.read_parquet(path)
    sp = split(t, mode, seed)
    if sp is None:
        return None
    R, T, num, cat = sp
    fold_r, fold_t = assign_folds(len(R), K, seed + 1000), assign_folds(len(T), K, seed + 1002)
    res = {'R': np.full((len(R), 5), np.nan), 'T': np.full((len(T), 5), np.nan)}; ok = False
    if len(num) >= 3:
        RN = R[num].to_numpy(float); TN = T[num].to_numpy(float); k0 = len(num)
        for f in range(K):
            ref = RN[fold_r != f]; srt = np.sort(ref, axis=0); n = len(srt)
            def ev(x):
                U = np.column_stack([(np.searchsorted(srt[:, j], x[:, j], 'left') + np.searchsorted(srt[:, j], x[:, j], 'right')) / (2 * n) for j in range(k0)])
                return np.c_[U < 0.1, U > 0.9].astype(float)
            E = ev(ref); keep = (E.mean(0) > 0.02) & (E.mean(0) < 0.3); E = E[:, keep]
            if E.shape[1] < 3:
                continue
            ok = True
            p = E.mean(0); lam = ((E.T @ E + 0.5) / (n + 1)) / np.outer(p, p); np.fill_diagonal(lam, 1.0)
            L = np.log(lam); odd_m = (lam < 1.0).astype(float); link = (lam > 3.0).astype(float); np.fill_diagonal(link, 0.0)
            for role, XN, fx in (('R', RN, fold_r), ('T', TN, fold_t)):
                m = fx == f
                if not m.any():
                    continue
                B = ev(XN[m])[:, keep]; ne = B.sum(1); lt = ((B @ L) * B).sum(1) / 2
                res[role][m] = np.c_[ne, lt / np.maximum(ne * (ne - 1) / 2, 1), lt, ((B @ odd_m) * B).sum(1) / 2, ((B @ link) * (1 - B)).sum(1)]
    out = []
    for role, X in (('R', R), ('T', T)):
        d = pd.DataFrame({'row_id': X.row_id.to_numpy(), 'role': role})
        for i, c in enumerate(TAIL_COLS):
            v = res[role][:, i]; d[c] = v
            if ok:
                ref = np.sort(res['R'][:, i][~np.isnan(res['R'][:, i])])
                d['p_' + c] = np.where(np.isnan(v), np.nan, (np.searchsorted(ref, v, 'left') + np.searchsorted(ref, v, 'right')) / (2 * max(len(ref), 1)))
            else:
                d['p_' + c] = np.nan
        out.append(d)
    out = pd.concat(out, ignore_index=True); out.to_parquet(path)
    return out


def attach(D, mode, seed):
    A = pd.concat([a.assign(table=t) for t in D.table.unique() if (a := addon(t, mode, seed)) is not None], ignore_index=True)
    return D.merge(A, on=['table', 'row_id', 'role'], how='left', validate='many_to_one')
