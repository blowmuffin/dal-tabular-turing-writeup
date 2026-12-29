"""Generator fingerprints for naming (IDEAS A89; forensic pass on attribution of 12-21, research_notes/forensic_attr_1221).
How a generator fails, each feature against the reference real rows without the row's fold (split and folds of b2.build):
 f_d10   mean over numeric columns of the percentile (among real values) of the distance to the 10th nearest real value
         of the column: smoothed marginals (G8) land between the values real rows pile on; f_d10hi = share of columns > 0.9
 f_spk   numeric columns whose modal real value has frequency >= 5 % and whose cell equals it (G9 keeps atoms, G8 never hits)
 f_clf   sum over numeric columns of log relative frequency of the cell's value among real values
 f_lcc, f_lcn, f_lnn  dependence kept, by type of pair (categorical-categorical, categorical-numeric, numeric-numeric):
         MI-weighted mean log lift of the row's pair of cells on informative pairs (G1 keeps nn and loses cc, G4 keeps cc)
 f_tup   log lift of the row's whole categorical tuple against independence
 f_sd1, f_sgain  capped rank distance to the best single real donor, and what a second donor on the complementary
         columns gains (G2 rows are two real sub-rows spliced along a fixed column split)
Cache: cache/b2fp_<mode>_s<seed>_<t>.parquet."""
import os
from itertools import combinations
import numpy as np, pandas as pd
import common as C
from feats import assign_folds
from feats_ssl import split

FP_COLS = ['f_d10', 'f_d10hi', 'f_spk', 'f_clf', 'f_lcc', 'f_lcn', 'f_lnn', 'f_tup', 'f_sd1', 'f_sgain']
CAP = 0.15


def _knn1d(r, x, k=10):
    n = len(r); pos = np.searchsorted(r, x); out = np.zeros(len(x))
    for i in range(len(x)):
        d = np.sort(np.abs(r[max(0, pos[i] - k):min(n, pos[i] + k)] - x[i])); out[i] = d[min(k - 1, len(d) - 1)] if len(d) else 0.0
    return out


def _one_fold(RN, RC, XN, XC, rng, fast=False):  # fast: only the first seven columns, no loop over rows (src/feats_more.py)
    """RN, XN float (nan -> 0 handled by caller), RC, XC int codes. Returns (len(X), 10)."""
    n, kn, kc = len(XN), RN.shape[1], RC.shape[1]; N = len(RN); o = np.full((n, 10), np.nan)
    if kn:
        half = rng.random(N) < 0.5; Z = np.zeros((n, kn)); spk = np.zeros(n); nspk = 0; clf = np.zeros(n)
        for j in range(kn):
            a = np.sort(RN[half, j]); db = np.sort(_knn1d(a, RN[~half, j])); de = _knn1d(a, XN[:, j])
            Z[:, j] = (np.searchsorted(db, de, 'left') + np.searchsorted(db, de, 'right')) / 2 / max(len(db), 1)
            v, c = np.unique(RN[:, j], return_counts=True); pos = np.searchsorted(v, XN[:, j]).clip(0, len(v) - 1); cnt = np.where(v[pos] == XN[:, j], c[pos], 0)
            clf += np.log((cnt + 0.5) / N)
            if c.max() / N >= 0.05: nspk += 1; spk += XN[:, j] == v[c.argmax()]
        o[:, 0] = Z.mean(1); o[:, 1] = (Z > 0.9).mean(1); o[:, 2] = spk if nspk else np.nan; o[:, 3] = clf / kn
    # codes for lifts: categoricals as they are, numerics in reference quintiles
    Rq = [RC[:, j] for j in range(kc)]; Xq = [XC[:, j] for j in range(kc)]
    for j in range(kn):
        e = np.unique(np.quantile(RN[:, j], [0.2, 0.4, 0.6, 0.8])); Rq.append(np.searchsorted(e, RN[:, j])); Xq.append(np.searchsorted(e, XN[:, j]))
    S = {k: np.zeros(n) for k in ('cc', 'cn', 'nn')}; W = {k: 0.0 for k in S}
    for a, b in combinations(range(kc + kn), 2):
        k = 'cc' if b < kc else ('cn' if a < kc else 'nn'); A, B = Rq[a], Rq[b]; J = np.zeros((A.max() + 2, B.max() + 2)); np.add.at(J, (A, B), 1)
        L = np.log((J + 0.5) / (J.sum(1, keepdims=True) * J.sum(0, keepdims=True) / N + 0.5)); mi = (J / N * L).sum()
        if mi < 0.05: continue
        S[k] += L[np.minimum(Xq[a], J.shape[0] - 1), np.minimum(Xq[b], J.shape[1] - 1)]; W[k] += mi
    for i, k in enumerate(('cc', 'cn', 'nn')): o[:, 4 + i] = S[k] / W[k] if W[k] > 0 else np.nan
    if fast: return o[:, :7]
    if kc >= 3:
        marg = [np.bincount(RC[:, j], minlength=max(RC[:, j].max(), XC[:, j].max()) + 1) / N for j in range(kc)]
        for i in range(n):
            cnt = ((RC == XC[i]).sum(1) == kc).sum(); ex = N * np.prod([marg[j][XC[i, j]] for j in range(kc)]); o[i, 7] = np.log((cnt + 0.5) / (ex + 0.5))
    # splice: ranks of numerics + categorical codes spread apart
    srt = np.sort(RN, axis=0) if kn else None
    rk = lambda X: np.column_stack([(np.searchsorted(srt[:, j], X[:, j], 'left') + np.searchsorted(srt[:, j], X[:, j], 'right')) / 2 / N for j in range(kn)] + [X_c * 10.0 for X_c in ([] if X is None else [])]) if kn else np.zeros((len(X), 0))
    Pr = np.c_[rk(RN), RC * 10.0].astype(np.float32); Er = np.c_[rk(XN), XC * 10.0].astype(np.float32); p = Pr.shape[1]
    if p >= 4:
        for i in range(n):
            D = np.minimum(np.abs(Pr - Er[i]), CAP) / CAP; j1 = D.sum(1).argmin(); d1 = D[j1].sum() / p; Sm = D[j1] < 0.5
            if Sm.all() or (~Sm).all(): Sm = D[j1] <= np.median(D[j1])
            for _ in range(4):
                if Sm.all() or (~Sm).all(): break
                a = D[:, Sm].sum(1).argmin(); b = D[:, ~Sm].sum(1).argmin(); Sn = D[a] <= D[b]
                if (Sn == Sm).all(): break
                Sm = Sn
            if Sm.all() or (~Sm).all(): o[i, 8:] = (d1, 0.0); continue
            a = D[:, Sm].sum(1).argmin(); b = D[:, ~Sm].sum(1).argmin(); o[i, 8:] = (d1, d1 - (D[a, Sm].sum() + D[b, ~Sm].sum()) / p)
    return o


def addon(t, mode, seed, K=5):
    path = os.path.join(C.CACHE, f'b2fp_{mode}_s{seed}_{t}.parquet')
    if os.path.exists(path):
        return pd.read_parquet(path)
    sp = split(t, mode, seed)
    if sp is None:
        return None
    R, T, num, cat = sp
    fold_r, fold_t = assign_folds(len(R), K, seed + 1000), assign_folds(len(T), K, seed + 1002)
    RN, TN = np.nan_to_num(R[num].to_numpy(float)), np.nan_to_num(T[num].to_numpy(float))
    A = pd.concat([R[cat], T[cat]], ignore_index=True); M = np.column_stack([pd.factorize(A[c].astype(str))[0] for c in cat]).astype(np.int64) if cat else np.zeros((len(A), 0), np.int64)
    CR, CT = M[:len(R)], M[len(R):]; res = {'R': np.full((len(R), 10), np.nan), 'T': np.full((len(T), 10), np.nan)}; rng = np.random.default_rng(seed + 7 * C.tnum(t))
    cap = 2500
    for f in range(K):
        m = np.flatnonzero(fold_r != f)
        if len(m) > cap: m = rng.choice(m, cap, replace=False)  # reference capped for the per-row loops
        for role, XN, XC, fx in (('R', RN, CR, fold_r), ('T', TN, CT, fold_t)):
            ii = np.flatnonzero(fx == f)
            if len(ii): res[role][ii] = _one_fold(RN[m], CR[m], XN[ii], XC[ii], rng)
    out = []
    for role, X in (('R', R), ('T', T)):
        d = pd.DataFrame({'row_id': X.row_id.to_numpy(), 'role': role})
        for i, c in enumerate(FP_COLS):
            v = res[role][:, i]; d[c] = v; ref = np.sort(res['R'][:, i][~np.isnan(res['R'][:, i])])
            d['p_' + c] = np.where(np.isnan(v), np.nan, (np.searchsorted(ref, v, 'left') + np.searchsorted(ref, v, 'right')) / (2 * max(len(ref), 1)))
        out.append(d)
    out = pd.concat(out, ignore_index=True); out.to_parquet(path)
    return out


def attach(D, mode, seed):
    A = pd.concat([a.assign(table=t) for t in D.table.unique() if (a := addon(t, mode, seed)) is not None], ignore_index=True)
    return D.merge(A, on=['table', 'row_id', 'role'], how='left', validate='many_to_one')
