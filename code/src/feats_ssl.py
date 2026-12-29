"""Corruption detectors (IDEAS A28). Per table and reference fold j, a LightGBM on raw features separates the
real reference rows (without fold j) from corrupted copies we build from them:
  ind  = every column permuted independently (marginals kept, all dependence broken)
  half = each column taken from a second random real row with probability 0.5
  one  = one to two columns (at least 10 %) taken from a second random real row
  blk  = the categorical block taken from a second random real row (tables with both kinds)
A row of fold j gets the score of model j (it never saw reference fold j). Only competition rows are used;
the corrupted rows are our own generated data (RULES N1 allows it), seeded. Cached apart:
cache/b2ssl_<mode>_s<seed>_<t>.parquet. Same split and folds as b2.build."""
import os
import numpy as np, pandas as pd, lightgbm as lgb
import common as C
from feats import assign_folds

SSL_COLS = ['s_ind', 's_half', 's_one', 's_blk']
# second set (IDEAS A29), cache b2ssl2_*: corruptions built from near neighbours in the numeric columns
#   nn    = half the columns from one of the 5 nearest real rows
#   smote = numeric columns on the segment to one of the 5 nearest real rows (lambda uniform), rounded to 6 decimals
#   knn   = numeric columns replaced by the mean of the 3 nearest real rows, rounded to 6 decimals
#   shr   = numeric columns pulled 30 % toward the column median, rounded to 6 decimals
SSL2_COLS = ['s_nn', 's_smote', 's_knn', 's_shr']
# third set (IDEAS A34), cache b2ssl3_*: detectors of our own replica generators (src/replicas.py)
SSL3_COLS = ['s_gc', 's_gmm', 's_noise', 's_cart']
REP_KIND = {'s_gc': 'gc_grid', 's_gmm': 'gmm', 's_noise': 'noise30', 's_cart': 'cart'}


def corrupt3(A, kind, num, cat, rng):
    from replicas import make
    return make(REP_KIND['s_' + kind], A.reset_index(drop=True), num, cat, rng, len(A))


def corrupt2(A, kind, num, cat, rng):
    from sklearn.neighbors import NearestNeighbors
    A = A.reset_index(drop=True); n = len(A); F = A.copy()
    X = A[num].to_numpy(float)
    _, idx = NearestNeighbors(n_neighbors=6).fit(X).kneighbors(X)
    pick = idx[np.arange(n), rng.integers(1, 6, n)]
    if kind == 'nn':
        cols = list(A.columns); M = rng.random((n, len(cols))) < 0.5
        for i, c in enumerate(cols):
            v = F[c].to_numpy().copy() if c in num else F[c].astype(object).to_numpy().copy()
            b = (A[c].to_numpy() if c in num else A[c].astype(object).to_numpy())[pick]
            v[M[:, i]] = b[M[:, i]]
            F[c] = pd.Categorical(v, categories=A[c].cat.categories) if c in cat else v
        return F
    if kind == 'smote':
        lam = rng.random((n, 1)); Y = X + lam * (X[pick] - X)
    elif kind == 'knn':
        Y = X[idx[:, 1:4]].mean(1)
    elif kind == 'shr':
        Y = X + 0.3 * (np.median(X, 0) - X)
    F[num] = np.round(Y, 6)
    return F


def split(t, mode, seed, frac=0.4):
    tr, te, num, cat = C.load(t)
    real, syn = tr[tr.label == 'real'], tr[tr.label != 'real']
    if mode == 'cv':
        if len(syn) == 0:
            return None
        hold = np.random.default_rng(seed + C.tnum(t)).random(len(real)) < frac
        R, T = real[~hold], pd.concat([syn, real[hold]], ignore_index=True)
    else:
        R, T = real, pd.concat([te.assign(label=np.nan), syn], ignore_index=True)
    return R.reset_index(drop=True), T.reset_index(drop=True), num, cat


def corrupt(A, kind, num, cat, rng):
    """A: real rows (DataFrame of feature columns). Returns corrupted rows, same shape."""
    n, cols = len(A), list(A.columns)
    B = A.iloc[rng.permutation(n)].reset_index(drop=True)
    F = A.reset_index(drop=True).copy()
    if kind == 'ind':
        for c in cols:
            v = (A[c].to_numpy() if c in num else A[c].astype(object).to_numpy())[rng.permutation(n)]
            F[c] = pd.Categorical(v, categories=A[c].cat.categories) if c in cat else v
        return F
    if kind == 'half':
        M = rng.random((n, len(cols))) < 0.5
    elif kind == 'one':
        k = max(1, int(np.ceil(0.1 * len(cols))))
        M = np.zeros((n, len(cols)), bool)
        for extra in range(k + 1):
            M[np.arange(n), rng.integers(0, len(cols), n)] |= (extra < k) | (rng.random(n) < 0.5)
    elif kind == 'blk':
        M = np.tile(np.array([c in cat for c in cols]), (n, 1))
    for i, c in enumerate(cols):
        v = F[c].to_numpy().copy() if c in num else F[c].astype(object).to_numpy().copy()
        b = B[c].to_numpy() if c in num else B[c].astype(object).to_numpy()
        v[M[:, i]] = b[M[:, i]]
        F[c] = pd.Categorical(v, categories=A[c].cat.categories) if c in cat else v
    return F


def addon(t, mode, seed, K=5, n_est=200, v=1):
    COLS = {1: SSL_COLS, 2: SSL2_COLS, 3: SSL3_COLS}[v]
    path = os.path.join(C.CACHE, f"b2ssl{'' if v == 1 else v}_{mode}_s{seed}_{t}.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    sp = split(t, mode, seed)
    if sp is None:
        return None
    R, T, num, cat = sp
    cols = num + cat
    fold_r, fold_t = assign_folds(len(R), K, seed + 1000), assign_folds(len(T), K, seed + 1002)
    if v == 1:
        kinds = [k for k in COLS if not (k == 's_blk' and (not num or not cat)) and len(cols) > 1]
    elif v == 2:
        kinds = COLS if len(num) >= 2 else []
    else:
        kinds = [k for k in COLS if len(cols) > 1 and not (k == 's_gmm' and len(num) < 2)]
    SR = {k: np.full(len(R), np.nan) for k in COLS}; ST = {k: np.full(len(T), np.nan) for k in COLS}
    rng = np.random.default_rng(seed + 77 * v + C.tnum(t))
    for j in range(K):
        A = R.loc[fold_r != j, cols]
        for k in kinds:
            Fk = pd.concat([{1: corrupt, 2: corrupt2, 3: corrupt3}[v](A, k[2:], num, cat, rng) for _ in range(2)], ignore_index=True)
            X = pd.concat([A, Fk], ignore_index=True); y = np.r_[np.zeros(len(A)), np.ones(len(Fk))]
            m = lgb.LGBMClassifier(n_estimators=n_est, learning_rate=0.05, num_leaves=31, min_child_samples=20, subsample=0.8,
                                   subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=4, random_state=seed).fit(X, y)
            if (fold_r == j).any():
                SR[k][fold_r == j] = m.predict_proba(R.loc[fold_r == j, cols])[:, 1]
            if (fold_t == j).any():
                ST[k][fold_t == j] = m.predict_proba(T.loc[fold_t == j, cols])[:, 1]
    out = []
    for role, X, S in (('R', R, SR), ('T', T, ST)):
        d = pd.DataFrame({'row_id': X.row_id.to_numpy(), 'role': role})
        for k in COLS:
            ref = np.sort(SR[k]); v = S[k]; d[k] = v
            d['p_' + k] = np.nan if np.isnan(ref).all() else (np.searchsorted(ref, v, 'left') + np.searchsorted(ref, v, 'right')) / (2 * len(ref))
        out.append(d)
    out = pd.concat(out, ignore_index=True); out.to_parquet(path)
    return out


def attach(D, mode, seed, v=1):
    A = pd.concat([a.assign(table=t) for t in D.table.unique() if (a := addon(t, mode, seed, v=v)) is not None], ignore_index=True)
    return D.merge(A, on=['table', 'row_id', 'role'], how='left', validate='many_to_one')
