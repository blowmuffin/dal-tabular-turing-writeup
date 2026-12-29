"""Replica kinds under the disjoint-pool protocol (IDEAS A96 / A97). The organizers' generators were fitted on real rows
that are not in the training file, so their rows relate to our reference like rows built from OTHER real rows. Per table
the reference R is cut into halves A and B. Side A: our seeded generators (src/replicas.py kinds + a two-donor splice)
are fitted on A; their rows, and A's real rows, are described against B (feats.row_feats, all families) and joined with
the raw columns; a nine-class LightGBM (real + eight kinds) is cross-fitted on them. Side B is the mirror. A row of A
gets its out-of-fold probabilities from side A, a row of B from side B, a T row the mean of both sides' models.
Features r2_<kind> (+ percentiles among the table's real rows). Own generated data from competition files (RULES N1),
seeded. Cache: cache/b2rep2_<mode>_s<seed>_<t>.parquet."""
import os
import numpy as np, pandas as pd, lightgbm as lgb
import common as C
from feats import assign_folds, row_feats, FAMILIES
from feats_ssl import split
from replicas import make, enc, to_frame

KINDS = ['gc_grid', 'cart', 'indep', 'smote', 'clip', 'shrink', 'wide', 'splice']
REP2_COLS = ['r2_' + k for k in KINDS]
KINDS2 = KINDS + ['knn3', 'gc_cont', 'noise05']  # v=2 (IDEAS A100): smooth local mean (G5 candidate), copula with interpolated marginals, light noise
REP3_COLS = ['r3_' + k for k in KINDS2]
P = dict(n_estimators=120, learning_rate=0.08, num_leaves=15, min_child_samples=10, colsample_bytree=0.6, subsample=0.8, subsample_freq=1, verbose=-1, n_jobs=4)


def gen(kind, A, num, cat, rng, n):
    if kind == 'knn3':  # mean of a row and its two nearest rows on the numeric block, categoricals of the row; rounded by the caller
        from sklearn.neighbors import NearestNeighbors
        M, dec = enc(A, cat); ni = np.array([j for j, c in enumerate(A.columns) if c not in cat], int); B = M[rng.integers(0, len(M), n)].copy()
        if len(ni):
            sd = M[:, ni].std(0) + 1e-9; Z = M[:, ni] / sd; nb = NearestNeighbors(n_neighbors=min(3, len(M))).fit(Z).kneighbors(B[:, ni] / sd, return_distance=False); B[:, ni] = M[nb][:, :, ni].mean(1)
        return to_frame(B, A, cat, dec)
    if kind != 'splice':
        return make(kind, A, num, cat, rng, n)
    M, dec = enc(A, cat); p = M.shape[1]; blk = rng.permutation(p)[:max(1, p // 2)]
    B = M[rng.integers(0, len(M), n)].copy(); B[:, blk] = M[rng.integers(0, len(M), n)][:, blk]
    return to_frame(B, A, cat, dec)


def addon(t, mode, seed, K=4, v=1):
    path = os.path.join(C.CACHE, f"b2rep{v + 1}_{mode}_s{seed}_{t}.parquet"); kinds, names = (KINDS, REP2_COLS) if v == 1 else (KINDS2, REP3_COLS); nc = len(kinds) + 1  # v=1: eight kinds; v=2: eleven kinds + sibling inputs; v=3: eleven kinds (IDEAS A106)
    if os.path.exists(path):
        return pd.read_parquet(path)
    sp = split(t, mode, seed)
    if sp is None:
        return None
    R, T, num, cat = sp; cs = num + cat; R, T = R.reset_index(drop=True), T.reset_index(drop=True)
    rng = np.random.default_rng(seed + 555 + C.tnum(t)); half = rng.random(len(R)) < 0.5; cats = {c: R[c].cat.categories for c in cat}

    def F(X, ref, s):
        X = X.reset_index(drop=True); f = pd.DataFrame(row_feats(X, ref, num, cat, list(FAMILIES), assign_folds(len(X), 5, s), assign_folds(len(ref), 5, seed + 9), 5)).reset_index(drop=True)
        raw = pd.DataFrame({'raw_' + c: (X[c].cat.codes if c in cat else X[c]).to_numpy() for c in cs})
        if v == 2:  # sibling inputs: share of exactly equal cells with the best and the five best reference rows
            E = ref[cs].apply(lambda c_: c_.cat.codes if c_.name in cat else c_).to_numpy(float); Q = raw.to_numpy(float); idx = np.random.default_rng(s).choice(len(E), min(len(E), 1500), replace=False); E = E[idx]; best = np.zeros(len(Q)); top5 = np.zeros(len(Q))
            for a0 in range(0, len(Q), 256):
                eq = (Q[a0:a0 + 256, None, :] == E[None, :, :]).mean(2); eq.sort(1); best[a0:a0 + 256] = eq[:, -1]; top5[a0:a0 + 256] = eq[:, -5:].mean(1)
            raw['sib_best'] = best; raw['sib_top5'] = top5
        return pd.concat([f, raw], axis=1)

    PR = np.zeros((len(R), nc)); PT = np.zeros((len(T), nc))
    for side in (True, False):
        A, B = R[half == side], R[half != side]; n = int(min(len(A), 800)); fa = F(A[cs], B, seed + 1); ft = F(T[cs], B, seed + 2); Xs, ys = [fa], [np.zeros(len(A), int)]
        for i, kind in enumerate(kinds):
            try:
                rep = gen(kind, A[cs].reset_index(drop=True), num, cat, rng, n)
            except Exception:
                continue
            for c in cat: rep[c] = pd.Categorical(rep[c], categories=cats[c])
            for c in num: rep[c] = rep[c].astype(float).round(6)
            Xs.append(F(rep[cs], B, seed + 3 + i)); ys.append(np.full(n, i + 1))
        X = pd.concat(Xs, ignore_index=True); y = np.concatenate(ys); fo = assign_folds(len(X), K, seed + 77); oof = np.zeros((len(X), nc))
        for f in range(K):
            m = lgb.LGBMClassifier(random_state=seed + f, **P).fit(X[fo != f], y[fo != f]); cl = m.classes_.astype(int)
            oof[np.ix_(fo == f, cl)] = m.predict_proba(X[fo == f]); pt = np.zeros((len(T), nc)); pt[:, cl] = m.predict_proba(ft); PT += pt / (2 * K)
        PR[half == side] = oof[:len(A)]
    out = []
    for role, X, Pm in (('R', R, PR), ('T', T, PT)):
        d = pd.DataFrame({'row_id': X.row_id.to_numpy(), 'role': role})
        for i, c in enumerate(names):
            val = Pm[:, i + 1]; d[c] = val; ref = np.sort(PR[:, i + 1]); d['p_' + c] = (np.searchsorted(ref, val, 'left') + np.searchsorted(ref, val, 'right')) / (2 * len(ref))
        out.append(d)
    out = pd.concat(out, ignore_index=True); out.to_parquet(path)
    return out


def attach(D, mode, seed, v=1):
    A = pd.concat([a.assign(table=t) for t in D.table.unique() if (a := addon(t, mode, seed, v=v)) is not None], ignore_index=True)
    return D.merge(A, on=['table', 'row_id', 'role'], how='left', validate='many_to_one')
