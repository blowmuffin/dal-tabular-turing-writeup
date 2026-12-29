"""Row features of the cross-table detector for the in-table model (IDEAS A153): more(W, X, ...) describes the rows X against the reference rows W, which never hold a row of X.
3 rarity-weighted best sibling (feats_sib), 7 fingerprints (feats_fp without tuple and splice), 5 Gaussian-copula scores (feats_lat), 5 joint tails (feats_tail), 5 rank neighbours (feats_rnn). Same formulas as there."""
import numpy as np, pandas as pd
import feats_fp as FP, feats_lat as FL, feats_rnn as FR
COLS = ['sb_best', 'sb_top5', 'sb_raw'] + FP.FP_COLS[:7] + FL.LAT_COLS + ['x_n', 'x_ll', 'x_lt', 'x_odd', 'x_miss'] + FR.RNN_COLS; N = len(COLS)


def _sib(P, X, step=256):  # P, X int codes, -1 = missing
    n, d = P.shape; idf = [-np.log((np.bincount(P[:, j][P[:, j] >= 0], minlength=max(P[:, j].max(), X[:, j].max()) + 2) + 1) / (n + 1)) for j in range(d)]; o = np.zeros((len(X), 3))
    w = np.column_stack([np.where(X[:, j] >= 0, idf[j][X[:, j]], 0.) for j in range(d)]).astype(np.float32); tot = np.maximum(w.sum(1), 1e-9)
    for a in range(0, len(X), step):
        x = X[a:a + step]; S = np.zeros((len(x), n), np.float32)
        for j in range(d): S += (P[None, :, j] == x[:, j, None]) * w[a:a + step, j, None]
        top = np.partition(S, n - 5, 1)[:, -5:] if n >= 5 else S; m = top.max(1); o[a:a + step] = np.c_[m / tot[a:a + step], top.mean(1) / tot[a:a + step], m]
    return o


def _lat(RN, XN):
    if RN.shape[1] < 2: return np.full((len(XN), 5), np.nan)
    k = RN.shape[1]; s = np.sort(RN, 0); Zr = np.column_stack([FL._z(s[:, j], RN[:, j]) for j in range(k)]); S = np.nan_to_num(np.corrcoef(Zr, rowvar=False), nan=0.); np.fill_diagonal(S, 1.); W = np.linalg.inv(np.linalg.cholesky(.9 * S + .1 * np.eye(k)))
    Z = np.column_stack([FL._z(s[:, j], XN[:, j]) for j in range(k)]); V = Z @ W.T; d2, s2 = (V ** 2).sum(1) / k, (Z ** 2).sum(1) / k; return np.c_[d2, s2, d2 / np.maximum(s2, 1e-9), np.abs(V).max(1), (np.abs(V) > 2).mean(1)]


def _tail(RN, XN):
    o = np.full((len(XN), 5), np.nan)
    if RN.shape[1] < 3: return o
    s, n = np.sort(RN, 0), len(RN); ev = lambda x: (lambda U: np.c_[U < .1, U > .9].astype(float))(np.column_stack([(np.searchsorted(s[:, j], x[:, j], 'left') + np.searchsorted(s[:, j], x[:, j], 'right')) / (2 * n) for j in range(s.shape[1])]))
    E = ev(RN); keep = (E.mean(0) > .02) & (E.mean(0) < .3); E = E[:, keep]
    if E.shape[1] < 3: return o
    p = E.mean(0); lam = ((E.T @ E + .5) / (n + 1)) / np.outer(p, p); np.fill_diagonal(lam, 1.); L, odd, link = np.log(lam), (lam < 1.).astype(float), (lam > 3.).astype(float); np.fill_diagonal(link, 0.); B = ev(XN)[:, keep]; ne = B.sum(1); lt = ((B @ L) * B).sum(1) / 2
    return np.c_[ne, lt / np.maximum(ne * (ne - 1) / 2, 1), lt, ((B @ odd) * B).sum(1) / 2, ((B @ link) * (1 - B)).sum(1)]


def _rnn(RN, RC, XN, XC, step=256):
    s = np.sort(RN, 0); P, E = (FR._ranks(s, v) if RN.shape[1] else np.zeros((len(v), 0), np.float32) for v in (RN, XN)); o = np.zeros((len(XN), 5))
    for a in range(0, len(XN), step):
        e, c = E[a:a + step], XC[a:a + step]; A = np.zeros((len(e), len(P)), np.float32); B = A.copy()
        for j in range(P.shape[1]): d = np.abs(P[None, :, j] - e[:, j, None]); A += np.minimum(d, .02) / .02; B += np.minimum(d, .003) / .003
        for j in range(RC.shape[1]): m = RC[None, :, j] != c[:, j, None]; A += m; B += m
        q = np.sort(np.partition(A, 1, 1)[:, :2], 1); o[a:a + step, :3] = np.c_[q, B.min(1)]
    ml, k = FR._pair(P, E); o[:, 3], o[:, 4] = ml, k; return o


def more(W, X, num, cat, seed, cap=2500):
    if len(W) > cap: W = W.iloc[np.sort(np.random.default_rng(seed).choice(len(W), cap, replace=False))]
    RN, XN = (np.nan_to_num(v[num].to_numpy(float)) if num else np.zeros((len(v), 0)) for v in (W, X)); RC, XC = (np.column_stack([v[c].cat.codes for c in cat]).astype(np.int64) if cat else np.zeros((len(v), 0), np.int64) for v in (W, X))
    A = pd.concat([W[num + cat], X[num + cat]], ignore_index=True); M = np.column_stack([A[c].cat.codes if c in cat else pd.factorize(A[c], use_na_sentinel=True)[0] for c in num + cat]).astype(np.int64)
    return np.column_stack([_sib(M[:len(W)], M[len(W):]), FP._one_fold(RN, RC + 1, XN, XC + 1, np.random.default_rng(seed), fast=True), _lat(RN, XN), _tail(RN, XN), _rnn(RN, RC, XN, XC)]).astype(np.float32)
