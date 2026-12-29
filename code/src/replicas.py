"""Our own simple generators (IDEAS A20/A34), torch-free and seeded: Gaussian copula with empirical marginals
(values from the real grid or interpolated), sequential CART sampling (synthpop style), Gaussian noise on
bootstrapped rows, Gaussian mixture on the numeric block, low-rank reconstruction. Input: real rows only.
Allowed by RULES N1 (synthetic data generated from the competition files); documented here."""
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.mixture import GaussianMixture


def levels(x):
    """levels by count, equal counts in order of appearance. value_counts() of pandas 3 gives the same order, that of pandas 2 (Kaggle) another one for equal counts: codes written there were decoded with exchanged levels here (IDEAS A194)"""
    k = np.asarray(pd.unique(x), dtype=object); u, n = np.unique(x.to_numpy(str), return_counts=True); return k[np.argsort(-n[np.searchsorted(u, k.astype(str))], kind='stable')]


def enc(A, cat):
    """numeric matrix view: categoricals as frequency-ordered integer codes; returns matrix and decoders."""
    M = np.zeros((len(A), A.shape[1])); dec = {}
    for i, c in enumerate(A.columns):
        if c in cat:
            lv = levels(A[c].astype(str)); mp = {v: k for k, v in enumerate(lv)}
            M[:, i] = A[c].astype(str).map(mp).to_numpy(); dec[c] = lv
        else:
            M[:, i] = A[c].to_numpy(float)
    return M, dec
def to_frame(M, A, cat, dec):
    F = pd.DataFrame(index=range(len(M)))
    for i, c in enumerate(A.columns):
        if c in cat:
            F[c] = pd.Categorical(dec[c][np.clip(np.round(M[:, i]).astype(int), 0, len(dec[c]) - 1)], categories=A[c].cat.categories)
        else:
            F[c] = np.round(M[:, i], 6)
    return F
def copula(M, n, rng, cont, iscat):
    N = len(M); U = (pd.DataFrame(M).rank(method='average').to_numpy() - 0.5) / N
    Z = norm.ppf(U); Cm = np.corrcoef(Z, rowvar=False); Cm = np.nan_to_num(Cm) + 1e-6 * np.eye(M.shape[1])
    S = rng.multivariate_normal(np.zeros(M.shape[1]), Cm, n); Us = norm.cdf(S); out = np.zeros_like(S)
    for j in range(M.shape[1]):
        s = np.sort(M[:, j])
        if cont and not iscat[j]: out[:, j] = np.interp(Us[:, j], (np.arange(N) + 0.5) / N, s)
        else: out[:, j] = s[np.clip((Us[:, j] * N).astype(int), 0, N - 1)]
    return out
def cart(M, n, rng, iscat):
    N, d = M.shape; out = np.zeros((n, d)); out[:, 0] = M[rng.integers(0, N, n), 0]
    for j in range(1, d):
        T = (DecisionTreeClassifier if iscat[j] else DecisionTreeRegressor)(min_samples_leaf=5, random_state=0)
        y = M[:, j].astype(int) if iscat[j] else M[:, j]
        T.fit(M[:, :j], y); lr = T.apply(M[:, :j]); ls = T.apply(out[:, :j])
        order = np.argsort(lr, kind='stable'); sl = lr[order]
        lo = np.searchsorted(sl, ls, 'left'); hi = np.searchsorted(sl, ls, 'right')
        out[:, j] = M[order[lo + (rng.random(n) * (hi - lo)).astype(int)], j]
    return out
def make(kind, A, num, cat, rng, n):
    M, dec = enc(A, cat); iscat = np.array([c in cat for c in A.columns]); ni = np.where(~iscat)[0]
    if kind == 'gc_grid': return to_frame(copula(M, n, rng, False, iscat), A, cat, dec)
    if kind == 'gc_cont': return to_frame(copula(M, n, rng, True, iscat), A, cat, dec)
    if kind == 'cart': return to_frame(cart(M, n, rng, iscat), A, cat, dec)
    B = M[rng.integers(0, len(M), n)].copy(); sd = M[:, ni].std(0) + 1e-9
    if kind == 'noise05': B[:, ni] += rng.normal(0, 0.05, (n, len(ni))) * sd
    if kind == 'noise30': B[:, ni] += rng.normal(0, 0.30, (n, len(ni))) * sd
    if kind == 'gmm' and len(ni) >= 2:
        g = GaussianMixture(min(10, max(2, len(M) // 200)), covariance_type='full', reg_covar=1e-4, random_state=0).fit(M[:, ni])
        B[:, ni] = g.sample(n)[0][rng.permutation(n)]
    if kind == 'clip':  # min-max scaling, noise, clipping back to the range (G7 candidate)
        lo, hi = M[:, ni].min(0), M[:, ni].max(0); B[:, ni] = np.clip(B[:, ni] + rng.normal(0, 0.15, (n, len(ni))) * (hi - lo), lo, hi)
    if kind == 'shrink':  # pulled to the centre, most common level over-used (G3 candidate)
        mu = M[:, ni].mean(0); B[:, ni] = mu + 0.66 * (B[:, ni] - mu) + rng.normal(0, 0.05, (n, len(ni))) * sd
        for j in np.where(iscat)[0]: B[rng.random(n) < 0.14, j] = 0
    if kind == 'wide':  # heavy-tailed noise (G6 candidate)
        B[:, ni] += rng.standard_t(3, (n, len(ni))) * 2.0 * sd
    if kind == 'smote' and len(ni) >= 1:  # point between a row and one of its five nearest rows (G5 candidate)
        from sklearn.neighbors import NearestNeighbors
        Z = (M[:, ni] - M[:, ni].mean(0)) / sd; i0 = rng.integers(0, len(M), n)
        nb = NearestNeighbors(n_neighbors=min(6, len(M))).fit(Z).kneighbors(Z[i0], return_distance=False)
        j0 = nb[np.arange(n), rng.integers(1, nb.shape[1], n)]; u = rng.random((n, 1))
        B = M[i0].copy(); B[:, ni] = M[i0][:, ni] + u * (M[j0][:, ni] - M[i0][:, ni])
    if kind == 'indep':  # every column drawn on its own
        for j in range(M.shape[1]): B[:, j] = M[rng.integers(0, len(M), n), j]
    if kind == 'pca' and len(ni) >= 3:
        X = (B[:, ni] - M[:, ni].mean(0)) / sd; Xr = (M[:, ni] - M[:, ni].mean(0)) / sd
        _, _, Vt = np.linalg.svd(Xr - Xr.mean(0), full_matrices=False); k = max(1, len(ni) // 2)
        B[:, ni] = (X @ Vt[:k].T @ Vt[:k]) * sd + M[:, ni].mean(0)
    return to_frame(B, A, cat, dec)
