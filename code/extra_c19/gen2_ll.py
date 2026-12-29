"""Log densities of a row under the identified generators as extra inputs of the in-table model (IDEAS A158). Reads finished files icl_gin2_<mode>_s<seed>_<t>.npz of src/gen2_dump.py and writes them with six more columns in front of the raw values:
m = independent histograms of 40 equal bins (the density of G8's recipe); the others are log ratios to independent columns: g1 (rank swapping: donors in rank windows, categories redrawn), g4 (sequential trees, leaf 20, natural order), g7 (latent class mixture minus m), g9 (tree of pairwise marginals with noise, mean of trees), re (sequential trees, leaf 10, random orders, mean: a stand-in for the density of real rows).
Every density is fitted on the reference rows of the side without the fold of the row (the folds of gen2_dump.py).
Run: <python> -P src/gen2_ll.py in=<folder> out=<folder> mode=cv seed=0 [jobs=3] [tables=]"""
import glob, os, sys, warnings
import numpy as np
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
from feats import assign_folds
lme = lambda A: np.logaddexp.reduce(A, 0) - np.log(len(A)); NAMES = ('m', 'g1', 'g4', 'g7', 'g9', 're')


def ranks(W, X): s = np.sort(W); return (np.searchsorted(s, X, 'left') + np.searchsorted(s, X, 'right')) / (2 * len(W))


def hist(W, X, isc, sd, bins=40):
    o = np.zeros(len(X))
    for j in range(W.shape[1]):
        if isc[j]: K = int(max(W[:, j].max(), X[:, j].max())) + 1; c = np.bincount(W[:, j].astype(int), minlength=K) + .5; o += np.log(c / c.sum())[X[:, j].astype(int)]; continue
        a, b = W[:, j].min(), W[:, j].max(); b = b if b > a else a + 1e-6; q = np.clip(((X[:, j] - a) / (b - a) * bins).astype(int), 0, bins - 1); c = np.bincount(np.clip(((W[:, j] - a) / (b - a) * bins).astype(int), 0, bins - 1), minlength=bins) + .2; o += np.log(c / c.sum() / ((b - a) / bins / sd[j]))[q] - 3. * ((X[:, j] < a) | (X[:, j] > b))
    return o


def swap(W, X, RW, RX, isc, w=.05, p=.15, eps=.02):
    N = len(W); S = np.zeros((len(X), N), np.float32)
    for j in range(W.shape[1]):
        if isc[j]: K = int(max(W[:, j].max(), X[:, j].max())) + 1; f = (np.bincount(W[:, j].astype(int), minlength=K) + .5) / (N + .5 * K); fx = f[X[:, j].astype(int)][:, None]; S += np.log((1 - p) * (X[:, j][:, None] == W[:, j][None]) / fx + p).astype(np.float32)
        else: r = RX[:, j][:, None]; l = np.maximum(np.minimum(r + w, 1) - np.maximum(r - w, 0), 1e-3); S += np.log((1 - eps) * (np.abs(r - RW[:, j][None]) <= w) / l + eps).astype(np.float32)
    return np.logaddexp.reduce(S, 1) - np.log(N)


def trees(W, X, RW, RX, isc, order, leaf, h=.08, al=2., rs=0):
    o = np.zeros(len(X)); N = len(W)
    for q in range(1, len(order)):
        j, pr = order[q], order[:q]; y = W[:, j].astype(int) if isc[j] else RW[:, j]; T = (DecisionTreeClassifier if isc[j] else DecisionTreeRegressor)(min_samples_leaf=leaf, random_state=rs).fit(W[:, pr], y); _, lw = np.unique(T.apply(W[:, pr]), return_inverse=True); u = np.unique(T.apply(W[:, pr])); lx = np.searchsorted(u, T.apply(X[:, pr])); n = np.bincount(lw)[lx]
        if isc[j]: K = int(max(W[:, j].max(), X[:, j].max())) + 1; f = (np.bincount(W[:, j].astype(int), minlength=K) + .5) / (N + .5 * K); c = np.zeros((len(u), K)); np.add.at(c, (lw, y), 1); v = X[:, j].astype(int); o += np.log((c[lx, v] + al * f[v]) / (n + al) / f[v]); continue
        s = np.sort(lw + .999 * np.clip(RW[:, j], 0, 1)); r = RX[:, j]; a, b = np.maximum(r - h, 0), np.minimum(r + h, 1); k = np.searchsorted(s, lx + .999 * b, 'right') - np.searchsorted(s, lx + .999 * a, 'left'); g = np.sort(RW[:, j]); e = np.maximum((np.searchsorted(g, b, 'right') - np.searchsorted(g, a, 'left')) / N, 1 / N); o += np.log((k + al * e) / (n + al) / e)
    return o


def latent(W, X, isc, sd, K=15, s0=1.):
    from sklearn.cluster import KMeans
    ni, ci = np.flatnonzero(~isc), np.flatnonzero(isc); mu0 = W[:, ni].mean(0); Z, Y = (W[:, ni] - mu0) / sd[ni], (X[:, ni] - mu0) / sd[ni]; Y = np.clip(Y, Z.min(0) - .5, Z.max(0) + .5) if len(ni) else Y; L = [int(max(W[:, j].max(), X[:, j].max())) + 1 for j in ci]; H = [np.eye(k)[W[:, j].astype(int)] for j, k in zip(ci, L)]; N = len(W); K = min(K, N // 5); P = np.eye(K)[KMeans(K, n_init=1, random_state=0).fit_predict(np.column_stack([Z] + H))] * .9 + .1 / K
    def ll(Z, codes): l = np.log(w / N) - .5 * (np.log(2 * np.pi * va)[None] + (Z[:, None] - mu[None]) ** 2 / va[None]).sum(2); return l + sum(np.log(q + 1e-4)[:, c].T for q, c in zip(T, codes))
    for _ in range(40):
        w = P.sum(0) + 1e-9; mu = P.T @ Z / w[:, None]; va = np.maximum(P.T @ Z ** 2 / w[:, None] - mu ** 2, 1e-3); T = [(P.T @ h + s0 * h.mean(0)) / (w[:, None] + s0) for h in H]; l = ll(Z, [W[:, j].astype(int) for j in ci]); l -= l.max(1, keepdims=True); P = np.exp(l); P /= P.sum(1, keepdims=True)
    return np.logaddexp.reduce(ll(Y, [X[:, j].astype(int) for j in ci]), 1)


def private(W, X, RW, RX, isc, rng, bins=20, m=6):
    N, d = W.shape; Q, V = np.zeros((N, d), int), np.zeros((len(X), d), int)
    if d < 2: return np.zeros(len(X))
    for j in range(d):
        if isc[j]: Q[:, j], V[:, j] = W[:, j].astype(int), X[:, j].astype(int); continue
        e = np.unique(np.quantile(W[:, j], np.linspace(0, 1, bins + 1))); e = e if len(e) > 1 else np.r_[e, e + 1e-9]; Q[:, j], V[:, j] = (np.clip(np.searchsorted(e, x[:, j], 'right') - 1, 0, len(e) - 2) for x in (W, X))
    L = np.maximum(Q.max(0), V.max(0)) + 1; pm = [(np.bincount(Q[:, j], minlength=L[j]) + .5) / (N + .5 * L[j]) for j in range(d)]; n2 = 2 * N; eps = .8 * (n2 / d / 150); de = 2 / n2 * np.log2((n2 + 1) / 2) + (n2 - 1) / n2 * np.log2((n2 + 1) / (n2 - 1)); te = eps / 2 / (d - 1) / (2 * de); J = {}
    for a in range(d):
        for b in range(a): c = np.zeros((L[a], L[b])); np.add.at(c, (Q[:, a], Q[:, b]), 1); J[a, b] = c
    I = np.zeros((d, d))
    for (a, b), c in J.items(): q = c / N; k = q > 0; I[a, b] = I[b, a] = (q[k] * np.log2(q[k] / np.outer(q.sum(1), q.sum(0))[k])).sum()
    o = []
    for _ in range(m):
        done, rest, l = [int(rng.integers(d))], None, np.zeros(len(X)); rest = [j for j in range(d) if j != done[0]]
        while rest:
            s = I[np.ix_(rest, done)] * te + rng.gumbel(size=(len(rest), len(done))); u, v = np.unravel_index(s.argmax(), s.shape); j, k = rest[u], done[v]; done.append(rest.pop(u)); a, b = max(j, k), min(j, k); c = np.maximum(J[a, b] + rng.laplace(0, 4 * (d - 1) / eps / 4, J[a, b].shape), 0) + 1e-9
            for _ in range(20): c *= (pm[a] / np.maximum(c.sum(1), 1e-300))[:, None]; c *= pm[b] / np.maximum(c.sum(0), 1e-300)
            l += np.log((c[V[:, a], V[:, b]] + .02 * pm[a][V[:, a]] * pm[b][V[:, b]]) / (1.02 * pm[a][V[:, a]] * pm[b][V[:, b]]))
        o.append(l)
    return lme(np.array(o))


def score(W, X, isc, rng):
    """six columns for the rows X, densities fitted on W; categories are codes >= 0, numerics finite"""
    sd = W.std(0) + 1e-9; d = W.shape[1]; RW, RX = (np.column_stack([ranks(W[:, j], A[:, j]) for j in range(d)]) for A in (W, X)); m = hist(W, X, isc, sd)
    return np.column_stack([m, np.concatenate([swap(W, X[i], RW, RX[i], isc) for i in np.array_split(np.arange(len(X)), max(1, len(X) // 500))]), trees(W, X, RW, RX, isc, np.arange(d), 20), latent(W, X, isc, sd) - m, private(W, X, RW, RX, isc, rng), lme(np.array([trees(W, X, RW, RX, isc, rng.permutation(d), 10, rs=k) for k in range(4)]))]).astype(np.float32)


def one(f, out, seed):
    warnings.filterwarnings('ignore'); t = os.path.basename(f)[:-4].split('_')[-1]; g = os.path.join(out, os.path.basename(f))
    if os.path.exists(g): return
    z = dict(np.load(f)); num, cat = C.load(t)[2:]; d = len(num) + len(cat); isc = np.array([c in cat for c in num + cat])
    for s in (0, 1):
        X, y, T = z[f'rx{s}'], z[f'ry{s}'], z[f'rt{s}']; B = X[y == 0]; n = [int((y == k).sum()) for k in range(int(y.max()) + 1)]; med = np.nan_to_num(np.nanmedian(B[:, -d:], 0)); R = [np.where(np.isfinite(A[:, -d:]), A[:, -d:], med).astype(float) for A in (X, T)]
        for A in R: A[:, isc] = np.maximum(A[:, isc], 0)
        fold = [np.concatenate([assign_folds(n[0], 5, seed + 9)] + [assign_folds(n[k], 5, seed + 29 + k) for k in range(1, len(n)) if n[k]]), assign_folds(len(T), 5, seed + 2)]; assert (np.diff(y) >= 0).all() and len(fold[0]) == len(X); O = [np.zeros((len(A), len(NAMES)), np.float32) for A in R]
        for k in range(5):
            W = R[0][:n[0]][fold[0][:n[0]] != k]; i = [np.flatnonzero(q == k) for q in fold]; S = score(W, np.concatenate([R[0][i[0]], R[1][i[1]]]), isc, np.random.default_rng(seed * 100 + k)); O[0][i[0]], O[1][i[1]] = S[:len(i[0])], S[len(i[0]):]
        assert all(np.isfinite(o).all() for o in O); z[f'rx{s}'], z[f'rt{s}'] = np.column_stack([X[:, :-d], O[0], X[:, -d:]]), np.column_stack([T[:, :-d], O[1], T[:, -d:]])
    np.savez_compressed(g, **z)


if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[1:]); os.makedirs(kw['out'], exist_ok=True); F = sorted(glob.glob(os.path.join(kw['in'], f"icl_gin2_{kw['mode']}_s{kw['seed']}_*.npz"))); F = [f for f in F if 'tables' not in kw or os.path.basename(f)[:-4].split('_')[-1] in kw['tables'].split(',')]; Parallel(n_jobs=int(kw.get('jobs', 3)))(delayed(one)(f, kw['out'], int(kw['seed'])) for f in F); print(len(F), 'files ->', kw['out'])
