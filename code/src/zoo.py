"""Zoo of simple, seeded tabular generators (IDEAS A118): candidates for what G1..G9 are. Every kind is fitted on real rows only (RULES N1: own data from competition files), numerics snapped to the column's
own lattice (every generator's values sit on it, LESSONS F7). sample(kind, A, num, cat, rng, n) -> DataFrame with A's columns. No torch here."""
import numpy as np, pandas as pd
from scipy.stats import norm, beta as Beta
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from replicas import enc, to_frame, copula

KINDS = ['ind_boot', 'ind_kde', 'ind_norm', 'ind_hist10', 'ind_hist50', 'gc_emp', 'gc_interp', 'gc_beta', 'gc_norm', 'gc_jit', 'cart', 'cart_shuf', 'cart_big', 'cart_kde', 'rf', 'bn1', 'bn1_unif', 'bn2', 'noise05', 'noise20', 'noise_flip',
         'smote', 'mixup', 'knnmean', 'knndir', 'splice_fix', 'splice_row', 'splice_nn', 'swap15', 'swap40', 'gmm', 'gmm_diag', 'pca_gauss', 'mice_mean', 'mice_noise']


def lattice(v, tol=1.3e-6):
    """(origin, step) of the raw precision grid of a standardized column (6 decimals), or None. The step is refined by phase tracking: a start from small gaps is accurate to about 1e-6, so it is fitted on a short stretch first and
    then on stretches that double, which keeps the count of steps exact over the whole range (12-22: the one-shot fit lost the grid of most columns with more than about 700 levels)."""
    u = np.unique(v[np.isfinite(v)])
    if len(u) < 3: return None
    d = np.diff(u); d = np.sort(d[d > 3e-6]); best = None
    if not len(d): return None
    for s0 in dict.fromkeys(np.round(np.r_[d[:3], np.quantile(d, [.01, .02, .05, .1, .25, .5])], 9)):
        for m in (1, 2, 3, 4, 5):
            st = s0 / m
            if st < 6e-6 or (best and st <= best[1] * 1.001): continue
            c = u[np.argmin(np.abs(u - np.median(u)))]; w = 8 * st; ok = True
            while True:
                x = u[np.abs(u - c) <= w] - c; k = np.round(x / st); z = np.abs(x - k * st) <= max(2 * tol, .12 * st)
                if z.mean() < .9: ok = False; break
                q = k[z] != 0
                if q.any(): st = float((x[z][q] * k[z][q]).sum() / (k[z][q] ** 2).sum())
                if w >= u[-1] - u[0]: break
                w *= 2
            if not ok: continue
            x = u - c; e = x - np.round(x / st) * st; e -= np.median(e); share = np.mean(np.abs(e) <= tol)
            if share >= .985 and 2 * tol / st < .5: best = (float(c + np.median(x - np.round(x / st) * st)), st)
    return best


def finest(v, tol=1.6e-6):
    """(origin, step) of the FINEST precision of a column: the organizers round computed values to the source precision, i.e. to the most decimals found in the column, not to the grid most rows sit on (IDEAS A124). Starts from
    lattice() and divides the step by 2, 5, 10, .. until every real value is on it; None = finer than 6 decimals can show"""
    L = lattice(v)
    if L is None: return None
    u = np.unique(v[np.isfinite(v)])
    for m in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000):
        st = L[1] / m
        if st < 6e-6: return None
        e = (u - L[0]) - np.round((u - L[0]) / st) * st
        if np.mean(np.abs(e) <= tol + .02 * st) >= .9995: return (L[0], st)
    return None


def lattices(x_real, x_test):
    """lattice of a column from all rows of the table, the unlabeled test rows included (IDEAS A145: on the small source half it is lost in 27 of 404 columns). Candidates from the real rows alone and from real + test rows;
    kept: the coarsest one, made coarser by 2, 3, 5, 7 as long as all rows but 0.05 % stay on it; when the test rows leave every candidate, the one of the real rows"""
    x = np.r_[x_real, x_test]; x = x[np.isfinite(x)]; lr = finest(x_real); best = None
    for L in (lr, finest(x)):
        if L is None: continue
        o, st = L; k = np.round((x - o) / st)
        if np.mean(np.abs(x - o - k * st) <= 1.6e-6 + .02 * st) < .9995: continue
        go = True
        while go:
            go = False
            for m in (2, 3, 5, 7):
                res, n = np.unique(k % m, return_counts=True); q = int(n.argmax())
                if n[q] >= .9995 * len(k): o, st = o + res[q] * st, st * m; k = np.round((x - o) / st); go = True; break
        if best is None or st > best[1]: best = (float(o), float(st))
    if best is not None or lr is not None: return best if best is not None else lr
    # second rule: a digit grid (feats_heap.period) that a few real rows leave. Rounded values cannot leave it more often than real ones, so the test file, which holds the generators' rows, decides
    import feats_heap as FH
    per = FH.period(x_real, 0)
    if per is None: return None
    off = lambda v, st: float(np.mean(np.abs(v - per[1] - np.round((v - per[1]) / st) * st) > min(1.6e-6 + .03 * st, .5e-6 + .15 * st)))
    for m in (1, 2, 3, 4, 5, 10):
        st = per[0] / m
        if st < 4e-6: break
        if off(x_real, st) <= .03: return (float(per[1]), float(st)) if off(x_test, st) - off(x_real, st) <= .01 else None
    return None


def snap(B, M, iscat, lat=None):  # lat: {column index: lattice or None} of lattices(); without it the lattice of M
    for j in np.where(~iscat)[0]:
        u = np.unique(M[:, j]); L = finest(M[:, j]) if lat is None else lat[j]
        if len(u) <= 12: i = np.clip(np.searchsorted((u[1:] + u[:-1]) / 2, B[:, j]), 0, len(u) - 1); B[:, j] = u[i]
        elif L:  # a value that exists in M stays bit for bit; a lattice point next to an existing value takes that value (12-22: rounding alone moved 20 % of the copied cells by about 1e-6)
            x = B[:, j].copy(); y = np.round(L[0] + np.round((x - L[0]) / L[1]) * L[1], 6); i = np.clip(np.searchsorted(u, y), 1, len(u) - 1); w = np.where(np.abs(u[i - 1] - y) < np.abs(u[i] - y), u[i - 1], u[i]); y = np.where(np.abs(w - y) < .25 * L[1], w, y); B[:, j] = np.where(np.isin(x, u), x, y)
        else: B[:, j] = np.where(np.isin(B[:, j], u), B[:, j], np.round(B[:, j], 6))
    return B


def _seq(M, n, rng, iscat, order, leaf, how='value', trees=1):
    N, d = M.shape; out = np.zeros((n, d)); out[:, order[0]] = M[rng.integers(0, N, n), order[0]]
    for q in range(1, d):
        j, pr = order[q], order[:q]; y = M[:, j].astype(int) if iscat[j] else M[:, j]; pick = rng.integers(0, trees, n); v = np.zeros(n)
        for b in range(trees):
            bs = rng.integers(0, N, N) if trees > 1 else np.arange(N); T = (DecisionTreeClassifier if iscat[j] else DecisionTreeRegressor)(min_samples_leaf=leaf, random_state=b, max_features=None if trees == 1 else 'sqrt').fit(M[bs][:, pr], y[bs]); w = np.where(pick == b)[0]
            if not len(w): continue
            if how == 'mean' and not iscat[j]: v[w] = T.predict(out[w][:, pr]); continue
            lr, ls = T.apply(M[bs][:, pr]), T.apply(out[w][:, pr]); o = np.argsort(lr, kind='stable'); sl = lr[o]; lo, hi = np.searchsorted(sl, ls, 'left'), np.searchsorted(sl, ls, 'right'); v[w] = M[bs][o[lo + (rng.random(len(w)) * (hi - lo)).astype(int)], j]
            if not iscat[j] and how in ('kde', 'meannoise'):
                res = y[bs] - T.predict(M[bs][:, pr])
                v[w] = v[w] + rng.normal(0, 1, len(w)) * res.std() * .3 if how == 'kde' else T.predict(out[w][:, pr]) + rng.normal(0, 1, len(w)) * res.std()
        out[:, j] = v
    return out


def _bn(M, n, rng, iscat, k, unif):
    """Bayesian network on 10 quantile bins, greedy parents by mutual information; within a bin a real value or a uniform draw"""
    N, d = M.shape; B = np.zeros((N, d), int); E = []
    for j in range(d):
        if iscat[j]: B[:, j] = np.minimum(M[:, j].astype(int), 14); E.append(None)
        else: e = np.unique(np.quantile(M[:, j], np.linspace(0, 1, 11))); B[:, j] = np.clip(np.searchsorted(e, M[:, j], 'right') - 1, 0, max(len(e) - 2, 0)); E.append(e)
    def mi(a, b): c = np.zeros((a.max() + 1, b.max() + 1)); np.add.at(c, (a, b), 1); c /= N; return np.nansum(np.where(c > 0, c * np.log(c / (c.sum(1, keepdims=True) * c.sum(0, keepdims=True) + 1e-12) + 1e-12), 0))
    I = np.array([[mi(B[:, a], B[:, b]) if a != b else -1 for b in range(d)] for a in range(d)]); done = [int(rng.integers(d))]; par = {done[0]: []}
    while len(done) < d:
        rest = [j for j in range(d) if j not in par]; sc = I[np.ix_(rest, done)]; a = int(sc.max(1).argmax()); j = rest[a]; par[j] = [done[i] for i in np.argsort(-sc[a])[:k]]; done.append(j)
    S = np.zeros((n, d), int); V = np.zeros((n, d))
    for j in done:
        key = np.zeros(N, int); ks = np.zeros(n, int)
        for p in par[j]: key, ks = key * 16 + B[:, p], ks * 16 + S[:, p]
        o = np.argsort(key, kind='stable'); sk = key[o]; lo, hi = np.searchsorted(sk, ks, 'left'), np.searchsorted(sk, ks, 'right'); i = np.where(hi > lo, o[np.minimum(lo + (rng.random(n) * (hi - lo)).astype(int), N - 1)], rng.integers(0, N, n)); S[:, j] = B[i, j]; V[:, j] = M[i, j]
        if unif and not iscat[j]: e = E[j]; V[:, j] = e[S[:, j]] + rng.random(n) * (e[np.minimum(S[:, j] + 1, len(e) - 1)] - e[S[:, j]])
    return V


def variant(kind, M, iscat, ni, ci, sd, rng, n):
    """parametrised kinds 'family:a,b,..' for the second round (local grids around one generator)"""
    f, a = kind.split(':'); a = a.split(','); N, d = M.shape; boot = lambda j, m=n: M[rng.integers(0, N, m), j]; B = M[rng.integers(0, N, n)].copy()
    if f in ('ih', 'ip', 'iq', 'ig'):  # columns on their own: histogram (bins, dp noise), interpolated inverse ECDF, quantile bins, one-dimensional mixture
        for j in range(d):
            x = M[:, j]
            if iscat[j]:
                c = np.bincount(x.astype(int)).astype(float)
                if f == 'ih' and float(a[1]) > 0: c = np.maximum(c + rng.laplace(0, d / float(a[1]), len(c)), 0); c = c if c.sum() > 0 else c + 1
                B[:, j] = rng.choice(len(c), n, p=c / c.sum()); continue
            if f == 'ih':
                h, e = np.histogram(x, int(a[0])); h = h.astype(float)
                if float(a[1]) > 0: h = np.maximum(h + rng.laplace(0, d / float(a[1]), len(h)), 0); h = h if h.sum() > 0 else h + 1
                i = rng.choice(len(h), n, p=h / h.sum()); B[:, j] = e[i] + rng.random(n) * (e[1] - e[0])
            elif f == 'ip': B[:, j] = np.quantile(x, rng.random(n))
            elif f == 'iq': e = np.quantile(x, np.linspace(0, 1, int(a[0]) + 1)); i = rng.integers(0, int(a[0]), n); B[:, j] = e[i] + rng.random(n) * (e[i + 1] - e[i])
            else: from sklearn.mixture import GaussianMixture; B[:, j] = rng.permutation(GaussianMixture(int(a[0]), random_state=0, max_iter=50).fit(x[:, None]).sample(n)[0][:, 0])
    elif f == 'sw':  # share a[0] of the cells from another real row (r: one donor per row, c: a new donor per cell, b: a fixed block of columns, k: contiguous cut)
        q = float(a[0]); D = M[rng.integers(0, N, n)] if a[1] in 'rbk' else np.column_stack([boot(j) for j in range(d)]); m = rng.random((n, d)) < q
        if a[1] == 'b': m[:] = np.isin(np.arange(d), rng.permutation(d)[:max(1, round(q * d))])
        if a[1] == 'k': m = np.arange(d)[None] >= rng.integers(1, d, n)[:, None]
        B = np.where(m, D, B)
    elif f == 'seq':  # leaf, order (n natural, r reversed, s shuffled, c categoricals first, x numerics first, u by distinct values), trees
        nu = np.array([len(np.unique(M[:, j])) for j in range(d)]); o = {'n': np.arange(d), 'r': np.arange(d)[::-1], 's': rng.permutation(d), 'c': np.r_[ci, ni], 'x': np.r_[ni, ci], 'u': np.argsort(nu, kind='stable')}[a[1]].astype(int); B = _seq(M, n, rng, iscat, o, int(a[0]), 'value', int(a[2]))
    elif f == 'sm':  # smote: k, u per row / cell, categoricals (c copy, v vote of the neighbours, e either), numerics-only distance (n) or all (a)
        Z = M / sd if a[3] == 'a' or not len(ni) else M[:, ni] / sd[ni]; k = int(a[0]); i0 = rng.integers(0, N, n); nb = NearestNeighbors(n_neighbors=min(k + 1, N)).fit(Z).kneighbors(Z[i0], return_distance=False); j0 = nb[np.arange(n), rng.integers(1, nb.shape[1], n)]; u = rng.random((n, 1)) if a[1] == 'r' else rng.random((n, len(ni))); B = M[i0].copy()
        B[:, ni] = M[i0][:, ni] + u * (M[j0][:, ni] - M[i0][:, ni])
        for j in ci:
            if a[2] == 'v': B[:, j] = [np.bincount(M[w, j].astype(int)).argmax() for w in nb[:, 1:]]
            if a[2] == 'e': m = rng.random(n) < .5; B[m, j] = M[j0[m], j]
    elif f == 'nn':  # every cell from one of the k nearest rows
        Z = M / sd; k = int(a[0]); nb = NearestNeighbors(n_neighbors=min(k, N)).fit(Z).kneighbors(Z[rng.integers(0, N, n)], return_distance=False); B = M[nb[np.arange(n)[:, None], rng.integers(0, nb.shape[1], (n, d))], np.arange(d)[None]]
    elif f == 'nc':  # noise of a[0] sd, clipped to the real range, share a[1] of the categoricals redrawn
        lo, hi = M.min(0), M.max(0); B[:, ni] = np.clip(B[:, ni] + rng.normal(0, float(a[0]), (n, len(ni))) * sd[ni], lo[ni], hi[ni])
        for j in ci: m = rng.random(n) < float(a[1]); B[m, j] = boot(j)[m]
    elif f == 'gm':  # Gaussian mixture on standard scores, clipped to the real range: components, covariance f full / d diag / t tied / s spherical, categoricals m of a member row / o one-hot columns inside the mixture (argmax) / i independent
        from sklearn.mixture import GaussianMixture
        Z = (M[:, ni] - M[:, ni].mean(0)) / sd[ni]; H = [np.eye(int(M[:, j].max()) + 1)[M[:, j].astype(int)] for j in ci] if a[2] == 'o' else []; W = np.column_stack([Z] + H); g = GaussianMixture(min(int(a[0]), N // 5), covariance_type={'f': 'full', 'd': 'diag', 't': 'tied', 's': 'spherical'}[a[1]], reg_covar=1e-3, random_state=0, max_iter=60).fit(W); S, k = g.sample(n); q = rng.permutation(n); S, k = S[q], k[q]
        B[:, ni] = np.clip(S[:, :len(ni)] * sd[ni] + M[:, ni].mean(0), M[:, ni].min(0), M[:, ni].max(0)); c0 = len(ni)
        if a[2] == 'm': mem = g.predict(W); B[:, ci] = np.stack([M[rng.choice(np.where(mem == c)[0]) if (mem == c).any() else rng.integers(N)][ci] for c in k]) if len(ci) else B[:, ci]
        for j, h in zip(ci, H): B[:, j] = S[:, c0:c0 + h.shape[1]].argmax(1); c0 += h.shape[1]
        if a[2] == 'i':
            for j in ci: B[:, j] = boot(j)
    elif f == 'lc':  # latent class mixture: diagonal Gaussians and multinomials given the class, EM; classes, smoothing of the multinomials, numerics g Gaussian (clipped) / e copied from the class's rows, cell by cell
        Z = (M[:, ni] - M[:, ni].mean(0)) / sd[ni]; K = min(int(a[0]), N // 5); H = [np.eye(int(M[:, j].max()) + 1)[M[:, j].astype(int)] for j in ci]; W = np.column_stack([Z] + H); from sklearn.cluster import KMeans; P = np.eye(K)[KMeans(K, n_init=1, random_state=0).fit_predict(W)] * .9 + .1 / K; s0 = float(a[1])
        for it in range(60):
            w = P.sum(0) + 1e-9; mu = P.T @ Z / w[:, None]; va = np.maximum(P.T @ Z ** 2 / w[:, None] - mu ** 2, 1e-3); T = [(P.T @ h + s0 * h.mean(0)) / (w[:, None] + s0) for h in H]
            l = np.log(w / N) - .5 * (np.log(2 * np.pi * va)[None] + (Z[:, None] - mu[None]) ** 2 / va[None]).sum(2) + sum(h @ np.log(q + 1e-9).T for h, q in zip(H, T)); l -= l.max(1, keepdims=True); P = np.exp(l); P /= P.sum(1, keepdims=True)
        k = rng.choice(K, n, p=w / w.sum())
        if a[2] == 'g': B[:, ni] = np.clip((mu[k] + rng.normal(size=(n, len(ni))) * np.sqrt(va[k])) * sd[ni] + M[:, ni].mean(0), M[:, ni].min(0), M[:, ni].max(0))
        else:
            for c in np.unique(k): q = np.flatnonzero(k == c); B[np.ix_(q, ni)] = np.column_stack([M[rng.choice(N, len(q), p=P[:, c] / P[:, c].sum()), j] for j in ni]) if len(ni) else 0
        for j, q in zip(ci, T): c = np.cumsum(q / q.sum(1, keepdims=True), 1); B[:, j] = np.minimum((rng.random(n)[:, None] > c[k]).sum(1), q.shape[1] - 1)
    elif f == 'pb':  # Bayesian network with Laplace noise on its conditional counts (PrivBayes idea): bins, parents, epsilon (0 = no noise), edges q quantiles / w equal width
        if len(a) > 6 and int(a[6]) > 1: return np.concatenate([variant('pb:' + ','.join(a[:6] + ['1']), M, iscat, ni, ci, sd, rng, len(q)) for q in np.array_split(np.arange(n), int(a[6]))])[rng.permutation(n)]  # rows of several fits, each with its own shift of the category shares (IDEAS A163)
        nb, kp, eps = int(a[0]), int(a[1]), float(a[2]); Q = np.zeros((N, d), int); E, S = [], np.zeros((n, d), int)
        for j in range(d):
            if iscat[j]: Q[:, j] = M[:, j].astype(int); E.append(None); continue
            e = np.unique(np.quantile(M[:, j], np.linspace(0, 1, nb + 1))) if a[3] == 'q' else np.linspace(M[:, j].min(), M[:, j].max(), nb + 1); e = e if len(e) > 1 else np.r_[e, e + 1e-9]; Q[:, j] = np.clip(np.searchsorted(e, M[:, j], 'right') - 1, 0, len(e) - 2); E.append(e)
        L = Q.max(0) + 1; L = np.array([L[j] if E[j] is None else len(E[j]) - 1 for j in range(d)])
        def mi(x, y): c = np.zeros((L[x], L[y])); np.add.at(c, (Q[:, x], Q[:, y]), 1); c /= N; q = c.sum(1, keepdims=True) * c.sum(0, keepdims=True); return (c[c > 0] * np.log(c[c > 0] / q[c > 0])).sum()
        I = np.array([[mi(x, y) if x != y else -1 for y in range(d)] for x in range(d)]) if kp else None; done = [int(rng.integers(d))]; par = {done[0]: []}
        while len(done) < d:
            rest = [j for j in range(d) if j not in par]
            if kp: sc = I[np.ix_(rest, done)]; b = int(sc.max(1).argmax()); j = rest[b]; par[j] = [done[i] for i in np.argsort(-sc[b])[:kp]]
            else: j = rest[0]; par[j] = []
            done.append(j)
        def shift(c): l = float(a[4]) * np.log(np.maximum(c, 1e-6)) + float(a[5]) * rng.normal(size=(1, c.shape[1])); l = np.where(c > 0, np.exp(l - l.max(1, keepdims=True)), 0); return l / l.sum(1, keepdims=True)  # share^a[4] x lognormal noise a[5] (IDEAS A163: G8 flattens its categories by a random amount per column)
        for j in done:
            K = int(np.prod([L[p] for p in par[j]])) if par[j] else 1; key, ks = np.zeros(N, int), np.zeros(n, int)
            for p in par[j]: key, ks = key * L[p] + Q[:, p], ks * L[p] + S[:, p]
            c = np.zeros((K, L[j])); np.add.at(c, (key, Q[:, j]), 1); c = np.maximum(c + rng.laplace(0, 2 * d / eps, c.shape), 0) if eps else c; s = c.sum(1, keepdims=True); c = np.where(s > 0, c / np.maximum(s, 1e-12), 1 / L[j]); c = shift(c) if len(a) > 5 and iscat[j] else c; S[:, j] = np.minimum((rng.random(n)[:, None] > np.cumsum(c[ks], 1)).sum(1), L[j] - 1)
            B[:, j] = S[:, j] if iscat[j] else E[j][S[:, j]] + rng.random(n) * (E[j][S[:, j] + 1] - E[j][S[:, j]])
    elif f == 'dt':  # private tree of pairwise marginals (IDEAS A135): quantile bins, epsilon for the whole table (half links, half counts; written for a table of 2N rows, because a copy sees half of them), c = 1 restores the single-column marginals; 4th: power of (rows / columns / 150) on epsilon; 5th: number of trees the rows come from
        if len(a) > 4 and int(a[4]) > 1: return np.concatenate([variant('dt:' + ','.join(a[:4] + ['1'] + a[5:]), M, iscat, ni, ci, sd, rng, len(q)) for q in np.array_split(np.arange(n), int(a[4]))])[rng.permutation(n)]  # rows of several independent trees
        nb, eps = int(a[0]), float(a[1]) * ((2 * N / d / 150) ** float(a[3]) if len(a) > 3 else 1); Q, E = np.zeros((N, d), int), []
        for j in range(d):
            if iscat[j]: Q[:, j] = M[:, j].astype(int); E.append(None); continue
            if a[5:] == ['q']: s = np.sort(M[:, j]); Q[:, j] = np.minimum((np.searchsorted(s, M[:, j], 'left') + np.searchsorted(s, M[:, j], 'right')) / (2 * N) * nb, nb - 1).astype(int); E.append(np.linspace(0, 1, nb + 1)); continue  # bins of the mid rank
            e = np.unique(np.quantile(M[:, j], np.linspace(0, 1, nb + 1))); e = e if len(e) > 1 else np.r_[e, e + 1e-9]; Q[:, j] = np.clip(np.searchsorted(e, M[:, j], 'right') - 1, 0, len(e) - 2)
            if a[5:] == ['a']:  # IDEAS A147: a value with at least one bin's share of the rows has its own bin without width
                v, c = np.unique(M[:, j], return_counts=True); v = v[c >= N / nb]; v = v if len(v) < len(e) else v[:0]; lo, hi = np.r_[e[:-1], v], np.r_[e[1:], v]
                for q, x in enumerate(v): Q[M[:, j] == x, j] = len(e) - 1 + q
                E.append((lo, hi)); continue
            E.append(e)
        L = np.array([int(Q[:, j].max()) + 1 if E[j] is None else len(E[j][0]) if isinstance(E[j], tuple) else len(E[j]) - 1 for j in range(d)]); pm = [np.bincount(Q[:, j], minlength=L[j]) / N for j in range(d)]
        def joint(x, y): c = np.zeros((L[x], L[y])); np.add.at(c, (Q[:, x], Q[:, y]), 1); return c
        def mi(x, y): c = joint(x, y) / N; q = np.outer(pm[x], pm[y]); return (c[c > 0] * np.log2(c[c > 0] / q[c > 0])).sum()
        n2 = 2 * N; de = 2 / n2 * np.log2((n2 + 1) / 2) + (n2 - 1) / n2 * np.log2((n2 + 1) / (n2 - 1)); T = eps / 2 / (d - 1) / (2 * de); I = np.array([[mi(x, y) if x != y else 0. for y in range(d)] for x in range(d)]); done = [int(rng.integers(d))]; par = {done[0]: None}; S = np.zeros((n, d), int); S[:, done[0]] = rng.choice(L[done[0]], n, p=pm[done[0]])
        while len(done) < d:
            rest = [j for j in range(d) if j not in par]; sc = I[np.ix_(rest, done)] * T + rng.gumbel(size=(len(rest), len(done))); u, v = np.unravel_index(sc.argmax(), sc.shape); j, k = rest[u], done[v]; par[j] = k; done.append(j)
            c = np.maximum(joint(k, j) + rng.laplace(0, 4 * (d - 1) / eps / 2, (L[k], L[j])), 0) + 1e-9
            for _ in range(50 if a[2] == '1' else 0): c *= (pm[k] / np.maximum(c.sum(1), 1e-300))[:, None]; c *= pm[j] / np.maximum(c.sum(0), 1e-300)
            s = c.sum(1, keepdims=True); c = np.where(s > 0, c / np.maximum(s, 1e-300), pm[j]); S[:, j] = np.minimum((rng.random(n)[:, None] > np.cumsum(c[S[:, k]], 1)).sum(1), L[j] - 1)
        for j in range(d):
            if iscat[j]: B[:, j] = S[:, j]; continue
            e = E[j]
            if isinstance(e, tuple): B[:, j] = e[0][S[:, j]] + rng.random(n) * (e[1] - e[0])[S[:, j]]; continue
            if a[5:] == ['r']: s = np.sort(M[:, j]); e = np.searchsorted(s, e, 'left') / N; e[-1] = 1.  # rank positions of the bin edges
            B[:, j] = e[S[:, j]] + rng.random(n) * (e[S[:, j] + 1] - e[S[:, j]])
            if a[5:] in (['q'], ['r']): B[:, j] = np.quantile(M[:, j], np.clip(B[:, j], 0, 1))  # IDEAS A147: ranks mapped back, so a frequent value keeps its share
    elif f == 'rs':  # disclosure control: rank swapping (numerics move at most a[0] of the ranks, u uniform / g Gaussian step) and randomised categories (share a[1] redrawn from the column, m, or uniformly, u)
        for j in ni:
            s = np.sort(M[:, j]); lo, hi = np.searchsorted(s, B[:, j], 'left'), np.searchsorted(s, B[:, j], 'right'); k = lo + rng.random(n) * (hi - lo) + (rng.uniform(-1, 1, n) if a[2] == 'u' else rng.normal(size=n)) * float(a[0]) * N; k = np.abs(k); k = np.where(k >= N, 2 * N - 1 - k, k); B[:, j] = s[np.clip(k.astype(int), 0, N - 1)]
        for j in ci: m = rng.random(n) < float(a[1]); B[m, j] = boot(j)[m] if a[3] == 'm' else rng.integers(0, int(M[:, j].max()) + 1, m.sum())
    elif f == 'gi': B = copula(M, n, rng, a[0] == 'i', iscat)
    elif f == 'gc':  # empirical copula with the categories coded in order: c code, f frequency, r random, m mean of the first numeric, i categoricals independent; a[1]: e copied values, i interpolated numerics
        Z = M.copy(); inv = {}
        for j in ci:
            K = int(M[:, j].max()) + 1; c = np.bincount(M[:, j].astype(int), minlength=K); o = {'c': np.arange(K), 'f': np.argsort(-c, kind='stable'), 'r': rng.permutation(K), 'i': np.arange(K), 'm': np.argsort([M[M[:, j] == v, ni[0]].mean() if len(ni) and c[v] else 0 for v in range(K)], kind='stable')}[a[0]]; p = np.empty(K, int); p[o] = np.arange(K); Z[:, j] = p[M[:, j].astype(int)]; inv[j] = o
        B = copula(Z, n, rng, a[1] == 'i', iscat)
        for j in ci: B[:, j] = inv[j][B[:, j].astype(int)] if a[0] != 'i' else boot(j)
    else: raise ValueError(kind)
    return B


def sample(kind, A, num, cat, rng, n, lat=None):
    if ':' in kind: M, dec = enc(A, cat); iscat = np.array([c in cat for c in A.columns]); return to_frame(snap(variant(kind, M, iscat, np.where(~iscat)[0], np.where(iscat)[0], M.std(0) + 1e-9, rng, n), M, iscat, lat), A, cat, dec)
    M, dec = enc(A, cat); N, d = M.shape; iscat = np.array([c in cat for c in A.columns]); ni = np.where(~iscat)[0]; ci = np.where(iscat)[0]; sd = M.std(0) + 1e-9; B = M[rng.integers(0, N, n)].copy(); boot = lambda j: M[rng.integers(0, N, n), j]
    if kind.startswith('ind_'):
        for j in range(d):
            x = M[:, j]; B[:, j] = boot(j)
            if iscat[j]: continue
            if kind == 'ind_kde': B[:, j] += rng.normal(0, 1, n) * sd[j] * 1.06 * N ** -.2
            if kind == 'ind_norm': B[:, j] = rng.normal(x.mean(), sd[j], n)
            if kind[:8] == 'ind_hist': h, e = np.histogram(x, int(kind[8:])); i = rng.choice(len(h), n, p=h / h.sum()); B[:, j] = e[i] + rng.random(n) * (e[1] - e[0])
    elif kind.startswith('gc_'):
        if kind in ('gc_emp', 'gc_interp'): B = copula(M, n, rng, kind == 'gc_interp', iscat)
        else:
            U = np.zeros_like(M)  # categoricals as jittered cumulative-frequency intervals, numerics by the fitted marginal
            par = {}
            for j in range(d):
                x = M[:, j]
                if iscat[j] or kind == 'gc_jit': r = pd.Series(x); lo, hi = (r.rank(method='min') - 1).to_numpy() / N, r.rank(method='max').to_numpy() / N; U[:, j] = lo + rng.random(N) * (hi - lo)
                elif kind == 'gc_norm': U[:, j] = norm.cdf((x - x.mean()) / sd[j])
                else: a, b = x.min() - 1e-3 * sd[j], x.max() + 1e-3 * sd[j]; z = (x - a) / (b - a); m, v = z.mean(), z.var(); k = max(m * (1 - m) / v - 1, .1); par[j] = (m * k, (1 - m) * k, a, b); U[:, j] = Beta.cdf(z, m * k, (1 - m) * k)
            Z = norm.ppf(np.clip(U, 1e-4, 1 - 1e-4)); C = np.nan_to_num(np.corrcoef(Z, rowvar=False)) + 1e-6 * np.eye(d); u = norm.cdf(rng.multivariate_normal(np.zeros(d), C, n))
            for j in range(d):
                if iscat[j] or kind == 'gc_jit': B[:, j] = np.sort(M[:, j])[np.clip((u[:, j] * N).astype(int), 0, N - 1)]
                elif kind == 'gc_norm': B[:, j] = M[:, j].mean() + sd[j] * norm.ppf(u[:, j])
                else: a_, b_, a, b = par[j]; B[:, j] = a + (b - a) * Beta.ppf(u[:, j], a_, b_)
    elif kind in ('cart', 'cart_shuf', 'cart_big', 'cart_kde', 'rf', 'mice_mean', 'mice_noise'):
        order = np.arange(d) if kind != 'cart_shuf' else rng.permutation(d); B = _seq(M, n, rng, iscat, order, {'cart_big': 50, 'rf': 5}.get(kind, 5 if 'mice' not in kind else 20), {'cart_kde': 'kde', 'mice_mean': 'mean', 'mice_noise': 'meannoise'}.get(kind, 'value'), 10 if kind == 'rf' else 1)
    elif kind.startswith('bn'): B = _bn(M, n, rng, iscat, 2 if kind == 'bn2' else 1, kind.endswith('unif'))
    elif kind.startswith('noise'):
        B[:, ni] += rng.normal(0, {'noise05': .05, 'noise20': .2, 'noise_flip': .1}[kind], (n, len(ni))) * sd[ni]
        if kind == 'noise_flip':
            for j in ci: f = rng.random(n) < .1; B[f, j] = boot(j)[f]
    elif kind in ('smote', 'mixup', 'knnmean', 'knndir', 'splice_nn'):
        Z = M / sd; i0 = rng.integers(0, N, n); nb = NearestNeighbors(n_neighbors=min(6, N)).fit(Z).kneighbors(Z[i0], return_distance=False); B = M[i0].copy()
        if kind == 'knnmean': B[:, ni] = M[nb[:, :5]][:, :, ni].mean(1)
        elif kind == 'knndir': w = rng.dirichlet(np.ones(5), n); B[:, ni] = (M[nb[:, :5]][:, :, ni] * w[:, :, None]).sum(1)
        else:
            j0 = nb[np.arange(n), rng.integers(1, nb.shape[1], n)] if kind != 'mixup' else rng.integers(0, N, n); u = rng.random((n, 1))
            if kind == 'splice_nn': f = rng.random((n, d)) < .5; B = np.where(f, M[j0], B)
            else: B[:, ni] = M[i0][:, ni] + u * (M[j0][:, ni] - M[i0][:, ni]); f = rng.random((n, d)) < u; f[:, ni] = False; B = np.where(f, M[j0], B)
    elif kind == 'splice_fix': b = rng.permutation(d)[:max(1, d // 2)]; B[:, b] = M[rng.integers(0, N, n)][:, b]
    elif kind == 'splice_row': f = rng.random((n, d)) < .5; B = np.where(f, M[rng.integers(0, N, n)], B)
    elif kind.startswith('swap'):
        for j in range(d): f = rng.random(n) < int(kind[4:]) / 100; B[f, j] = boot(j)[f]
    elif kind.startswith('gmm') and len(ni) >= 1:
        from sklearn.mixture import GaussianMixture
        g = GaussianMixture(10, covariance_type='diag' if 'diag' in kind else 'full', reg_covar=1e-3, random_state=0, max_iter=50).fit(M[:, ni] / sd[ni]); S, lab = g.sample(n); B[:, ni] = S * sd[ni]; mem = g.predict(M[:, ni] / sd[ni])
        for k in np.unique(lab): w = np.where(lab == k)[0]; src = np.where(mem == k)[0]; src = src if len(src) else np.arange(N); B[np.ix_(w, ci)] = M[np.ix_(src[rng.integers(0, len(src), len(w))], ci)]
    elif kind == 'pca_gauss':
        Z = (M - M.mean(0)) / sd; _, s, Vt = np.linalg.svd(Z, full_matrices=False); k = max(1, int(np.searchsorted(np.cumsum(s ** 2) / (s ** 2).sum(), .8)) + 1); B = rng.normal(0, 1, (n, k)) * s[:k] / np.sqrt(N) @ Vt[:k] * sd + M.mean(0)
        for j in ci: B[:, j] = np.clip(np.round(B[:, j]), 0, len(dec[A.columns[j]]) - 1)
    return to_frame(snap(B, M, iscat, lat), A, cat, dec)
