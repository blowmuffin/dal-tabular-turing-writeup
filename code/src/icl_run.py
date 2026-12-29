"""In-context features, step 2 (GPU; python with torch and tabicl): TabICLv2 on the matrices of src/icl_dump.py (IDEAS A111 / A113).
Pretrained model (RULES N2): tabicl==2.2.1 (BSD-3-Clause), checkpoints tabicl-classifier-v2-20260212.ckpt and tabicl-regressor-v2-20260212.ckpt (BSD-3-Clause, Hugging Face jingang/TabICL, 2026-02-12).
Every reference row is scored by the one model that did not see it. Every T row is scored by all models of a task; the output keeps all of them, so that src/feats_icl.py can take one model per row (same treatment as the
reference rows) or the mean. cond: L = -log density of the observed value given the rest of the row, pit = its position in the predicted distribution (numeric columns).
Run: <python> -P src/icl_run.py mode=<cv|test> seed=<s> [arms=ssl,rep,cond] [ens=4] [cens=1] [maxn=6000] [tables=...] [budget=<min>]  -> cache/icl_<arm>_<mode>_s<seed>_<table>.npz"""
import os, sys, time, warnings
import numpy as np, torch
from tabicl import TabICLClassifier, TabICLRegressor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from base_model import check
warnings.filterwarnings('ignore')
kw = dict(a.split('=') for a in sys.argv[1:]); mode, seed, ens, cens, maxn = kw['mode'], int(kw['seed']), int(kw.get('ens', 4)), int(kw.get('cens', 1)), int(kw.get('maxn', 6000)); dev = kw.get('device', 'cuda')
CACHE = os.environ.get('TT_CACHE', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cache')); AL = np.linspace(0.02, 0.98, 25); H = 0.03; IN = {'gen': 'gin', 'gen2': 'gin2', 'gen2f': 'gin2'}


def fill(X, ref):
    m = np.nan_to_num(np.nanmedian(np.where(np.isfinite(ref), ref, np.nan), 0)); return np.where(np.isfinite(X), X, m).astype(np.float32)


def even(X, y, cap, rng): i = np.concatenate([np.where(y == 0)[0]] + [rng.permutation(np.where(y == c)[0])[:cap] for c in np.unique(y) if c]); return X[i], y[i]  # all real rows, at most cap rows per copy


def clf(X, y, Qs, nc, n, rng):  # class probabilities for each query block, classes 0..nc-1
    if len(X) > maxn: i = np.concatenate([rng.permutation(np.where(y == c)[0])[:max(20, int(round(maxn * (y == c).mean())))] for c in np.unique(y)]); X, y = X[i], y[i]
    m = check(TabICLClassifier(n_estimators=n, random_state=seed, device=dev).fit(X, y)); P = m.predict_proba(np.concatenate(Qs)); full = np.zeros((len(P), nc), np.float32); full[:, m.classes_.astype(int)] = P; return np.split(full, np.cumsum([len(q) for q in Qs])[:-1])


def column(A, ya, Q, yq, iscat, rng):  # -log density and position of yq given Q
    u = np.unique(ya); pit = np.full(len(yq), np.nan, np.float32)
    if len(u) < 2: return np.where(yq == u[0], 0, 9.2).astype(np.float32), pit
    if iscat or len(u) <= 10:
        if len(u) > 10: v, k = np.unique(ya, return_counts=True); keep = v[np.argsort(-k, kind='stable')[:9]]; ya, yq = np.where(np.isin(ya, keep), ya, -99), np.where(np.isin(yq, keep), yq, -99)
        cl, yi = np.unique(ya, return_inverse=True); m = check(TabICLClassifier(n_estimators=cens, random_state=seed, device=dev).fit(A, yi)); P = m.predict_proba(Q); j = np.searchsorted(cl, yq); j = np.minimum(j, len(cl) - 1); ok = cl[j] == yq
        return -np.log(np.clip(np.where(ok, P[np.arange(len(j)), j], 1e-6), 1e-6, 1)).astype(np.float32), pit
    s = np.sort(ya); r = lambda v: (np.searchsorted(s, v, 'left') + np.searchsorted(s, v, 'right') + 1) / (2 * len(s) + 2); a, q = r(ya), r(yq)
    m = check(TabICLRegressor(n_estimators=cens, random_state=seed, device=dev).fit(A, a)); z = np.sort(np.asarray(m.predict(Q, output_type='quantiles', alphas=list(AL))).reshape(len(Q), -1), 1)
    return -np.log(np.exp(-0.5 * ((z - q[:, None]) / H) ** 2).mean(1) / H + 1e-3).astype(np.float32), ((z < q[:, None]).mean(1) + (z <= q[:, None]).mean(1)).astype(np.float32) / 2


def run(t, arm):
    if arm == 'gen2f':  # IDEAS A134: T rows only, no folds: every model reads all copies of one side and the whole other half of the real rows
        z = np.load(os.path.join(CACHE, f'icl_gin2_{mode}_s{seed}_{t}.npz')); rng = np.random.default_rng(seed + 277 + int(t[1:])); nk = len(z['names']) + 1; PT = np.zeros((2, 1, len(z['tid']), nk), np.float32)
        for s in (0, 1): X, y = even(fill(z[f'rx{s}'], z[f'rx{s}']), z[f'ry{s}'], int(kw.get('cap', 10 ** 6)), rng); PT[s, 0] = clf(X, y, [fill(z[f'rt{s}'], z[f'rx{s}'])], nk, ens, rng)[0]
        return dict(PT=PT, names=z['names'])
    if arm in ('gen', 'gen2'):  # copies of src/gen_dump.py (IDEAS A125): same scheme as `rep`; gen2 = src/gen2_dump.py (A131): the real class is the half that is NOT the source of the copies
        z = np.load(os.path.join(CACHE, f'icl_{IN[arm]}_{mode}_s{seed}_{t}.npz')); rng = np.random.default_rng(seed + 177 + int(t[1:])); nk, kr = len(z['names']) + 1, int(z['krep']); PR, PT = np.zeros((len(z['half']), nk), np.float32), np.zeros((2, kr, len(z['tid']), nk), np.float32)
        for s in (0, 1):
            X, y, f = fill(z[f'rx{s}'], z[f'rx{s}']), z[f'ry{s}'], z[f'rf{s}']; Q = fill(z[f'rt{s}'], z[f'rx{s}']); idx = np.where(z['half'] == ((s == 0) if arm == 'gen' else (s == 1)))[0]; nr = len(idx)
            for k in range(kr): h = np.where(f[:nr] == k)[0]; PR[idx[h]], PT[s, k] = clf(X[f != k], y[f != k], [X[h], Q], nk, ens, rng)
        return dict(PR=PR, PT=PT, names=z['names'])
    z = np.load(os.path.join(CACHE, f'icl_in_{mode}_s{seed}_{t}.npz')); rng = np.random.default_rng(seed + 77 + int(t[1:])); R, T = fill(z['R'], z['R']), fill(z['T'], z['R']); fr = z['fr']; K = int(fr.max()) + 1
    if arm == 'ssl':
        PR, PT = np.zeros((len(R), 5), np.float32), np.zeros((K, len(T), 5), np.float32)
        for k in range(K): PR[fr == k], PT[k] = clf(fill(z[f'sx{k}'], z['R']), z[f'sy{k}'], [R[fr == k], T], 5, ens, rng)
        return dict(PR=PR, PT=PT)
    if arm == 'rep':
        kr = int(z['krep']); PR, PT = np.zeros((len(R), 9), np.float32), np.zeros((2, kr, len(T), 9), np.float32)
        for s in (0, 1):
            X, y, f = fill(z[f'rx{s}'], z[f'rx{s}']), z[f'ry{s}'], z[f'rf{s}']; Q = fill(z[f'rt{s}'], z[f'rx{s}']); idx = np.where(z['half'] == (s == 0))[0]; nr = len(idx)
            for k in range(kr): h = np.where(f[:nr] == k)[0]; PR[idx[h]], PT[s, k] = clf(X[f != k], y[f != k], [X[h], Q], 9, ens, rng)
        return dict(PR=PR, PT=PT)
    p, nc = R.shape[1], int(z['ncat']); LR, UR = (np.full((len(R), p), np.nan, np.float32) for _ in range(2)); LT, UT = (np.full((K, len(T), p), np.nan, np.float32) for _ in range(2))
    for k in range(K):
        i = np.where(fr != k)[0]; i = i[rng.permutation(len(i))[:maxn]]; h = np.where(fr == k)[0]; Q = np.concatenate([R[h], T])
        for j in range(p if p > 1 else 0): o = np.arange(p) != j; L, u = column(R[i][:, o], R[i, j], Q[:, o], Q[:, j], j >= p - nc, rng); LR[h, j], LT[k, :, j], UR[h, j], UT[k, :, j] = L[:len(h)], L[len(h):], u[:len(h)], u[len(h):]
    return dict(LR=LR, LT=LT, UR=UR, UT=UT)


if __name__ == '__main__':
    t0 = time.time(); budget = float(kw.get('budget', 1e9)) * 60
    for arm in kw.get('arms', 'ssl,rep,cond').split(','):
        for t in kw['tables'].split(',') if 'tables' in kw else [f'T{i:02d}' for i in range(1, 39)]:
            dst = os.path.join(CACHE, f'icl_{arm}_{mode}_s{seed}_{t}.npz')
            if os.path.exists(dst) or not os.path.exists(os.path.join(CACHE, f'icl_{IN.get(arm, "in")}_{mode}_s{seed}_{t}.npz')): continue
            if time.time() - t0 > budget: print('budget reached before', arm, t); raise SystemExit
            t1 = time.time(); np.savez_compressed(dst, **run(t, arm)); print(arm, t, '%.1f s' % (time.time() - t1), flush=True)
    print('done %.1f min' % ((time.time() - t0) / 60))
