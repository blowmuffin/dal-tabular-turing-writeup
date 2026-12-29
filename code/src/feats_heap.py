"""Digit habits (IDEAS A124). Real numeric columns heap on round raw values (whole numbers, halves, tens) and keep one precision in nearly all rows; a generator that computes new values lands on the fine grid at random.
Per column: the spectrum of the real values (FFT of the 6-decimal histogram) gives candidate periods; the period whose phase histogram predicts held-out real rows best (mean log ratio to a flat phase) is kept. A value scores
log(real share of its phase bin / flat share); values that are atoms of the column (share >= 2 %) score 0, the value-count features cover them. The period comes from the whole reference, the phase histogram from the
reference without the row's own fold (folds of b2.build). No label enters. h_sum = sum over columns, h_min = worst column, h_off = columns with a clearly rare phase, h_new = the sum over cells whose value the reference lacks."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

HEAP_COLS = ['h_sum', 'h_min', 'h_off', 'h_new']


def _atoms(x, q=.02): v, n = np.unique(x, return_counts=True); return v[n >= q * len(x)]
def _bins(st): return int(np.clip(round(st / 6e-6), 2, 40))


def _phase(x, st, c, nb):  # bins centred on the grid point, so that rounding noise does not split a peak
    return (np.floor(((x - c) / st + .5 / nb) % 1 * nb)).astype(int) % nb


def _hist(x, st, c, nb, a=1.): return (np.bincount(_phase(x, st, c, nb), minlength=nb) + a) / (len(x) + a * nb) * nb


def period(x, seed=0, top=12):
    """(step, centre, mean log ratio on held-out real values) or None"""
    x = x[np.isfinite(x)]; x = x[~np.isin(x, _atoms(x))]
    if len(x) < 150 or len(np.unique(x)) < 25: return None
    lo, hi = np.quantile(x, [.02, .98]); y = x[(x >= lo) & (x <= hi)]; iqr = np.subtract(*np.quantile(x, [.75, .25]))
    if hi - lo < 1e-3 or iqr <= 0: return None
    n = int(2 ** np.ceil(np.log2((hi - lo) * 1e6 + 2))); n = min(n, 2 ** 24); w = 1e-6 * max(1, (hi - lo) * 1e6 / (2 ** 24 - 2)); h = np.bincount(np.round((y - lo) / w).astype(int), minlength=n)[:n].astype(np.float32); P = np.abs(np.fft.rfft(h)) / len(y); f0 = 1 / (n * w)
    a, b = int(np.ceil(12 / iqr / f0)), int(min(len(P) - 2, 1 / 5e-6 / f0))
    if b <= a + 10: return None
    Q = P[a:b]; thr = max(.12, 5 / np.sqrt(len(y))); pk = np.flatnonzero((Q[1:-1] >= Q[:-2]) & (Q[1:-1] >= Q[2:]) & (Q[1:-1] > thr)) + 1
    if not len(pk): return None
    cand = set(pk[np.argsort(-Q[pk])[:top]]) | set(pk[:top]); p = np.random.default_rng(seed).permutation(len(x)); u, v = x[p[::2]], x[p[1::2]]; best = None; amp = lambda f: np.abs(np.exp(2j * np.pi * f * y).mean())
    for q in cand:
        f = (a + q) * f0; d = f0
        for _ in range(12):  # refine: the spectrum resolves 1/range only
            g = [f - d, f, f + d]; f = g[int(np.argmax([amp(z) for z in g]))]; d /= 2
        for m in (1, 2, 5, 10):
            st = m / f
            if st > iqr / 12: continue
            nb = _bins(st); c = (np.angle(np.exp(2j * np.pi * y / st).mean()) / (2 * np.pi) * st) if m == 1 else None
            if c is None: z = np.exp(2j * np.pi * f * y).mean(); c = np.angle(z) / (2 * np.pi) / f
            g = .5 * (np.log(_hist(u, st, c, nb))[_phase(v, st, c, nb)].mean() + np.log(_hist(v, st, c, nb))[_phase(u, st, c, nb)].mean())
            if best is None or g > best[2] + 1e-3: best = (st, c, float(g))
    return best if best and best[2] > .05 else None


def cell_scores(F, X, num, per):
    """log ratio per cell (rows x columns with a period), and whether the value is new to F"""
    S, N = [], []
    for c in num:
        if per.get(c) is None: continue
        st, ce, _ = per[c]; r, x = F[c].to_numpy(float), X[c].to_numpy(float); at = _atoms(r); nb = _bins(st); h = np.log(_hist(r[~np.isin(r, at)], st, ce, nb)); S.append(np.where(np.isin(x, at), 0., h[_phase(x, st, ce, nb)])); N.append(~np.isin(x, r))
    return (np.column_stack(S), np.column_stack(N)) if S else (np.zeros((len(X), 0)), np.zeros((len(X), 0), bool))


def summary(S, N):
    if not S.shape[1]: return np.full((len(S), 4), np.nan)
    return np.column_stack([S.sum(1), S.min(1), (S < -1.5).sum(1), (S * N).sum(1)])


def addon(t, mode, seed):
    import pandas as pd
    from feats import assign_folds
    from feats_ssl import split
    path = os.path.join(C.CACHE, f'b2heap_{mode}_s{seed}_{t}.parquet')
    if os.path.exists(path): return pd.read_parquet(path)
    sp = split(t, mode, seed)
    if sp is None: return None
    R, T, num, cat = sp; per = {c: period(R[c].to_numpy(float), seed) for c in num}; fr, ft = assign_folds(len(R), 5, seed + 1000), assign_folds(len(T), 5, seed + 1002); VR, VT = np.full((len(R), 4), np.nan), np.full((len(T), 4), np.nan)
    for k in range(5): F = R[fr != k]; VR[fr == k], VT[ft == k] = summary(*cell_scores(F, R[fr == k], num, per)), summary(*cell_scores(F, T[ft == k], num, per))
    B = np.concatenate([VR, VT]); d = pd.DataFrame(B, columns=HEAP_COLS); d.insert(0, 'role', ['R'] * len(R) + ['T'] * len(T)); d.insert(0, 'row_id', np.r_[R.row_id.astype(str).to_numpy(), T.row_id.astype(str).to_numpy()]); g = np.random.default_rng(seed + C.tnum(t))
    for i, c in enumerate(HEAP_COLS): r = np.sort(VR[np.isfinite(VR[:, i]), i]); d['p_' + c] = np.where(np.isfinite(B[:, i]), (np.searchsorted(r, B[:, i], 'left') + np.searchsorted(r, B[:, i], 'right')) / (2 * max(len(r), 1)), np.nan) if len(r) else np.nan
    d['h_cols'] = sum(p is not None for p in per.values()); d['h_info'] = sum(p[2] for p in per.values() if p); d.to_parquet(path); return d


def attach(D, mode, seed):
    import pandas as pd
    A = pd.concat([a.assign(table=t) for t in D.table.unique() if (a := addon(t, mode, seed)) is not None], ignore_index=True).drop(columns=['h_cols', 'h_info']); return D.merge(A, on=['table', 'row_id', 'role'], how='left', validate='many_to_one')


if __name__ == '__main__':
    from joblib import Parallel, delayed
    kw = dict(a.split('=') for a in sys.argv[1:]); r = Parallel(n_jobs=int(kw.get('jobs', 4)))(delayed(addon)(t, kw['mode'], int(kw['seed'])) for t in C.TABLES); r = [(t, x) for t, x in zip(C.TABLES, r) if x is not None]; print('tables', len(r), {t: (int(x.h_cols.iloc[0]), round(float(x.h_info.iloc[0]), 1)) for t, x in r})
