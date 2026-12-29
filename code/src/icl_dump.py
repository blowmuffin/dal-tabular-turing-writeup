"""In-context features, step 1 (.venv, CPU; IDEAS A111 / A113): the matrices src/icl_run.py needs, one file per table. No organizer label is an input of any task.
Tasks: `cond` = the raw reference and T rows (every column predicted from the others); `ssl` = reference rows against four corruption kinds (feats_ssl);
`rep` = one half of the reference and eight replica kinds fitted on it, described against the other half (feats_rep2), two sides.
Run: <python> -P src/icl_dump.py mode=<cv|test> seed=<s> [jobs=4]  -> cache/icl_in_<mode>_s<seed>_<table>.npz"""
import os, sys, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, feats_rep2 as F2, feats_ssl as S
from feats import assign_folds, row_feats, FAMILIES
SK = ['ind', 'half', 'one', 'blk']; K = 3; KREP = 2
U = lambda s: np.array([str(v) for v in s], dtype='U')


def one(t, mode, seed):
    warnings.filterwarnings('ignore'); path = os.path.join(C.CACHE, f'icl_in_{mode}_s{seed}_{t}.npz')
    if os.path.exists(path): return t
    sp = S.split(t, mode, seed)
    if sp is None: return t + ' no labels'
    R, T, num, cat = sp; R, T = R.reset_index(drop=True), T.reset_index(drop=True); cs = num + cat; rng = np.random.default_rng(seed + 9001 + C.tnum(t)); cats = {c: R[c].cat.categories for c in cat}
    raw = lambda X: np.column_stack([(X[c].cat.codes.to_numpy() if c in cat else X[c].to_numpy()).astype(np.float32) for c in cs])
    def F(X, ref, s):
        X = X.reset_index(drop=True)
        return np.column_stack([pd.DataFrame(row_feats(X, ref, num, cat, list(FAMILIES), assign_folds(len(X), 5, s), assign_folds(len(ref), 5, seed + 9), 5)).to_numpy(np.float32), raw(X)])
    o = dict(rid=U(R.row_id), tid=U(T.row_id), R=raw(R), T=raw(T), ncat=len(cat), fr=assign_folds(len(R), K, seed + 41), ft=assign_folds(len(T), K, seed + 42))
    for k in range(K):  # corruptions of the rows a model may see
        A = R.loc[o['fr'] != k, cs]
        o[f'sx{k}'] = np.concatenate([raw(A)] + [raw(S.corrupt(A, q, num, cat, rng)) for q in SK if not (q == 'blk' and (not num or not cat))]); o[f'sy{k}'] = np.repeat(np.array([0] + [i + 1 for i, q in enumerate(SK) if not (q == 'blk' and (not num or not cat))]), len(A))
    half = rng.random(len(R)) < 0.5; o['half'], o['tside'], o['krep'] = half, rng.random(len(T)) < 0.5, KREP
    for si, side in enumerate((True, False)):
        A, B = R[half == side], R[half != side]; n = int(min(len(A), 800)); Xs, ys = [F(A[cs], B, seed + 1)], [np.zeros(len(A), int)]
        for i, kind in enumerate(F2.KINDS):
            try: rep = F2.gen(kind, A[cs].reset_index(drop=True), num, cat, rng, n)
            except Exception: continue
            for c in cat: rep[c] = pd.Categorical(rep[c], categories=cats[c])
            for c in num: rep[c] = rep[c].astype(float).round(6)
            Xs.append(F(rep[cs], B, seed + 3 + i)); ys.append(np.full(n, i + 1))
        o[f'rx{si}'], o[f'ry{si}'], o[f'rt{si}'] = np.concatenate(Xs), np.concatenate(ys), F(T[cs], B, seed + 2); o[f'rf{si}'] = assign_folds(len(o[f'ry{si}']), KREP, seed + 43 + si)
    o['tf'] = assign_folds(len(T), KREP, seed + 45); np.savez_compressed(path, **o); return t


if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[1:])
    print(' '.join(Parallel(n_jobs=int(kw.get('jobs', 4)))(delayed(one)(t, kw['mode'], int(kw['seed'])) for t in C.TABLES)))
