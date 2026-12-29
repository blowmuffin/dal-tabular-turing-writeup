"""Zoo coordinates (IDEAS A120): a row's log posterior over many of our own generator kinds, read as a percentile among real rows. Per table the real reference is cut in halves; kinds are fitted on one half, a classifier
learns kind vs kind on raw columns, T rows and the real rows of the OTHER half are scored (neither was seen by the kinds of that side), mean over both sides. No organizer label enters. Generators G1..G9 are then placed in
these coordinates by the cross-table naming model. Own generated data only (RULES N1), seeded.
dump(t, mode, seed) -> cache/zoo_in_<mode>_s<seed>_<t>.npz (matrices, shared by the two classifiers); addon -> cache/b2zoo<v>_<mode>_s<seed>_<t>.parquet, v='' LightGBM, v='i' TabICLv2 (posteriors from src/zoo_icl.py).
Build: <python> -P src/feats_zoo.py mode=cv seed=0 jobs=4 [v=i]"""
import os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, zoo
from feats_ssl import split

KZ = ['sw:.35,r', 'sw:.5,r', 'sw:.2,c', 'sw:.5,b', 'seq:5,n,1', 'seq:5,r,1', 'seq:20,s,1', 'seq:5,s,10', 'bn2', 'bn1_unif', 'gc_emp', 'gi:i', 'gc_beta', 'sm:5,r,e,n', 'sm:5,c,c,n', 'knndir', 'nn:5', 'ih:20,0', 'ih:50,10', 'ip:0', 'iq:20', 'ig:5', 'ind_norm', 'nc:.2,.1', 'noise20', 'gmm', 'pca_gauss', 'mice_mean']
ZOO_COLS = [f'z_{i:02d}' for i in range(len(KZ))]
_raw = lambda X, num, cat: np.column_stack([X[c].to_numpy(np.float32) for c in num] + [X[c].cat.codes.to_numpy(np.float32) for c in cat])


def dump(t, mode, seed, n=300):
    p = os.path.join(C.CACHE, f'zoo_in_{mode}_s{seed}_{t}.npz')
    if os.path.exists(p): return p
    sp = split(t, mode, seed)
    if sp is None: return None
    R, T, num, cat = sp; cs = num + cat; R, T = R.reset_index(drop=True), T.reset_index(drop=True); half = np.random.default_rng(seed + 777 + C.tnum(t)).random(len(R)) < .5; o = dict(half=half, rid=R.row_id.astype(str).to_numpy().astype('U'), tid=T.row_id.astype(str).to_numpy().astype('U'), R=_raw(R, num, cat), T=_raw(T, num, cat), ncat=len(cat))
    for s in (0, 1):
        A = R.loc[half == bool(s), cs].reset_index(drop=True); X, y = [], []
        for k, kind in enumerate(KZ):
            try: X.append(_raw(zoo.sample(kind, A, num, cat, np.random.default_rng(seed * 1000 + 10 * k + s), n), num, cat)); y.append(np.full(n, k))
            except Exception as e: print('kind skipped', t, kind, repr(e)[:80])
        o[f'X{s}'], o[f'y{s}'] = np.concatenate(X), np.concatenate(y)
    np.savez_compressed(p, **o); return p


def addon(t, mode, seed, v=''):
    path = os.path.join(C.CACHE, f'b2zoo{v}_{mode}_s{seed}_{t}.parquet')
    if os.path.exists(path): return pd.read_parquet(path)
    p = dump(t, mode, seed)
    if p is None: return None
    warnings.filterwarnings('ignore'); z = np.load(p); K = len(KZ); half = z['half']; LR, LT = np.full((len(half), K), np.nan), []
    if v == 'i': q = np.load(os.path.join(C.CACHE, f'zoo_icl_{mode}_s{seed}_{t}.npz'))
    for s in (0, 1):
        other = half != bool(s)
        if v == 'i': PR, PT = q[f'PR{s}'], q[f'PT{s}']
        else:
            import lightgbm as lgb
            m = lgb.LGBMClassifier(n_estimators=45, learning_rate=.12, num_leaves=15, min_child_samples=15, colsample_bytree=.6, subsample=.8, subsample_freq=1, random_state=seed, verbose=-1, n_jobs=2).fit(z[f'X{s}'], z[f'y{s}']); PR, PT = (np.full((len(X), K), np.nan) for X in (z['R'][other], z['T'])); c = m.classes_.astype(int); PR[:, c], PT[:, c] = m.predict_proba(z['R'][other]), m.predict_proba(z['T'])
        a, b = np.log(np.clip(PR, 1e-6, 1)), np.log(np.clip(PT, 1e-6, 1)); r = np.sort(a, 0); pc = lambda M: np.column_stack([(np.searchsorted(r[:, j], M[:, j], 'left') + np.searchsorted(r[:, j], M[:, j], 'right')) / (2 * len(r)) if np.isfinite(r[:, j]).all() else np.full(len(M), np.nan) for j in range(K)]); LR[other] = pc(a); LT.append(pc(b))
    B = np.concatenate([LR, np.mean(LT, 0)]); d = pd.DataFrame(B, columns=ZOO_COLS); d = pd.concat([d, d.add_prefix('p_')], axis=1); d.insert(0, 'role', ['R'] * len(LR) + ['T'] * len(LT[0])); d.insert(0, 'row_id', np.concatenate([z['rid'], z['tid']])); d.to_parquet(path); return d


def attach(D, mode, seed, v=''):
    A = pd.concat([a.assign(table=t) for t in D.table.unique() if (a := addon(t, mode, seed, v)) is not None], ignore_index=True); return D.merge(A, on=['table', 'row_id', 'role'], how='left', validate='many_to_one')


if __name__ == '__main__':
    from joblib import Parallel, delayed
    kw = dict(a.split('=') for a in sys.argv[1:]); r = Parallel(n_jobs=int(kw.get('jobs', 4)))(delayed(dump if kw.get('only') == 'dump' else addon)(t, kw['mode'], int(kw['seed']), *([] if kw.get('only') == 'dump' else [kw.get('v', '')])) for t in C.TABLES); print('tables', sum(x is not None for x in r))
