"""Row features from the in-context model on copies of the identified generators (IDEAS A131; src/gen2_dump.py, src/gen_nn.py, src/icl_run.py arms=gen2): i_h_syn = 1 - P(real), i_h_G1.. = log odds of the copy against real,
i_h_nG1.. = P(copy | not real); each also as its percentile among the table's real rows. One model per row that never saw it, for reference and T rows alike. No organizer label behind any of them.
Cache: cache/b2gen2_<mode>_s<seed>_<t>.parquet."""
import os
import numpy as np, pandas as pd
import common as C
from feats_icl import pct
GEN2_COLS = ['i_h_syn'] + ['i_h_' + g for g in C.GENS] + ['i_h_n' + g for g in C.GENS]


def addon(t, mode, seed):
    path = os.path.join(C.CACHE, f'b2gen2_{mode}_s{seed}_{t}.parquet')
    if os.path.exists(path): return pd.read_parquet(path)
    f = [os.path.join(C.CACHE, f'icl_{a}_{mode}_s{seed}_{t}.npz') for a in ('gin2', 'gen2')]
    if not all(os.path.exists(p) for p in f): return None
    z, g = np.load(f[0]), np.load(f[1]); assert list(g['names']) == C.GENS; n = len(z['tid']); rng = np.random.default_rng(seed + 331 + C.tnum(t)); side, fold = rng.integers(0, 2, n), rng.integers(0, int(z['krep']), n)
    def block(P): P = np.where(P.sum(1, keepdims=True) > 0, P, np.nan); r = np.clip(P[:, :1], 1e-5, 1); return np.column_stack([1 - P[:, 0], np.log(np.clip(P[:, 1:], 1e-5, 1) / r), P[:, 1:] / np.maximum(1 - P[:, :1], 1e-4)])
    BR, BT = block(g['PR']), block(g['PT'][side, fold, np.arange(n)]); out = []
    for role, ids, B in (('R', z['rid'], BR), ('T', z['tid'], BT)):
        d = pd.DataFrame({'row_id': [str(i) for i in ids], 'role': role})
        for i, c in enumerate(GEN2_COLS): r = BR[:, i][np.isfinite(BR[:, i])]; d[c] = B[:, i]; d['p_' + c] = np.where(np.isfinite(B[:, i]), pct(r, np.nan_to_num(B[:, i])), np.nan) if len(r) else np.nan
        out.append(d)
    out = pd.concat(out, ignore_index=True); out.to_parquet(path); return out


def probs(t, mode, seed):
    """P(real), P(copy of G1..G9) of every T row, mean over the models of icl_run.py; cache/gen2p_<mode>_s<seed>_<t>.parquet (IDEAS A132: the G columns are P(g) / (1 - P(real)))"""
    path = os.path.join(C.CACHE, f'gen2p_{mode}_s{seed}_{t}.parquet')
    if os.path.exists(path): return pd.read_parquet(path)
    f = [os.path.join(C.CACHE, f'icl_{a}_{mode}_s{seed}_{t}.npz') for a in ('gin2', 'gen2')]
    if not all(os.path.exists(p) for p in f): return None
    z, g = np.load(f[0]), np.load(f[1]); assert list(g['names']) == C.GENS; d = pd.DataFrame(g['PT'].mean((0, 1)), columns=['real'] + C.GENS); d.insert(0, 'row_id', [str(i) for i in z['tid']]); d.to_parquet(path); return d


def attach(D, mode, seed):
    A = pd.concat([a.assign(table=t) for t in D.table.unique() if (a := addon(t, mode, seed)) is not None], ignore_index=True); return D.merge(A, on=['table', 'row_id', 'role'], how='left', validate='many_to_one')
