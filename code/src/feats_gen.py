"""Row features from the in-context model on the identified generator copies (IDEAS A125; src/gen_dump.py, then src/icl_run.py arms=gen): i_g_syn = 1 - P(real), i_g_<copy> = P(copy), i_g_n<copy> = P(copy | not real), all also as
percentiles among the table's real rows. One model per row that never saw it, for reference and T rows alike (the scheme of feats_icl). No organizer label behind any of them. Cache: cache/b2gen_<mode>_s<seed>_<t>.parquet."""
import os
import numpy as np, pandas as pd
import common as C
from feats_icl import pct
GN = ['tree', 'cop', 'split', 'smote', 'noise', 'imix', 'iq', 'gmm', 'swap']
GEN_COLS = ['i_g_syn'] + ['i_g_' + k for k in GN] + ['i_g_n' + k for k in GN]


def addon(t, mode, seed):
    path = os.path.join(C.CACHE, f'b2gen_{mode}_s{seed}_{t}.parquet')
    if os.path.exists(path): return pd.read_parquet(path)
    f = [os.path.join(C.CACHE, f'icl_{a}_{mode}_s{seed}_{t}.npz') for a in ('gin', 'gen')]
    if not all(os.path.exists(p) for p in f): return None
    z, g = np.load(f[0]), np.load(f[1]); assert list(g['names']) == GN; n = len(z['tid']); half = z['half']; rng = np.random.default_rng(seed + 311 + C.tnum(t)); side, fold = rng.integers(0, 2, n), rng.integers(0, int(z['krep']), n)  # which one of the four models scores a T row
    def block(P): P = np.where(P.sum(1, keepdims=True) > 0, P, np.nan); s = 1 - P[:, 0]; return np.column_stack([s, P[:, 1:], P[:, 1:] / np.maximum(s, 1e-4)[:, None]])
    BR, BT = block(g['PR']), block(g['PT'][side, fold, np.arange(n)]); out = []
    for role, ids, B in (('R', z['rid'], BR), ('T', z['tid'], BT)):
        d = pd.DataFrame({'row_id': [str(i) for i in ids], 'role': role})
        for i, c in enumerate(GEN_COLS): r = BR[:, i][np.isfinite(BR[:, i])]; d[c] = B[:, i]; d['p_' + c] = np.where(np.isfinite(B[:, i]), pct(r, np.nan_to_num(B[:, i])), np.nan) if len(r) else np.nan
        out.append(d)
    out = pd.concat(out, ignore_index=True); out.to_parquet(path); return out


def attach(D, mode, seed):
    A = pd.concat([a.assign(table=t) for t in D.table.unique() if (a := addon(t, mode, seed)) is not None], ignore_index=True); return D.merge(A, on=['table', 'row_id', 'role'], how='left', validate='many_to_one')
