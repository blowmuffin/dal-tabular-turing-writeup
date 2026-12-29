"""Lead, idea A226, step 1 (CPU): the auditor's stored rows of 22 rival kinds (au_s / au2_s) for the eight tables whose G2 block is repaired, with the four split columns (place differs by table: the four that differ from the stored inputs) computed again for the block in use now (src/repair.py). Everything else in those rows does not depend on the block.
Self check: the same function on the repaired inputs' own rows gives back their stored split columns (rows on a bin edge can differ, at most 2 % allowed).
.venv/Scripts/python.exe -P research_notes/lever_hunt2/scripts/lead_rescan_feat.py T23 T36 ... -> cache/a211/rescan/rv_s<seed>_<t>.npz"""
import os, sys, warnings; warnings.filterwarnings('ignore'); TB = sys.argv[1:]; sys.argv = ['x', 'step=feat', 'mode=test', 'seed=0', 'more=1']; sys.path[:0] = ['D:/kaggle/tabulardatakaggle/src', 'D:/kaggle/tabulardatakaggle/research_notes/lever_hunt2/scripts']; os.chdir('D:/kaggle/tabulardatakaggle')
import numpy as np, pandas as pd, repair as RP, gen2_dump as G; from gen2_dump import FS, assign_folds
OUT = 'cache/a211/rescan'; os.makedirs(OUT, exist_ok=True); AU = 'cache/lever_hunt2/auditor/feat'
from lead_rescan_src import SRC
def plain(t, seed):  # tables with the G2 copy as before (IDEAS A227): the auditor's rows already have the right split columns
    o = {}
    for f in (0, 1):
        X, Y = [], []
        for a in ('au', 'au2'):
            z = np.load(f'{AU}/{a}_s{seed}_{t}.npz')
            for i, n in enumerate(z['names'].astype(str)):
                k = np.flatnonzero(z[f'ay{f}'] == i)
                if n[:2] == 'G2' or n in Y or not len(k): continue
                X.append(z[f'ax{f}'][k]); Y += [n] * len(k)
        o[f'ax{f}'], o[f'ay{f}'] = np.concatenate(X), np.array(Y, 'U')
    z = np.load(SRC(t, seed)); assert z['rx0'].shape[1] == o['ax0'].shape[1]; np.savez_compressed(f'{OUT}/rv_s{seed}_{t}.npz', **o); print(t, 'seed', seed, 'plain, kinds', len(set(o['ay0'])), 'rows', o['ax0'].shape, flush=True)


def one(t, seed):
    if t not in RP.SPLIT: return plain(t, seed)
    R, T, num, cat, half, _ = G.base(t, 'test', seed); cs = num + cat; d = len(cs); z2 = dict(s=RP.block(t), used=np.arange(d), share=0., gain=0.); st, old = np.load(SRC(t, seed)), np.load(f'cache/tv{seed}/icl_gin2_test_s{seed}_{t}.npz'); o = {}; dev = []
    for f, side in enumerate((True, False)):
        B = R.loc[half != side, cs].reset_index(drop=True); fb = assign_folds(len(B), 5, seed + 9); B32 = B.copy()
        for c in num: B32[c] = B[c].astype(np.float32).astype(float)
        def q4(X, fx):
            fr = pd.DataFrame({c: X[:, j - d].astype(float) if c in num else pd.Categorical.from_codes(X[:, j - d].astype(int), categories=R[c].cat.categories) for j, c in enumerate(cs)}); q = np.full((len(fr), 4), np.nan, np.float32)
            for k in range(5): i = np.flatnonzero(fx == k); q[i] = FS._fold_scores(B32[fb != k].reset_index(drop=True), fr.iloc[i].reset_index(drop=True), num, cat, z2)
            return q
        y, yo = st[f'ry{f}'].astype(int), old[f'ry{f}'].astype(int); a, b = st[f'rx{f}'][y != 2], old[f'rx{f}'][yo != 2]; e = ~((a == b) | (np.isnan(a) & np.isnan(b))); p = np.flatnonzero(e.any(0)); assert len(p) == 4 and p[3] - p[0] == 3, (t, seed, p)
        i = np.flatnonzero(y == 8); dev.append(float((np.abs(q4(st[f'rx{f}'][i], assign_folds(len(i), 5, seed + 37)) - st[f'rx{f}'][i][:, p]).max(1) > 1e-4).mean()))
        X, Y = [], []
        for a in ('au', 'au2'):
            z = np.load(f'{AU}/{a}_s{seed}_{t}.npz')
            for i, n in enumerate(z['names'].astype(str)):
                k = np.flatnonzero(z[f'ay{f}'] == i)
                if n[:2] == 'G2' or n in Y or not len(k): continue
                x = z[f'ax{f}'][k].copy(); x[:, p] = q4(x, assign_folds(len(x), 5, seed + 700 + i)); X.append(x); Y += [n] * len(x)
        o[f'ax{f}'], o[f'ay{f}'] = np.concatenate(X), np.array(Y, 'U')
    np.savez_compressed(f'{OUT}/rv_s{seed}_{t}.npz', **o); assert max(dev) <= .02, dev;  # raw values are stored as float32: a value on a bin edge can change its bin
    print(t, 'seed', seed, 'columns', p.tolist(), 'kinds', len(set(o['ay0'])), 'rows', o['ax0'].shape, 'self check, share of rows with another split column %.4f' % max(dev), flush=True)
if __name__ == '__main__':
    for t in TB:
        for s in map(int, os.environ.get('SEEDS', '0,1').split(',')): one(t, s)
