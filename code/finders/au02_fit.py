"""auditor R3: one reader per table that knows the ten classes of the file AND 16 rival copies (au01_feat.py): LightGBM, 26 classes, 68 in-table inputs. Trained on the copies of one seed (both sides), read on the copies of the other seed, on real rows of the fold it did not see, on test rows and labeled rows. No label is used.
.venv/Scripts/python.exe -P research_notes/lever_hunt2/scripts/au02_fit.py tables=T22 [seeds=0,1] -> cache/lever_hunt2/auditor/fit/R_<t>.npz: LR<f> / y<f> (log density ratios to the mean of the classes; held-out rows), LT<f>_<side> (tid rows), tid, real rows y = 0"""
import os, sys, time, warnings; warnings.filterwarnings('ignore'); kw = dict(a.split('=', 1) for a in sys.argv[1:]); R0 = 'D:/kaggle/tabulardatakaggle'; import numpy as np, lightgbm as lgb
SD = [int(s) for s in kw.get('seeds', '0,1').split(',')]; PAN = kw.get('pan', '1') if '+' in kw.get('pan', '') else kw.get('pan', '').replace('1', ''); NR, NT = int(kw.get('rounds', 60)), int(kw.get('threads', 3)); D = R0 + '/cache/lever_hunt2/auditor'; OUT = D + '/fit' + kw.get('tag', PAN and '_p' + PAN.replace('+', '')); os.makedirs(OUT, exist_ok=True)
def load(t, s):
    z = np.load(f'{R0}/cache/tv{s}/icl_gin2_test_s{s}_{t}.npz'); a = [np.load(f'{D}/feat/au{p.replace("1", "")}_s{s}_{t}.npz') for p in (PAN or '1').split('+')]; k = np.cumsum([0] + [len(q['names']) for q in a]); a = {n: a[0][n] for n in a[0].files} | {'names': np.concatenate([q['names'].astype(str) for q in a])} | {f'{n}{si}': np.concatenate([q[f'{n}{si}'] + (k[i] if n == 'ay' else 0) for i, q in enumerate(a)]) for n in ('ax', 'ay', 'sa') for si in (0, 1)}; o = dict(tid=z['tid'].astype(str), rid=z['rid'].astype(str), names=a['names'].astype(str)); X, y, q = [], [], []
    for si in (0, 1):
        X += [np.column_stack([z[f'rx{si}'], a[f'sx{si}']]), np.column_stack([a[f'ax{si}'], a[f'sa{si}']])]; y += [z[f'ry{si}'].astype(int), a[f'ay{si}'].astype(int) + 10]; r = o['rid'][z['half'] != (si == 0)]; n0 = int((z[f'ry{si}'] == 0).sum()); assert len(r) == n0; q += [np.r_[r, np.full(len(z[f'ry{si}']) - n0, '')], np.full(len(a[f'ay{si}']), '')]; o[f'T{si}'] = np.column_stack([z[f'rt{si}'], a[f'st{si}']])
    o.update(X=np.concatenate(X), y=np.concatenate(y), id=np.concatenate(q)); return o
for t in kw['tables'].split(','):
    if os.path.exists(f'{OUT}/R_{t}.npz'): continue
    t0 = time.time(); S = [load(t, s) for s in SD]; K = 10 + len(S[0]['names']); rid = np.sort(S[0]['rid']); fold = dict(zip(rid, np.random.default_rng(int(t[1:])).permutation(len(rid)) % 2)); o = dict(tid=S[0]['tid'], names=S[0]['names'])
    for f in (0, 1):
        A, B = S[f], S[1 - f]; hA, hB = (np.array([fold.get(i, -1) for i in x['id']]) for x in (A, B)); LR = np.zeros((len(B['y']), K)); LT = [0., 0.]
        for h in (0, 1):
            m = hA != h; y = A['y'][m]; n = np.bincount(y, minlength=K).astype(float); use = np.flatnonzero(n); mp = np.full(K, -1); mp[use] = np.arange(len(use)); w = 1 / n[y]; w[y == 0] *= 3; w /= w.mean()
            b = lgb.train(dict(objective='multiclass', num_class=len(use), learning_rate=.1, num_leaves=15, min_data_in_leaf=20, feature_fraction=.4, bagging_fraction=.7, bagging_freq=1, lambda_l2=5, max_bin=63, verbose=-1, num_threads=NT, seed=h, deterministic=True, force_row_wise=True), lgb.Dataset(A['X'][m], mp[y], weight=w), NR); pr = np.ones(len(use)); pr[0] = 3
            def rd(X): P = np.full((len(X), K), np.nan); P[:, use] = np.log(np.clip(b.predict(X, num_threads=NT) / pr, 1e-9, None)); return P
            q = (hB == h) | ((hB == -1)); r = np.where(hB[q] == h, 1., .5)[:, None]; LR[q] += rd(B['X'][q]) * r
            for si in (0, 1): LT[si] = LT[si] + rd(B[f'T{si}']) / 2
        o.update({f'LR{f}': LR.astype(np.float32), f'y{f}': B['y'], f'LT{f}_0': LT[0].astype(np.float32), f'LT{f}_1': LT[1].astype(np.float32)})
    np.savez_compressed(f'{OUT}/R_{t}.npz', **o); print(t, f'{time.time() - t0:.0f}s', flush=True)
