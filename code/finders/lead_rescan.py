"""Lead, idea A226, step 2 (GPU, about 1.5 s a read): in the eight repaired tables every one of 22 rival kinds takes the place of its generator's copy in use, G2 being right now (all earlier searches for wrong copies ran with the wrong G2 in the context).
TabICLv2, weights of A159 as in arm V, first pass, one estimator, test build, copy seeds 0 and 1, sides 0 and 1 = four reads. Context: 2/3 of the real rows (at most 1,000), 200 rows a class. Queries: test rows, labeled rows, held-out real rows, 120 other rows of every copy in use, 150 other rows of the rival.
D:/kaggle/venv_tabicl/Scripts/python.exe -P research_notes/lever_hunt2/scripts/lead_rescan.py T23 T36 ... -> cache/a211/rescan/ll_<t>.npz (log likelihoods against the real class); judge: lead_rescan_judge.py. Env: SEEDS=2,3 (fresh copy seeds, file ll_s23_<t>.npz), KINDS=G9n,G9q, DEV=cpu, LIM=1, RSOUT=<folder>"""
import os, sys, time, warnings; warnings.filterwarnings('ignore'); TB = sys.argv[1:]; sys.argv = ['x', 'mode=test', 'seed=0', 'tables=x']; W = 'D:/kaggle/tabulardatakaggle'; os.chdir(W); sys.path[:0] = [W + '/src', W + '/research_notes/lever_hunt2/scripts']; from lead_rescan_src import SRC
import numpy as np, icl_self as I; SD = [int(x) for x in os.environ.get('SEEDS', '0,1').split(',')]; SF = '' if SD == [0, 1] else '_s' + ''.join(map(str, SD)); LIM = int(os.environ.get('LIM', 99)); OUT = os.environ.get('RSOUT', 'cache/a211/rescan'); I.kw.update({'device': os.environ['DEV']} if 'DEV' in os.environ else {}); pr = np.log(np.r_[.5, np.full(9, .5 / 9)])
for t in TB:
    fo = f'{OUT}/ll{SF}_{t}.npz'; t0 = time.time()
    if os.path.exists(fo): continue
    I.WEIGHTS = f'{W}/cache/gen2_kernel_ft/ft_g{1 - int(t[1:3]) % 2}.ckpt'; O = {}
    for s in SD:
        z = np.load(SRC(t, s)); a = np.load(f'cache/a211/rescan/rv_s{s}_{t[:3]}.npz'); O['tid'] = z['tid']
        for f in (0, 1):
            r = np.random.default_rng([int(t[1:3]), s, f, 226]); X0, y0 = z[f'rx{f}'], z[f'ry{f}'].astype(int); Xr = X0[y0 == 0]; q = r.permutation(len(Xr)); nc = min(1000, 2 * len(Xr) // 3); hold = q[nc:][:700]; cp = {c: X0[y0 == c][r.permutation(int((y0 == c).sum()))] for c in range(1, 10)}; ay = a[f'ay{f}']; KN = list(dict.fromkeys(ay)); KN = [k for k in KN if k in os.environ['KINDS'].split(',')] if 'KINDS' in os.environ else KN[:LIM]; rv = {k: a[f'ax{f}'][ay == k][r.permutation(int((ay == k).sum()))] for k in KN}
            Q0 = np.concatenate([z[f'rt{f}'], Xr[hold]] + [cp[c][200:320] for c in range(1, 10)]); O[f'cut{s}{f}'] = np.array([len(z[f'rt{f}']), len(hold)] + [120] * 9)
            for k in ['use'] + KN:
                h = int(k[1]) if k != 'use' else 0; V = [Xr[q[:nc]]] + [rv[k][:200] if c == h else cp[c][:200] for c in range(1, 10)]; X = np.concatenate(V); y = np.repeat(np.arange(10), [len(v) for v in V]); Q = np.concatenate([Q0] + ([rv[j][200:350] for j in KN] if k == 'use' else [rv[k][200:350]])); L = np.log(np.clip(I.balanced(I.fit_predict(I.fill(X, X), y, I.fill(Q, X), 10), np.bincount(y, minlength=10)), 1e-7, 1)) - pr; O[f'{k}|{s}{f}'] = (L - L[:, :1]).astype(np.float32)
            O['kinds'] = np.array(KN, 'U')
    np.savez_compressed(fo, **O); print(t, 'reads', 4 * (len(KN) + 1), '%.0f s' % (time.time() - t0), flush=True)
