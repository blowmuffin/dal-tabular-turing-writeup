"""auditor R3, tool B: the test file chooses between the copy A in use and a rival copy B of one generator. L(A) = best log likelihood of the pool under real + eight others + A over the class shares (EM), L(B) the same with B; delta = L(B) - L(A), mean over 2 readers x 2 sides.
Same number in made-up pools (held-out real rows + held-out copies at the EM counts) where A is true and where B is true: mean and sd say what delta would be, so that every rival has its own scale.
pool=lab: test rows + the labeled rows of the table, labels unseen (the proof: the answer is known); pool=test: test rows alone. tag=_ti: the reader of au06_ticl.py (seed 0 alone).
MARK, written before the first run (12-25 04:4x): a pair is FLAGGED for B if delta > 0 and delta is nearer to the B world than to the A world: (delta - a) / (b - a) > .5 with (delta - a) / sd_a > 3 and b - a > 3 sd_a. The tool is proven if with pool=lab T22 G2 -> G2n, T06 G2 -> G2n and T38 G9 -> G9n are flagged and at most 2 of the other 37 pairs are flagged for any rival of the opposite kind.
.venv/Scripts/python.exe -P research_notes/lever_hunt2/scripts/au03_choose.py pool=lab [tables=..] [sims=12] -> cache/lever_hunt2/auditor/choose_<pool>.csv"""
import os, sys, time, warnings; warnings.filterwarnings('ignore'); kw = dict(a.split('=', 1) for a in sys.argv[1:]); R0 = 'D:/kaggle/tabulardatakaggle'; sys.path.insert(0, R0 + '/src'); import numpy as np, pandas as pd, common as C
D = R0 + '/cache/lever_hunt2/auditor'; TAG = kw.get('tag', ''); POOL = kw['pool']; NS = int(kw.get('sims', 12)); TB = kw['tables'].split(',') if 'tables' in kw else [t for t in C.TABLES if os.path.exists(f'{D}/fit{TAG}/R_{t}.npz')]; KEEP = kw.get('keep', '1') == '1'
def em(L, w=None, it=400, tol=1e-6):  # L: rows x classes, log densities -> shares, log likelihood
    m = L.max(1, keepdims=True); R = np.exp(L - m); K = R.shape[1]; w = np.r_[.7, np.full(K - 1, .3 / (K - 1))] if w is None else w; l0 = -1e18
    for i in range(it):
        s = R @ w; w = w * (R / s[:, None]).mean(0)
        if i % 10 == 9:
            l = np.log(s).sum()
            if l - l0 < tol * 100: break
            l0 = l
    return w, float((np.log(R @ w) + m[:, 0]).sum())
def delta(L, g, b, w0=None):
    ka = [k for k in range(10)]; kb = [k if k != g else b for k in range(10)]; wa, la = em(L[:, ka], w0); wb, lb = em(L[:, kb], w0); return lb - la, wa[g] * len(L), wb[g] * len(L), wa
if __name__ == '__main__':
    out = []
    for t in TB:
        t0 = time.time(); z = np.load(f'{D}/fit{TAG}/R_{t}.npz'); names = z['names'].astype(str); tr, te, _, _ = C.load(t); lab = dict(zip(tr.row_id.astype(str), tr.label.astype(str))); y = np.array([lab.get(i, 'test') for i in z['tid'].astype(str)]); rows = np.flatnonzero(y == 'test') if POOL == 'test' else np.arange(len(y)); F = [f for f in (0, 1) if f'LT{f}_0' in z.files]; rng = np.random.default_rng(int(t[1:])); base = {}
        for f in F:
            for si in (0, 1): base[f, si] = em(z[f'LT{f}_{si}'][rows][:, :10])
        for i, nm in enumerate(names):
            g, b = int(nm[1]), 10 + i
            if not np.isfinite(z[f'LT{F[0]}_0'][:, b]).all(): continue
            o = [delta(z[f'LT{f}_{si}'][rows], g, b) for f in F for si in (0, 1)]; d, na, nb = np.mean([x[0] for x in o]), np.mean([x[1] for x in o]), np.mean([x[2] for x in o]); n = int(max(na, nb, 15)); sim = {}
            for world in 'AB':
                v = []
                for s in range(NS):
                    f = F[s % len(F)]; L, yy = z[f'LR{f}'], z[f'y{f}']; w = np.mean([base[f, 0][0], base[f, 1][0]], 0); cnt = np.round(w * len(rows)).astype(int); cnt[g] = n; q9 = cnt[1:].sum(); cnt[1:] = np.floor(cnt[1:] * min(1, .8 * len(rows) / max(q9, 1))); cnt[0] = len(rows) - cnt[1:].sum(); idx = []
                    for k in range(10): src = np.flatnonzero(yy == (b if (k == g and world == 'B') else k)); idx.append(rng.choice(src, cnt[k], replace=cnt[k] > len(src)))
                    v.append(delta(L[np.concatenate(idx)], g, b)[0])
                sim[world] = (np.mean(v), np.std(v, ddof=1))
            (a, sa), (bb, sb) = sim['A'], sim['B']; q = len(o) ** .5
            out.append(dict(t=t, g=f'G{g}', rival=nm, lab=int((y == f'G{g}').sum()), nA=na, nB=nb, delta=d, spread=np.std([x[0] for x in o], ddof=1), A=a, sA=sa, B=bb, sB=sb, pos=(d - a) / (bb - a), zA=(d - a) / sa, power=(bb - a) / sa, flag=bool(d > 0 and (d - a) / (bb - a) > .5 and (d - a) / sa > 3 and (bb - a) > 3 * sa)))
        pd.DataFrame(out).to_csv(f'{D}/choose{TAG}_{POOL}{kw.get("part", "")}.csv', index=False); print(t, f'{time.time() - t0:.0f}s', flush=True)
