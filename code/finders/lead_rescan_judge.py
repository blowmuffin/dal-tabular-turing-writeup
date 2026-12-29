"""Lead, idea A226, step 3 (CPU): reads cache/a211/rescan/ll_<t>.npz. For every rival kind, against the copy in use (positive = the rival is better):
  test: log likelihood of the test rows, shares by EM, real share held, four reads; null: 100 made-up files (held-out real rows + other rows of the copies in use, counts of the file); true: the same files with the rows of this generator taken from the rival;
  value: naming + detection of 150 fresh rival rows against the test rows; others: mean change of naming + detection of the fresh rows of the other copies with 12 rows or more; labeled rows of the table (true rows).
PROPOSED: mean gain >= 5 nats, > 0 in all four reads, above every one of the 100 made-up files (mean over the reads against single reads: the test rows are the same in all four), nearer to 'true' than to 'null', generator with >= 12 rows in the file or with the rival (a hidden generator has 0 in the file), value >= +.04, others >= -.02, labeled rows of any generator lose no more than .02.
.venv/Scripts/python.exe -W ignore -P research_notes/lever_hunt2/scripts/lead_rescan_judge.py [T23 ...]"""
import os, sys; W = 'D:/kaggle/tabulardatakaggle'; os.chdir(W); sys.path.insert(0, W + '/src'); import numpy as np, pandas as pd, common as C; from joblib import Parallel, delayed
SD = os.environ.get('SEEDS', '0,1').split(','); SF = '' if SD == ['0', '1'] else '_s' + ''.join(SD); POP = pd.read_csv('cache/pop_size.csv').set_index('table')
def em(L, w0, w=None, it=100):
    m = L.max(1, keepdims=True); R = np.exp(L - m); w = np.r_[w0, np.full(9, (1 - w0) / 9)] if w is None else w.copy()
    for _ in range(it): w = w * (R / (R @ w)[:, None]).mean(0); w[1:] *= (1 - w0) / w[1:].sum(); w[0] = w0
    s = R @ w; return float((np.log(s) + m[:, 0]).sum()), w, R * w / s[:, None]
def emb(L, K, w0, w, it=100):  # em() for many made-up files at once: K (files x rows) = how often a row of the pool stands in a file
    m = L.max(1, keepdims=True); R = np.exp(L - m); W = np.repeat(w[None], len(K), 0); n = K.sum(1, keepdims=True)
    for _ in range(it): W = W * ((K / (W @ R.T)) @ R) / n; W[:, 1:] *= (1 - w0) / W[:, 1:].sum(1, keepdims=True); W[:, 0] = w0
    return (K * (np.log(W @ R.T) + m[:, 0])).sum(1)
def wauc(a, b, w): o = np.argsort(b); b, w = b[o], w[o]; c = np.r_[0, np.cumsum(w)]; return ((c[np.searchsorted(b, a, 'left')] + c[np.searchsorted(b, a, 'right')]) / 2 / c[-1]).mean()
lo = lambda L, h: L[:, h] - np.log(np.exp(np.delete(L, [0, h], 1)).sum(1)); de = lambda L: np.log(np.exp(L[:, 1:]).sum(1))
def one(t):
    z = np.load(f"{os.environ.get('RSOUT', 'cache/a211/rescan')}/ll{SF}_{t}.npz"); KN = z['kinds'].tolist(); w0 = float(np.clip(POP['share'][t[:3]], .4, .95)) if POP.posterior[t[:3]] >= .9 else .78; tr = C.load(t[:3])[0]; lab = dict(zip(tr.row_id.astype(str), tr.label.astype(str))); y = np.array([lab.get(i, 'test') for i in z['tid'].astype(str)]); un = y == 'test'; GL = sorted(set(y) - {'test'}); N = int(un.sum()); r = np.random.default_rng([int(t[1:3]), 2261]); A = {k: [] for k in KN}; cnts = []
    for rd in [a + b for a in SD for b in '01']:
        cut = z['cut' + rd]; b = np.cumsum(cut); P = lambda k: np.split(z[f'{k}|{rd}'].astype(float), b); U = P('use'); T0 = U[0][un]; g0, w, post0 = em(T0, w0, it=400); cnts.append(w * N); nr = int(round(w0 * N)); K = np.zeros((100, cut[1] + 1080))
        for q in range(100): c = r.multinomial(N - nr, w[1:] / w[1:].sum()); np.add.at(K[q], np.concatenate([r.choice(cut[1], nr, replace=nr > cut[1])] + [cut[1] + 120 * (h - 1) + r.integers(0, 120, m) for h, m in zip(range(1, 10), c)]), 1)
        ug = np.split(U[-1], len(KN))  # 'use' read on the rival rows of every kind
        pool = lambda X: np.concatenate(X[1:11]); eU = emb(pool(U), K, w0, w)
        for i, k in enumerate(KN):
            h = int(k[1]); V = P(k); T1 = V[0][un]; g1, w1, post1 = em(T1, w0, it=400); m = (post0 + post1) / 2; nul = emb(pool(V), K, w0, w) - eU
            K2 = np.column_stack([K[:15], np.zeros((15, 150))]); K2[:, cut[1] + 120 * (h - 1):cut[1] + 120 * h] = 0; [np.add.at(K2[q], K.shape[1] + r.integers(0, 150, max(12, int(round(w[h] * N)))), 1) for q in range(15)]; tru = emb(np.concatenate([pool(V), V[-1]]), K2, w0, w) - emb(np.concatenate([pool(U), ug[i]]), K2, w0, w)
            sc = lambda S, X, c: wauc(lo(X, c), lo(S, c), m[:, 1:].sum(1) - m[:, c]) + wauc(de(X), de(S), m[:, 0]); val = sc(T1, V[-1], h) - sc(T0, ug[i], h); ot = [sc(T1, V[1 + c], c) - sc(T0, U[1 + c], c) for c in range(1, 10) if c != h and w[c] * N >= 12]; lb = {G: sc(T1, V[0][y == G], int(G[1])) - sc(T0, U[0][y == G], int(G[1])) for G in GL}; A[k].append((g1 - g0, nul, np.mean(tru), val, np.mean(ot), lb, w1[h] * N))
    cn = np.mean(cnts, 0); out = [f'{t} rows by EM with the copies in use (mean of four reads) {np.round(cn).astype(int).tolist()}, labeled {GL}']; rows, tab = [], []
    for k in KN:
        v = A[k]; g = np.array([x[0] for x in v]); nu = np.concatenate([x[1] for x in v]); tru, val, ot, ne = (np.mean([x[j] for x in v]) for j in (2, 3, 4, 6)); lb = {G: float(np.mean([x[5][G] for x in v])) for G in GL}; h = int(k[1]); ok = [g.mean() >= 5, (g > 0).all(), g.mean() > nu.max(), abs(g.mean() - tru) < abs(g.mean() - nu.mean()), max(cn[h], ne) >= 12, val >= .04, ot >= -.02, min(lb.values(), default=0) >= -.02]
        tab.append(dict(t=t, kind=k, test=g.mean(), lo=g.min(), null=nu.mean(), sd=nu.std(), top=nu.max(), true=tru, rows=cn[h], rows_rival=ne, value=val, others=ot, labeled=lb.get(f'G{h}', np.nan), worst_label=min(lb.values(), default=np.nan)))
        rows.append((g.mean(), f"  {k}: test {g.mean():+.1f} {np.round(g, 1).tolist()} | null mean {nu.mean():+.1f} largest {nu.max():+.1f} | if true {tru:+.1f} | rows {cn[h]:.0f} -> {ne:.0f} | value {val:+.3f} others {ot:+.3f} | labeled {({G: round(x, 3) for G, x in lb.items()})} | {'PROPOSED' if all(ok) else 'no ' + ''.join('.' if o else str(i + 1) for i, o in enumerate(ok))}"))
    os.makedirs('cache/a211/rescan/judge', exist_ok=True); pd.DataFrame(tab).to_csv(f'cache/a211/rescan/judge/{t}{SF}.csv', index=False)
    return '\n'.join(out + [x[1] for x in sorted(rows, reverse=True)[:7]])
if __name__ == '__main__': print('\n'.join(Parallel(n_jobs=3)(delayed(one)(t) for t in (sys.argv[1:] or ['T23', 'T36', 'T21', 'T22', 'T17', 'T06', 'T30', 'T35']))))
