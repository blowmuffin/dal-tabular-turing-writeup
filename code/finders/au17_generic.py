"""auditor R3: G2's split from a reader that knows G2 only as "two real rows glued on SOME block of .4 d columns" (every copy row has its own random split, au01 pan=G). EM on the test rows with real + G1, G3..G9 + this class; the rows it holds are weighted by their posterior and vote for one split: pair log lifts inside minus across, swaps from 150 starts (the way of critic's cr06, but the votes do not depend on any split). Best three separate optima are kept as candidates for au16 (cand_<t>.pkl).
.venv/Scripts/python.exe -P research_notes/lever_hunt2/scripts/au17_generic.py tables=T30 [lab=1: labeled rows in the pool] [write=1]"""
import sys; MINE = dict(a.split('=', 1) for a in sys.argv[1:]); sys.argv = ['x', 'pool=test']; sys.path.insert(0, 'D:/kaggle/tabulardatakaggle/research_notes/lever_hunt2/scripts'); from au13_split import *; from au03_choose import em as em_
D = R0 + '/cache/lever_hunt2/auditor'; CL = [0, 1, 3, 4, 5, 6, 7, 8, 9, 10]
def best(W, d, m, starts=150, seed=0):
    rng = np.random.default_rng(seed); F = {}
    for _ in range(starts):
        s = np.zeros(d, int); s[rng.permutation(d)[:m]] = 1
        while True:
            w1, w0 = W @ s, W @ (1 - s); a, b = np.flatnonzero(s), np.flatnonzero(1 - s); Q = (w0[a] - w1[a])[:, None] + (w1[b] - w0[b])[None] - 2 * W[np.ix_(a, b)]; q = np.unravel_index(Q.argmax(), Q.shape)
            if Q[q] <= 1e-9: break
            s[a[q[0]]], s[b[q[1]]] = 0, 1
        F[tuple(s)] = float((W * np.equal.outer(s, s)).sum() / 2)
    f = sorted(F.items(), key=lambda x: -x[1]); return [np.array(k) for k, _ in f], [v for _, v in f]
for t in MINE['tables'].split(','):
    tr, te, num, cat = C.load(t); cs = num + cat; d = len(cs); m = int(round(.4 * d)); r = tr[tr.label == 'real'].reset_index(drop=True); z = np.load(f'{D}/fit_pG/R_{t}.npz'); A = pd.concat([tr[tr.label != 'real'], te], ignore_index=True).set_index('row_id', drop=False); A.index = A.index.astype(str); X = A.loc[z['tid'].astype(str)]; own = X.label.isna().to_numpy() if MINE.get('lab') != '1' else np.ones(len(X), bool); LT = np.mean([z[f'LT{f}_{s}'] for f in (0, 1) for s in (0, 1)], 0)[:, CL]; w, l1 = em_(LT[own]); wn, l0 = em_(LT[own][:, :9]); Pq = LT + np.log(np.maximum(w, 1e-12)); Pq = np.exp(Pq - Pq.max(1, keepdims=True)); Pq = (Pq / Pq.sum(1, keepdims=True))[:, 9]; E = FS.edges(r, X[cs], num, cat, mi_min=.02, most=400); L = np.clip(E['LX'], -6, 6)
    a = np.where(own & (Pq > .15), Pq, 0); W = np.zeros((d, d)); W[E['i'], E['j']] = a @ L; W += W.T; S, J = best(W, d, m); ref = np.asarray(ZF[t]['s']); nm = lambda s: ' '.join(sorted(c for c, q in zip(cs, s) if q)); di = lambda s: int(np.abs(s - ref).sum() / 2); lab = (X.label == 'G2').to_numpy()
    print(f'{t} d {d} | generic G2: {w[9] * own.sum():.0f} rows, D {l1 - l0:.1f}, votes from {(a > 0).sum()} rows | ' + ' | '.join(f'{j:.0f} {nm(s)} ({di(s)})' for s, j in list(zip(S, J))[:3]) + f' | (swaps from the critic split {nm(ref)})' + (f' | labeled G2 rows: posterior mean {Pq[lab].mean():.2f}' if lab.any() else ''), flush=True)
    if MINE.get('write') == '1': pickle.dump(dict(cs=cs, S=np.array(S[:6]), g=np.array(J[:6]), n=np.zeros(6), ref=ref), open(f'{D}/cand_{t}.pkl', 'wb'))
