"""Lead: own check of the auditor's hidden G2 (T21, T30), written before looking at any result. No labels, no TabICLv2, no LightGBM: only two numbers per test row and split s, W(s) = sum of the pairwise log lifts inside the two blocks, X(s) = the same across the blocks (feats_split.edges, lifts counted on one half of the train real rows, everything else described from the other half or from test).
A G2 row keeps W of a real row and has X of shuffled columns. Four normal densities in (W, X): real, all columns shuffled (G8-like), half broken (mean between the two, covariance x 2: the other generators), G2(s). EM for the shares on the test rows; gain(s) = log likelihood with G2(s) minus without. All splits with a block of round(.4 d).
Printed: rank and gain of the candidate split, best split, expected rows; 20 times best split of a random half of the test rows, its gain on the other half; null = the same search on made-up test files without G2 (held-out real rows + 5 % shuffled + 5 % half-shuffled rows, a random half of the columns redrawn one by one).
.venv/Scripts/python.exe -P research_notes/lever_hunt2/scripts/lead_g2hidden.py T21 T30 T22 T10"""
import sys, itertools, pickle; R = 'D:/kaggle/tabulardatakaggle'; sys.path.insert(0, R + '/src'); import numpy as np, pandas as pd, common as C, feats_split as FS; from math import comb; from joblib import Parallel, delayed
CAND = {'T21': 'f02 f03 f04 f08 f10 f12', 'T30': 'f02 f05 f07 f08 f12 f15 f16', 'T22': 'f02 f03 f04 f05', 'T35': 'f01 f06 f08 f10 f12 f13 f14 f19 f23 f25'}; Z = pickle.load(open(R + '/cache/lever_hunt2/critic/split_final.pkl', 'rb'))
def shuf(X, g, cols=None): return pd.DataFrame({c: (X[c].iloc[g.permutation(len(X))].to_numpy() if cols is None or c in cols else X[c].to_numpy()) for c in X}).astype(X.dtypes.to_dict())
def lg(D, m, V): Q = np.linalg.inv(V); q = D - m; return -.5 * np.einsum('ni,ij,nj->n', q, Q, q) - .5 * np.linalg.slogdet(V)[1]
def em(B, k, it=60):
    w = np.full(k, .02); w[0] = 1 - .02 * (k - 1)
    for _ in range(it): p = B[:, :k] * w; w = (p / p.sum(1, keepdims=True)).mean(0)
    return np.log((B[:, :k] * w).sum(1)), w
def fit(LT, LR, LI, M, rows=None):  # per split: gain on `rows` with shares fitted there
    G, N = np.zeros(len(M)), np.zeros(len(M)); T = LT if rows is None else LT[rows]; t1, r1, i1 = T.sum(1), LR.sum(1), LI.sum(1)
    for a, m in enumerate(M):
        A, B, D = (np.column_stack([L[:, m].sum(1), s]) for L, s in ((LR, r1), (LI, i1), (T, t1)))
        for q in (A, B, D): q[:, 1] -= q[:, 0]
        ma, mb, Va, Vb = A.mean(0), B.mean(0), np.cov(A.T) + np.eye(2) * .05, np.cov(B.T) + np.eye(2) * .05; E = np.column_stack([lg(D, ma, Va), lg(D, mb, Vb), lg(D, (ma + mb) / 2, (Va + Vb)), lg(D, np.array([ma[0], mb[1]]), np.diag([Va[0, 0], Vb[1, 1]]))]); E = np.exp(E - E.max(1, keepdims=True)) + 1e-12
        l0, _ = em(E, 3); l1, w = em(E, 4); G[a], N[a] = (l1 - l0).sum(), w[3] * len(T)
    return G, N
def one(t):
    tr, te, num, cat = C.load(t); cs = num + cat; d, m = len(cs), int(round(.4 * len(cs))); g = np.random.default_rng(7); r = tr[tr.label == 'real'][cs].reset_index(drop=True); h = g.permutation(len(r)); F, H = r.iloc[h[:len(r) // 2]].reset_index(drop=True), r.iloc[h[len(r) // 2:]].reset_index(drop=True); nt = min(len(te), 1500); te = te[cs].iloc[g.permutation(len(te))[:nt]].reset_index(drop=True); no = max(nt // 20, 20)
    fake = [pd.concat([H.iloc[g.integers(0, len(H), nt - 2 * no)], shuf(H, g).iloc[:no]] + [shuf(H, g, set(g.permutation(cs)[:d // 2])).iloc[k * no // 5:(k + 1) * no // 5] for k in range(5)]) for _ in range(2)]; parts = [te, H, shuf(H, g)] + fake; X = pd.concat(parts, ignore_index=True).astype(r.dtypes.to_dict()); E = FS.edges(F, X, num, cat, mi_min=.02, most=120); L = np.clip(E['LX'], -4, 4).astype(np.float32); cut = np.cumsum([0] + [len(p) for p in parts]); P = [L[a:b] for a, b in zip(cut, cut[1:])]
    n = comb(d, m); al = list(itertools.combinations(range(d), m)); al = al if n <= 1500 else [al[i] for i in g.permutation(n)[:1500]]; s0 = {cs.index(c) for c in CAND[t].split()} if t in CAND else {int(i) for i in np.flatnonzero(Z[t]['s'])}; al = [tuple(sorted(s0))] + [a for a in al if set(a) != s0]
    def climb(a, f):  # swaps from the best sampled splits
        cur, v = set(a), f([a])[0]
        while True:
            q = [tuple(sorted(cur - {x} | {y})) for x in cur for y in range(d) if y not in cur]; w = f(q); b = int(np.argmax(w))
            if w[b] <= v + 1e-6: return tuple(sorted(cur)), v
            cur, v = set(q[b]), w[b]
    ms = lambda q: [np.isin(E['i'], a) == np.isin(E['j'], a) for a in q]; f = lambda LT, rows=None: (lambda q: fit(LT, P[1], P[2], ms(q), rows)[0]); G, N = fit(P[0], P[1], P[2], ms(al)); top = np.argsort(-G)[:3]; best = max((climb(al[i], f(P[0])) for i in top), key=lambda x: x[1]); nm = lambda a: ' '.join(sorted(cs[i] for i in a)); mis = lambda a: len(set(a) - s0)
    out = [f'{t}: {d} columns, {len(E["mi"])} pairs, {nt} test rows, splits scored {len(al)} of {n}', f'   candidate {nm(s0)}: gain {G[0]:+.1f}, {N[0]:.0f} rows, rank {1 + int((G[1:] > G[0]).sum())} | median split {np.median(G[1:]):+.1f}, 99 % {np.quantile(G[1:], .99):+.1f} | best after climbing {nm(best[0])} {best[1]:+.1f} (columns off the candidate: {mis(best[0])})']
    q = []
    for k in range(10):
        a = g.permutation(nt); a, b = a[:nt // 2], a[nt // 2:]; Ga = fit(P[0], P[1], P[2], ms(al[1:401]), a)[0]; w = climb(al[1 + int(np.argmax(Ga))], f(P[0], a))[0]; v = fit(P[0], P[1], P[2], ms([w, tuple(sorted(s0))]), b)[0]; q.append((mis(w), v[0], v[1]))
    q = np.array(q); out.append(f'   best of a half: columns off {q[:, 0].astype(int).tolist()}, its gain on the other half {np.round(q[:, 1], 1).tolist()} | candidate there {q[:, 2].mean():+.1f}')
    z = []
    for x in P[3:]: Gn = fit(x, P[1], P[2], ms(al))[0]; z.append((Gn[0], climb(al[int(np.argmax(Gn))], f(x))[1]))
    return '\n'.join(out + ['   made-up files without G2: candidate / best split after climbing ' + ', '.join(f'{a:+.1f} / {b:+.1f}' for a, b in z)])
if __name__ == '__main__':
    for x in Parallel(2)(delayed(one)(t) for t in sys.argv[1:]): print(x, flush=True)
