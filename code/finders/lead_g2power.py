"""Lead: power and null of lead_g2hidden.py. Made-up test files = held-out real rows + our own copies of the other eight generators in the numbers the file finds (EM of the c10 arms), without G2 or with K rows of G2(candidate split). Read with the candidate split alone and (null and test file) with the best split after a search.
T22 also: K = 30 LABELED G2 rows put into the real test file: does the method see true G2 rows at all?
.venv/Scripts/python.exe -P research_notes/lever_hunt2/scripts/lead_g2power.py T22 T21 T30"""
import sys, itertools; sys.path.insert(0, 'D:/kaggle/tabulardatakaggle/research_notes/lever_hunt2/scripts'); from lead_g2hidden import *; import zoo, gen2_post as GP
KIND = {1: 'rs:.05,.15,u,m', 4: 'seq:20,n,1', 5: 'sm:5,r,c,a', 7: 'lc:15,1,g', 8: 'pb:40,0,0,w', 9: 'dt:20,0.8,1,2,12,a'}; ARM = 'gen2V2@0,1,2,3+gen2N2@0,1,2,3+gen2W2@0,1,2,3+gen2W2@0,1,2,3'
def run(t):
    tr, te, num, cat = C.load(t); cs = num + cat; d = len(cs); g = np.random.default_rng(11); R0 = tr[tr.label == 'real'][cs].reset_index(drop=True); h = g.permutation(len(R0)); F, H = R0.iloc[h[:len(R0) // 2]].reset_index(drop=True), R0.iloc[h[len(R0) // 2:]].reset_index(drop=True); ids = te.row_id.astype(str)
    P, i = GP.table(t, [0, 1, 2, 3], arm=ARM); un = np.isin(i, ids); Q = np.clip(P[un], 1e-7, 1) / GP.PRI; w, _ = GP.em(Q / Q.max(1, keepdims=True), GP.PRI.copy(), 2000); n = np.round(w * un.sum()).astype(int); te = te[cs].reset_index(drop=True); s0 = tuple(sorted(cs.index(c) for c in CAND[t].split())); small = [cs[k] for k in s0]
    M, dec = zoo.enc(R0, cat); isc = np.array([c in cat for c in cs]); lat = {j: zoo.lattices(R0[c].to_numpy(float), te[c].to_numpy(float)) for j, c in enumerate(cs) if c in num}; nn = np.load(f'{R}/cache/tv1/gen_nn_test_s1_{t}.npz'); big = {k: zoo.sample(v, H, num, cat, g, 600, lat)[cs] for k, v in KIND.items()}
    for k in (3, 6): big[k] = zoo.to_frame(zoo.snap(nn[f'G{k}_0'][:600], M, isc, lat), R0, cat, dec)[cs]
    def g2(k): a, b = H.iloc[g.integers(0, len(H), k)].reset_index(drop=True), H.iloc[g.integers(0, len(H), k)].reset_index(drop=True); return pd.DataFrame({c: (a if c in small else b)[c] for c in cs})
    def file(k): return pd.concat([H.iloc[g.choice(len(H), min(n[0], len(H)), replace=n[0] > len(H))]] + [big[j].iloc[g.integers(0, 600, n[j])] for j in big if n[j]] + ([g2(k)] if k else []), ignore_index=True)
    ks = [0] * 12 + [15] * 6 + [30] * 6; files = [te] + [file(k) for k in ks]; extra = []
    if t == 'T22': L2 = tr[tr.label == 'G2'][cs].reset_index(drop=True); extra = [pd.concat([te, L2.iloc[g.permutation(50)[:30]]], ignore_index=True) for _ in range(4)]
    parts = [H, shuf(H, g)] + files + extra; X = pd.concat([p[cs].astype({c: str for c in cat}) for p in parts], ignore_index=True)
    for c in cat: X[c] = pd.Categorical(X[c], categories=[str(v) for v in R0[c].cat.categories]); F[c] = pd.Categorical(F[c].astype(str), categories=[str(v) for v in R0[c].cat.categories])
    E = FS.edges(F, X, num, cat, mi_min=.02, most=120); L = np.clip(E['LX'], -4, 4).astype(np.float32); cut = np.cumsum([0] + [len(p) for p in parts]); P_ = [L[a:b] for a, b in zip(cut, cut[1:])]; ms = lambda q: [np.isin(E['i'], a) == np.isin(E['j'], a) for a in q]; sc = lambda x, q: fit(x, P_[0], P_[1], ms(q)); T = P_[2:]
    al = list(itertools.combinations(range(d), len(s0))); al = al if len(al) <= 700 else [al[k] for k in g.permutation(len(al))[:700]]
    def best(x):
        G = sc(x, al)[0]; cur, v = set(al[int(np.argmax(G))]), G.max()
        while True:
            q = [tuple(sorted(cur - {a} | {b})) for a in cur for b in range(d) if b not in cur]; w_ = sc(x, q)[0]; b = int(np.argmax(w_))
            if w_[b] <= v + 1e-6: return v
            cur, v = set(q[b]), w_[b]
    c = [sc(x, [s0]) for x in T]; v = [float(a[0][0]) for a in c]; r = [float(a[1][0]) for a in c]; f = lambda z: ' '.join(f'{x:+.0f}' for x in z); nb = [best(x) for x in T[1:6]]
    o = [f'{t}: rows the file finds (real, G1..G9) {n.tolist()}', f'   candidate split: TEST FILE {v[0]:+.1f} ({r[0]:.0f} rows) | made-up files without G2 {f(v[1:13])} | with 15 rows {f(v[13:19])} | with 30 rows {f(v[19:25])} (rows found {np.mean(r[19:25]):.0f})', f'   best split of a search: test file {best(T[0]):+.1f} | made-up files without G2 {f(nb)}']
    if extra: o.append(f'   test file + 30 labeled G2 rows: {f(v[25:])} (rows found {np.mean(r[25:]):.0f})')
    return '\n'.join(o)
if __name__ == '__main__':
    for x in Parallel(3)(delayed(run)(t) for t in sys.argv[1:]): print(x, flush=True)
