"""Lead, A215: blind search for G2's split in every table, no labels, same likelihood as lead_g2power.py. Test file = all test rows. The gain of the best split is only worth something against the best split of the same search on made-up files WITHOUT G2 (held-out real rows + our own copies of the other eight in the numbers of the file, 6 files); power: 3 files with K rows of G2 with a random split of .4 d columns, K = 3 % of the test rows, at least 15: is the split found (columns off)?
.venv/Scripts/python.exe -P research_notes/lever_hunt2/scripts/lead_g2scan.py out=cache/lever_hunt2/lead/g2scan.csv jobs=2 T16 T23 ..."""
import os, sys; sys.path.insert(0, 'D:/kaggle/tabulardatakaggle/research_notes/lever_hunt2/scripts'); import lead_g2hidden as H0; from lead_g2hidden import *; import zoo, gen2_post as GP; from lead_g2power import KIND, ARM
def run(t):
    tr, te, num, cat = C.load(t); cs = num + cat; d = len(cs); m = int(round(.4 * d)); g = np.random.default_rng([215, C.tnum(t)]); R0 = tr[tr.label == 'real'][cs].reset_index(drop=True); h = g.permutation(len(R0)); F, H = R0.iloc[h[:len(R0) // 2]].reset_index(drop=True), R0.iloc[h[len(R0) // 2:]].reset_index(drop=True); ids = te.row_id.astype(str)
    P, i = GP.table(t, [0, 1, 2, 3], arm=ARM); un = np.isin(i, ids); Q = np.clip(P[un], 1e-7, 1) / GP.PRI; w, _ = GP.em(Q / Q.max(1, keepdims=True), GP.PRI.copy(), 2000); n = np.round(w * un.sum()).astype(int); te = te[cs].reset_index(drop=True); K = max(15, int(.03 * len(te))); z = tuple(int(x) for x in np.flatnonzero(Z[t]['s']))
    M, dec = zoo.enc(R0, cat); isc = np.array([c in cat for c in cs]); lat = {j: zoo.lattices(R0[c].to_numpy(float), te[c].to_numpy(float)) for j, c in enumerate(cs) if c in num}; nn = np.load(f'{R}/cache/tv1/gen_nn_test_s1_{t}.npz'); big = {k: zoo.sample(v, H, num, cat, g, 600, lat)[cs] for k, v in KIND.items()}
    for k in (3, 6): big[k] = zoo.to_frame(zoo.snap(nn[f'G{k}_0'][:600], M, isc, lat), R0, cat, dec)[cs]
    def g2(k, s): a, b = (H.iloc[g.integers(0, len(H), k)].reset_index(drop=True) for _ in range(2)); return pd.DataFrame({c: (a if q in s else b)[c] for q, c in enumerate(cs)})
    def file(s=None): return pd.concat([H.iloc[g.choice(len(H), n[0] + n[2], replace=n[0] + n[2] > len(H))]] + [big[j].iloc[g.integers(0, 600, n[j])] for j in big if n[j]] + ([g2(K, s)] if s else []), ignore_index=True)
    true = [tuple(sorted(g.permutation(d)[:m].tolist())) for _ in range(3)]; parts = [H, shuf(H, g), te] + [file() for _ in range(6)] + [file(s) for s in true]; X = pd.concat([p[cs].astype({c: str for c in cat}) for p in parts], ignore_index=True)
    for c in cat: lv = [str(v) for v in R0[c].cat.categories]; X[c] = pd.Categorical(X[c], categories=lv); F[c] = pd.Categorical(F[c].astype(str), categories=lv)
    E = FS.edges(F, X, num, cat, mi_min=.02, most=120)
    if E is None: return dict(t=t, note='no pairs')
    L = np.clip(E['LX'], -4, 4).astype(np.float32); cut = np.cumsum([0] + [len(p) for p in parts]); P_ = [L[a:b] for a, b in zip(cut, cut[1:])]; ms = lambda q: [np.isin(E['i'], a) == np.isin(E['j'], a) for a in q]; sc = lambda x, q: fit(x, P_[0], P_[1], ms(q)); T = P_[2:]
    al = list(itertools.combinations(range(d), m)) if comb(d, m) <= 700 else sorted({tuple(sorted(g.permutation(d)[:m].tolist())) for _ in range(700)})
    def best(x):
        G = sc(x, al)[0]; out = None
        for a in np.argsort(-G)[:2]:
            cur, v = set(al[a]), G[a]
            while True:
                q = [tuple(sorted(cur - {u} | {w_})) for u in cur for w_ in range(d) if w_ not in cur]; k = sc(x, q)[0]; b = int(np.argmax(k))
                if k[b] <= v + 1e-6: break
                cur, v = set(q[b]), k[b]
            if out is None or v > out[1]: out = (tuple(sorted(cur)), v)
        return out
    b = best(T[0]); nu = [best(x)[1] for x in T[1:7]]; pw = [best(x) for x in T[7:10]]; off = lambda a, s: min(len(set(a) - set(s)), len(set(a) & set(s)) if 2 * m == d else 99)
    return dict(t=t, d=d, m=m, pairs=len(E['mi']), file_G2=int(n[2]), test=round(b[1], 1), rows=int(sc(T[0], [b[0]])[1][0]), null_max=round(max(nu), 1), null_mean=round(np.mean(nu), 1), critic=round(float(sc(T[0], [z])[0][0]), 1), off_critic=off(b[0], z), K=K, with_G2=' '.join(f'{p[1]:.0f}/{off(p[0], s)}' for p, s in zip(pw, true)), split=' '.join(cs[a] for a in b[0]))
if __name__ == '__main__':
    kw = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); os.makedirs(os.path.dirname(kw['out']), exist_ok=True); ts = [a for a in sys.argv[1:] if '=' not in a]
    for r in Parallel(int(kw.get('jobs', 2)), return_as='generator')(delayed(run)(t) for t in ts): pd.DataFrame([r]).to_csv(kw['out'], mode='a', header=not os.path.exists(kw['out']), index=False); print({k: v for k, v in r.items()}, flush=True)
