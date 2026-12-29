"""critic R2: which column pairs does the TRUE G9 keep? Pair log lift of the labeled G9 rows (bins of the real rows), as a share of what held-out real rows give (1 = pair kept whole, 0 = independent). Next to it copies: 20 bins (file), 50 bins noise 12 (A163), and noise-free trees with other laws.
.venv/Scripts/python.exe -P research_notes/lever_hunt2/scripts/cr12_g9pairs.py tables=T38,T28,.. [nb=10] [kinds=..;..]"""
import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'D:/kaggle/tabulardatakaggle/src')
import numpy as np, pandas as pd, common as C, zoo, gen2_dump as G
kw = dict(a.split('=', 1) for a in sys.argv[1:]); NB = int(kw.get('nb', 10)); KS = kw.get('kinds', 'dt:20,0.8,1,2,12,a;dt:50,12,1,2,12,a').split(';')
def binner(R, num, cat, nb):
    e = {}
    for c in num: v, k = np.unique(R[c].to_numpy(float), return_counts=True); e[c] = (np.unique(np.quantile(R[c].to_numpy(float), np.linspace(0, 1, nb + 1)[1:-1])), v[k >= len(R) / nb])
    lv = {c: {x: i for i, x in enumerate(sorted(R[c].astype(str).unique()))} for c in cat}
    def f(X):
        o = []
        for c in num: x = X[c].to_numpy(float); b = np.searchsorted(e[c][0], x, 'right'); [np.putmask(b, x == v, 1000 + i) for i, v in enumerate(e[c][1])]; o.append(np.unique(np.r_[np.arange(nb), 1000 + np.arange(len(e[c][1])), b], return_inverse=True)[1][-len(x):] if len(x) else b)
        for c in cat: o.append(np.array([lv[c].get(x, 0) for x in X[c].astype(str)]))
        return np.stack(o, 1)
    return f
def lifts(QR, a=.5):
    d = QR.shape[1]; L = {}
    for i in range(d):
        for j in range(i): ki, kj = QR[:, i].max() + 1, QR[:, j].max() + 1; c = np.zeros((ki, kj)); np.add.at(c, (QR[:, i], QR[:, j]), 1); n = c.sum(); pi, pj = c.sum(1) / n, c.sum(0) / n; q = np.outer(pi, pj); L[i, j] = np.log((c + 5 * q) / (n + 5) / np.maximum(q, 1e-12)) * (q > 0)
    return L
if __name__ == '__main__':
    for t in kw['tables'].split(','):
        tr, te, num, cat = C.load(t); cs = num + cat; R = tr[tr.label == 'real'][cs].reset_index(drop=True); X = tr[tr.label == 'G9'][cs]; rng = np.random.default_rng([C.tnum(t), 5]); h = rng.random(len(R)) < .6; A, H = R[h].reset_index(drop=True), R[~h]; f = binner(A, num, cat, NB); Lf = lifts(f(A)); lat = G.lattices(t, num, cat); S = {'real': H, 'true': X}
        for k in KS: S[k] = zoo.sample(k, A, num, cat, np.random.default_rng([1, C.tnum(t)]), 2000, lat)
        Q = {k: f(v) for k, v in S.items()}; I = f(A); per = np.column_stack([I[rng.permutation(len(I)), j] for j in range(len(cs))]); o = []
        for (i, j), l in Lf.items():
            m = lambda q: l[np.minimum(q[:, i], l.shape[0] - 1), np.minimum(q[:, j], l.shape[1] - 1)]; e0 = m(per).mean(); e1 = m(Q['real']).mean(); sc = max(e1 - e0, 1e-9); o.append(dict(a=cs[i], b=cs[j], ka=l.shape[0], kb=l.shape[1], MI=round(e1, 3), **{k: round((m(q).mean() - e0) / sc, 2) for k, q in Q.items() if k != 'real'}, se=round(m(Q['true']).std() / sc / max(len(X), 1) ** .5, 2)))
        o = pd.DataFrame(o).sort_values('MI', ascending=False); print(t, 'real', len(R), 'cols', len(cs)); print(o.head(int(kw.get('top', 22))).to_string(index=False))
