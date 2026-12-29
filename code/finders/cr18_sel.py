"""critic R2: which bins do the OTHER big G9 tables want? Share of the pair log lift kept at 10 and at 40 bins (fine bins see the copy's grid) for test rows named G9 (posterior >= .5 and >= .7, cv seeds 0-2 pooled) once by arm V (20-bin copy) and once by arm E (50 bins, noise 12): each choice leans to its own copy, so only what both show counts.
T38 labeled rows: all 50 against those each arm would have named = size of the lean.
.venv/Scripts/python.exe -P research_notes/lever_hunt2/scripts/cr18_sel.py"""
import sys; sys.argv += ['tables=none']; sys.path.insert(0, 'D:/kaggle/tabulardatakaggle/research_notes/lever_hunt2/scripts'); from cr12_g9pairs import *; import gen2_post as GP
def meas(t):
    tr, te, num, cat = C.load(t); cs = num + cat; R = tr[tr.label == 'real'][cs].reset_index(drop=True); M = {}
    for nb in (10, 40):
        rng = np.random.default_rng([C.tnum(t), 6]); f = binner(R, num, cat, nb); I = f(R); Lf = lifts(I); per = np.concatenate([np.column_stack([I[rng.permutation(len(I)), j] for j in range(len(cs))]) for _ in range(3)]); at = lambda l, q, k: l[np.minimum(q[:, k[0]], l.shape[0] - 1), np.minimum(q[:, k[1]], l.shape[1] - 1)]
        E0 = {k: at(l, per, k).mean() for k, l in Lf.items()}; S0 = {k: at(l, per, k).std() for k, l in Lf.items()}; h = rng.random(len(R)) < .5; H = f(R[h]); L2 = lifts(f(R[~h])); sc = {k: at(L2[k], H, k).mean() - at(L2[k], per, k).mean() for k in Lf}; ks = [k for k in Lf if sc[k] > .02]; w = np.array([sc[k] ** 2 / S0[k] ** 2 for k in ks]); w /= w.sum()
        M[nb] = lambda Y, f=f, Lf=Lf, E0=E0, sc=sc, ks=ks, w=w, at=at: (lambda Q: sum(wi * (at(Lf[k], Q, k) - E0[k]) / sc[k] for wi, k in zip(w, ks)))(f(Y[cs]))
    return tr, te, num, cat, R, M
if __name__ == '__main__':
    for t in ('T38', 'T22', 'T20', 'T08', 'T28'):
        tr, te, num, cat, R, M = meas(t); lat = G.lattices(t, num, cat); A = pd.concat([tr, te]); A.index = A.row_id.astype(str); o = []
        for nme, k in (('copy 20 / .8', 'dt:20,0.8,1,2,12,a'), ('copy 50 / 12', 'dt:50,12,1,2,12,a'), ('copy 50 / 5', 'dt:50,5,1,2,12,a'), ('copy 100 / 20', 'dt:100,20,1,2,12,a')): hh = np.random.default_rng([0, 1]).random(len(R)) < .5; Y = zoo.sample(k, R[hh].reset_index(drop=True), num, cat, np.random.default_rng([1, C.tnum(t), 3]), 2000, lat); o.append((nme, 2000, *[M[n](Y).mean() for n in (10, 40)], np.nan))
        lab = tr[tr.label == 'G9']
        if len(lab): v = [M[n](lab) for n in (10, 40)]; o.append(('labeled, all', len(lab), v[0].mean(), v[1].mean(), v[1].std() / len(lab) ** .5))
        for a in 'VE':
            nam, ln = {.5: [], .7: []}, []
            for s in (0, 1, 2):
                z = np.load(f'{C.CACHE}/icl_gen2{a}2_cv_s{s}_{t}.npz'); i = z['tid'].astype(str); P = np.clip(z['PT'].mean((0, 1)).astype(float), 1e-7, 1) / GP.PRI; un = np.char.startswith(i, 'U_'); q, _ = GP.em(P[un] / P[un].max(1, keepdims=True), GP.PRI.copy(), 2000, None); W = P * np.maximum(q, 1e-3); W /= W.sum(1, keepdims=True); [nam[c].extend(x[2:] if x[2:] in A.index else x for x in i[un & (W[:, 9] >= c)]) for c in nam]; g9 = np.isin(i, lab.row_id.astype(str)); ln.extend(i[g9 & (W[:, 9] >= .5)])
            for c in nam:
                Y = A.loc[[x for x in nam[c] if x in A.index]]
                if len(Y) > 20: v = [M[n](Y) for n in (10, 40)]; o.append((f'test rows named by {a} >= {c}', len(Y) // 3, v[0].mean(), v[1].mean(), v[1].std() / (len(Y) / 3) ** .5))
            if len(ln) > 20: Y = A.loc[ln]; v = [M[n](Y) for n in (10, 40)]; o.append((f'labeled named by {a} >= .5', len(Y) // 3, v[0].mean(), v[1].mean(), v[1].std() / (len(Y) / 3) ** .5))
        print(t); print(pd.DataFrame(o, columns=['rows', 'n', 'kept 10 bins', 'kept 40 bins', 'se']).round(3).to_string(index=False), flush=True)
