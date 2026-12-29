"""critic R1: ONE fixed rule for G2's column split in every table (the same code for all tables; the rule about twins was worded after one pair of test rows in T22 had been looked at beside that table's labeled answer and after the shared columns of four pairs in T17 had been looked at; no row was labeled by hand): block size round(.4 d) (engineer), pair log lifts of the test rows weighted by P(G2) of the file (>= .3) + labeled G2 rows where the table has them, and twins (scout-forensic): two test rows that share >= 4 rare numeric values
(<= 3 rows of train + test hold the value), in tables where NO pair of train rows shares 4: columns with a shared rare value lie in one block, columns that differ lie in the other. Each violated twin column costs 6 nats (the clip of the lifts). Output: cache/lever_hunt2/critic/split_final.pkl {table: s}, distance to the splits in use (test, seeds 0-3).
.venv/Scripts/python.exe -P research_notes/lever_hunt2/scripts/cr06_split.py"""
import sys, pickle, itertools; R = 'D:/kaggle/tabulardatakaggle'; sys.path[:0] = [R + '/src']; import numpy as np, pandas as pd, common as C, gen2_post as GP, feats_split as FS; from joblib import Parallel, delayed; from collections import Counter
Z = pickle.load(open(R + '/cache/lever_hunt2/engineer/g2split_lab.pkl', 'rb')); ARM = 'gen2V2@0,1,2,3+gen2N2@0,1,2,3+gen2W2@0,1+gen2W2@0,1'
def pairs(F, num, cnt, k=4):
    c = Counter()
    for f in num:
        v = F[f].to_numpy(); m = cnt[f].reindex(v).fillna(0).to_numpy() <= 3
        for _, g in pd.Series(np.flatnonzero(m)).groupby(v[m]): 
            if 1 < len(g) <= 3: c.update(itertools.combinations(sorted(g), 2))
    return [p for p, n in c.items() if n >= k]
def one(t):
    tr, te, num, cat = C.load(t); cs = num + cat; d = len(cs); r = tr[tr.label == 'real'].reset_index(drop=True); lab = tr[tr.label == 'G2']; P, i = GP.table(t, [0, 1, 2, 3], arm=ARM); ix = pd.Series(range(len(i)), index=i).loc[te.row_id.astype(str)].to_numpy(); P = P[ix]; n2 = GP.shares(np.clip(P, 1e-6, 1))[2] * len(te); w = np.where(P[:, 2] / P[:, 1:].sum(1) * (1 - P[:, 0]) >= .3, P[:, 2], 0); X = pd.concat([te[cs], lab[cs]], ignore_index=True); E = FS.edges(r, X, num, cat, mi_min=.02, most=400); L = np.clip(E['LX'], -6, 6); W = np.zeros((d, d)); W[E['i'], E['j']] = np.r_[w, np.ones(len(lab))] @ L; W += W.T
    cnt = {f: pd.concat([r[f], te[f]]).value_counts() for f in num}; tw = pairs(te, num, cnt); nat = pairs(r, num, cnt); use = tw if not nat else []
    for a, b in use:
        x, y = te.iloc[a], te.iloc[b]; sh = [j for j, c in enumerate(cs) if c in num and x[c] == y[c] and cnt[c].get(x[c], 0) <= 3]; df = [j for j, c in enumerate(cs) if str(x[c]) != str(y[c])]
        for j in sh:
            for q in sh:
                if q != j: W[j, q] += 6 / max(1, len(sh) - 1)
            for q in df: W[j, q] -= 6 / len(sh); W[q, j] -= 6 / len(sh)
    m, rng, F = int(round(.4 * d)), np.random.default_rng(0), {}
    for _ in range(80):
        s = np.zeros(d, int); s[rng.permutation(d)[:m]] = 1
        while True:
            w1, w0 = W @ s, W @ (1 - s); a, b = np.flatnonzero(s), np.flatnonzero(1 - s); D = (w0[a] - w1[a])[:, None] + (w1[b] - w0[b])[None] - 2 * W[np.ix_(a, b)]; q = np.unravel_index(D.argmax(), D.shape)
            if D[q] <= 1e-9: break
            s[a[q[0]]], s[b[q[1]]] = 0, 1
        F[tuple(s if d != 2 * m else s ^ s[0])] = float((W * np.equal.outer(s, s)).sum() / 2)
    f = sorted(F.items(), key=lambda a: -a[1]); s = np.array(f[0][0]); w1, w0 = W @ s, W @ (1 - s); a, b = np.flatnonzero(s), np.flatnonzero(1 - s); D = -((w0[a] - w1[a])[:, None] + (w1[b] - w0[b])[None] - 2 * W[np.ix_(a, b)]); q = np.unravel_index(D.argmin(), D.shape); di = lambda o: int(min((o != s).sum(), (o == s).sum())); return t, dict(cs=cs, s=s, n2=n2, nl=len(lab), tw=len(tw), nat=len(nat), old=[di(np.array(o)) for o in Z[t]['old'] if o is not None], eng=di(np.asarray(Z[t]['s'])), margin=float(D.min()), swap=f'{cs[a[q[0]]]}~{cs[b[q[1]]]}', small=sorted(cs[j] for j in a))
if __name__ == '__main__':
    O = dict(Parallel(3)(delayed(one)(t) for t in C.TABLES if Z[t] is not None)); pickle.dump(O, open(R + '/cache/lever_hunt2/critic/split_final.pkl', 'wb'))
    for t, o in O.items():
        if o['n2'] >= 10 or o['nl'] or o['tw']: print(t, f"d {len(o['cs'])} EM G2 rows {o['n2']:.0f} labels {o['nl']} twins test {o['tw']} train {o['nat']} | wrong columns in use {o['old']} against engineer {o['eng']} | cheapest swap {o['margin']:.1f} {o['swap']} | small", ' '.join(o['small']))
