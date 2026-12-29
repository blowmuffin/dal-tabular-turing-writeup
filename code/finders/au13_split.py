"""auditor R3: blind search for G2's column split in EVERY table, also where the file sees no G2 row (a wrong split hides the rows: T22, T30). The test file is explained as: real + eight other generators (ratios of the file's reader, G2 taken out) + G2 with split s, whose ratio to real comes from trees of pair log lifts (full tree against one tree in each block, lifts from the train rows). Block size round(.4 d) (engineer). All splits up to 18 columns, else hill climbing by swaps.
gain(s) = log likelihood with G2(s) minus without G2. Null: the same search on test-sized pools of real rows (lifts from the other half of the real rows, same thinning for the truth in `half` mode).
.venv/Scripts/python.exe -P research_notes/lever_hunt2/scripts/au13_split.py tables=T06,T22 [pool=test|lab] [tau=.8]"""
import os, sys, time, pickle, itertools, warnings; warnings.filterwarnings('ignore'); R0 = 'D:/kaggle/tabulardatakaggle'; sys.path[:0] = [R0 + '/src']; import numpy as np, pandas as pd, common as C, gen2_post as GP, feats_split as FS
ARM = 'gen2V2@0,1,2,3+gen2N2@0,1,2,3+gen2W2@0,1+gen2W2@0,1'; ZF = pickle.load(open(R0 + '/cache/lever_hunt2/critic/split_final.pkl', 'rb'))
def forest_masks(E, S):  # S: splits x d (0/1) -> splits x edges, maximum spanning forest inside each block (edges sorted by MI)
    ns, d = S.shape; comp = np.tile(np.arange(d), (ns, 1)); out = np.zeros((ns, len(E['i'])), np.float32)
    for k, (i, j) in enumerate(zip(E['i'], E['j'])):
        ok = np.flatnonzero((S[:, i] == S[:, j]) & (comp[:, i] != comp[:, j]))
        if not len(ok): continue
        out[ok, k] = 1; ci, cj = comp[ok, i], comp[ok, j]; c = comp[ok]; comp[ok] = np.where(c == cj[:, None], ci[:, None], c)
    return out
def gains(LX, logM, F, full, tau, it=12):  # rows x edges, log mixture ratio without G2, split masks -> gain and expected rows per split
    G, N = [], []
    base = LX @ full
    for a in range(0, len(F), 512):
        S = np.clip(tau * (LX @ F[a:a + 512].T - base[:, None]) - logM[:, None], -30, 12); R = np.exp(S); pi = np.full(R.shape[1], .02)
        for _ in range(it): q = pi * R; pi = np.clip((q / (1 - pi + q)).mean(0), 1e-5, .5)
        G.append(np.log(1 - pi + pi * R).sum(0)); N.append(pi * len(LX))
    return np.concatenate(G), np.concatenate(N)
def gains2(LX, logM, F, full, tau, NR=None, it=25):  # second form: every ratio is divided by its mean over held-out real rows NR (rows x edges), and a component 'any split' (mean ratio over up to 400 random splits) takes the rows that merely break links; gain(s) = likelihood with split s on top of that
    rng = np.random.default_rng(0); q = F[rng.permutation(len(F))[:400]]; base = LX @ full; b0 = NR @ full if NR is not None else None
    def rat(M): S = tau * (LX @ M.T - base[:, None]); c = np.log(np.exp(np.clip(tau * (NR @ M.T - b0[:, None]), -30, 12)).mean(0)) if NR is not None else 0.; return np.exp(np.clip(S - np.maximum(c, 0) - logM[:, None], -30, 12))
    bar = rat(q).mean(1); w = np.array([.95, .05]); 
    for _ in range(60): u = w[1] * bar; p = (u / (w[0] + u)).mean(); w = np.array([1 - p, p])
    l0 = np.log(w[0] + w[1] * bar).sum(); G, N = [], []
    for a in range(0, len(F), 512):
        R = rat(F[a:a + 512]); pi, ro = np.full(R.shape[1], .02), np.full(R.shape[1], w[1])
        for _ in range(it): x, y = pi * R, ro * bar[:, None]; t = 1 - pi - ro + x + y; pi, ro = np.clip((x / t).mean(0), 1e-6, .5), np.clip((y / t).mean(0), 1e-6, .5)
        G.append(np.log(1 - pi - ro + pi * R + ro * bar[:, None]).sum(0) - l0); N.append(pi * len(LX))
    return np.concatenate(G), np.concatenate(N)
def allsplits(d, m, most=20000, seed=0):
    from math import comb
    if comb(d, m) <= most: return np.array([[1 if c in q else 0 for c in range(d)] for q in itertools.combinations(range(d), m)], np.int8)
    return None
def search2(LX, logM, E, d, m, tau, NR=None, seed=0):
    full = forest_masks(E, np.zeros((1, d), int))[0]; S = allsplits(d, m)
    if S is not None: g, n = gains2(LX, logM, forest_masks(E, S), full, tau, NR); return S, g, n
    rng = np.random.default_rng(seed); S = np.zeros((3000, d), np.int8)  # large tables: 3,000 random splits, then swaps from the best eight
    for s in S: s[rng.permutation(d)[:m]] = 1
    g, n = gains2(LX, logM, forest_masks(E, S), full, tau, NR); A, B, D_ = [S], [g], [n]
    for k in np.argsort(-g)[:8]:
        s, v = S[k], g[k]
        for _ in range(15):
            nb = []
            for a in np.flatnonzero(s):
                for b in np.flatnonzero(1 - s): q = s.copy(); q[a], q[b] = 0, 1; nb.append(q)
            nb = np.array(nb); g1, n1 = gains2(LX, logM, np.concatenate([forest_masks(E, S[:400]), forest_masks(E, nb)]), full, tau, NR); g1, n1 = g1[400:], n1[400:]; A.append(nb); B.append(g1); D_.append(n1); i = int(g1.argmax())
            if g1[i] <= v + 1e-6: break
            s, v = nb[i], g1[i]
    return np.concatenate(A), np.concatenate(B), np.concatenate(D_)
def search(LX, logM, E, d, m, tau, seed=0):
    full = forest_masks(E, np.zeros((1, d), int))[0]
    if d <= 18: S = np.array([[1 if c in q else 0 for c in range(d)] for q in itertools.combinations(range(d), m)], np.int8); g, n = gains(LX, logM, forest_masks(E, S), full, tau); return S, g, n
    rng = np.random.default_rng(seed); seen = {}
    for _ in range(12):
        s = np.zeros(d, np.int8); s[rng.permutation(d)[:m]] = 1; v = -1e9
        while True:
            nb = []
            for a in np.flatnonzero(s):
                for b in np.flatnonzero(1 - s): q = s.copy(); q[a], q[b] = 0, 1; nb.append(q)
            nb = np.array(nb); g, n = gains(LX, logM, forest_masks(E, nb), full, tau); k = int(g.argmax()); [seen.__setitem__(tuple(x), (float(y), float(z))) for x, y, z in zip(nb, g, n)]
            if g[k] <= v + 1e-6: break
            s, v = nb[k], g[k]
    K = list(seen); return np.array(K, np.int8), np.array([seen[k][0] for k in K]), np.array([seen[k][1] for k in K])
def logmix(P, own):  # file probabilities -> log of (mixture without G2) / real
    P = np.clip(P, 1e-7, 1) / GP.PRI; P = np.delete(P, 2, 1); w0 = np.delete(GP.PRI, 2); w, _ = GP.em(P[own] / P[own].max(1, keepdims=True), w0 / w0.sum(), 1500); return np.log(P @ w) - np.log(P[:, 0]), w
if __name__ == '__main__':
    kw = dict(a.split('=', 1) for a in sys.argv[1:]); tau = float(kw.get('tau', .8)); pool = kw.get('pool', 'test'); out = []
    for t in kw['tables'].split(','):
        t0 = time.time(); tr, te, num, cat = C.load(t); cs = num + cat; d = len(cs); m = int(round(.4 * d)); r = tr[tr.label == 'real'].reset_index(drop=True); P, i = GP.table(t, [0, 1, 2, 3], arm=ARM); ix = pd.Series(range(len(i)), index=i); lab = tr[tr.label != 'real']; X = te if pool == 'test' else pd.concat([te, lab], ignore_index=True); own = np.arange(len(X)) < len(te); logM, w = logmix(P[ix.loc[X.row_id.astype(str)].to_numpy()], own); E = FS.edges(r, X[cs], num, cat, mi_min=.02, most=int(kw.get('most', 120))); LX = np.clip(E['LX'], -6, 6).astype(np.float32); S, g, n = search(LX, logM.astype(np.float32), E, d, m, tau); o = np.argsort(-g); ref = np.asarray(ZF[t]['s']); same = (S == ref).all(1); names = lambda s: ' '.join(sorted(c for c, q in zip(cs, s) if q)); dist = lambda s: int((s != ref).sum() / 2)
        far = [k for k in o[:4000] if (S[k] != S[o[0]]).sum() / 2 >= 3 or m < 3][:1]; print(f'{t} d {d} m {m} splits {len(S)} | best gain {g[o[0]]:.1f} rows {n[o[0]]:.0f}: {names(S[o[0]])} | next {g[o[1]]:.1f} ({names(S[o[1]])}) | best at 3+ swaps {g[far[0]] if far else np.nan:.1f} | critic split: gain {g[same][0] if same.any() else np.nan:.1f} rank {int((g > g[same][0]).sum()) if same.any() else -1}, swaps from best {dist(S[o[0]])} | {time.time() - t0:.0f}s', flush=True)
