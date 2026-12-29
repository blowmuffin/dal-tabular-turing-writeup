"""auditor R3: G2's split from the rows that the split-free reader (au17) holds. Score of a split = sum over rows of posterior x log ratio of the pair-lift tree with the links across the blocks cut, minus its mean over held-out real rows (au13 gains2 way); swaps from 60 starts + the best of the votes. Bootstrap of the rows (25 times): how far is the best split from the full-sample one. No label.
MARK, written before the first run (12-25 06:1x): a split is usable if the median bootstrap distance is <= 1 swap. Known answers: T21 (au13, by likelihood), T31, T06, T03, T13, T20-like tables with a certain split.
.venv/Scripts/python.exe -P research_notes/lever_hunt2/scripts/au19_split.py tables=T35 [boot=25] [write=1: best six distinct optima + critic's to cand_<t>.pkl for au16]"""
import sys; MYARG = dict(a.split('=', 1) for a in sys.argv[1:]); sys.argv = ['x', 'pool=test']; sys.path.insert(0, 'D:/kaggle/tabulardatakaggle/research_notes/lever_hunt2/scripts'); from au14_null import *; from au03_choose import em as em_
D = R0 + '/cache/lever_hunt2/auditor'; A1 = [0, 1, 3, 4, 5, 6, 7, 8, 9, 10]; MINE = MYARG
for t in MINE['tables'].split(','):
    t0 = time.time(); tr, te, num, cat = C.load(t); cs = num + cat; d = len(cs); m = int(round(.4 * d)); f32 = lambda X: X.assign(**{c: X[c].astype(np.float32).astype(float) for c in num}); r = f32(tr[tr.label == 'real'].reset_index(drop=True)); z = np.load(f'{D}/fit_pG/R_{t}.npz'); A = f32(te).set_index(te.row_id.astype(str)); ids = z['tid'].astype(str); own = np.isin(ids, A.index); X = A.loc[ids[own], cs].reset_index(drop=True); Q = []
    for f in (0, 1):
        for s in (0, 1): L = z[f'LT{f}_{s}'][own][:, A1]; w, _ = em_(L); P = L + np.log(np.maximum(w, 1e-12)); P = np.exp(P - P.max(1, keepdims=True)); Q.append((P / P.sum(1, keepdims=True))[:, 9])
    a = np.mean(Q, 0); keep = a > .1; a = a[keep]; X = X[keep].reset_index(drop=True); kw_ = dict(mi_min=.02, most=80); E = FS.edges(r, X, num, cat, **kw_); LX = np.clip(E['LX'], -6, 6); NR = norm_rows(r, cs, num, cat, E, kw_); full = forest_masks(E, np.zeros((1, d), int))[0]; tau = .8; b0 = NR @ full; bx = LX @ full; cache = {}
    def val(S, wt):  # splits x -> score per split; tree masks and normaliser kept
        new = [tuple(s) for s in S if tuple(s) not in cache]
        for i in range(0, len(new), 512):
            q = np.array(new[i:i + 512]); M = forest_masks(E, q).astype(float); c = np.log(np.exp(np.clip(tau * (NR @ M.T - b0[:, None]), -30, 12)).mean(0)); V = tau * (LX @ M.T - bx[:, None]) - np.maximum(c, 0)
            for k, s in enumerate(new[i:i + 512]): cache[s] = V[:, k].astype(np.float32)
        return np.array([cache[tuple(s)] @ wt for s in S])
    def climb(wt, starts, rng, extra=()):
        S = np.zeros((starts, d), int)
        for s in S: s[rng.permutation(d)[:m]] = 1
        S = np.concatenate([S] + [np.array(e)[None] for e in extra]); v = val(S, wt); F = {}
        for k in np.argsort(-v)[:max(6, len(extra))]:
            s, b = S[k], v[k]
            while True:
                nb = []; 
                for i in np.flatnonzero(s):
                    for j in np.flatnonzero(1 - s): q = s.copy(); q[i], q[j] = 0, 1; nb.append(q)
                u = val(nb, wt); i = int(u.argmax())
                if u[i] <= b + 1e-9: break
                s, b = nb[i], u[i]
            F[tuple(s)] = b
        return sorted(F.items(), key=lambda x: -x[1])
    rng = np.random.default_rng(int(t[1:])); ref = np.asarray(ZF[t]['s']); nm = lambda s: ' '.join(sorted(c for c, q in zip(cs, s) if q)); di = lambda s, q: int(np.abs(np.array(s) - np.array(q)).sum() / 2); T = climb(a, 400, rng, [ref] + ([np.array(x) for x in pickle.load(open(f'{D}/cand_{t}.pkl', 'rb'))['S'][:3]] if os.path.exists(f'{D}/cand_{t}.pkl') and pickle.load(open(f'{D}/cand_{t}.pkl', 'rb'))['cs'] == cs else [])); B = []
    for _ in range(int(MINE.get('boot', 25))): bw = np.bincount(rng.integers(0, len(a), len(a)), minlength=len(a)) * a; B.append(climb(bw, 60, rng, [T[0][0]])[0][0])
    dd = [di(b, T[0][0]) for b in B]; print(f'{t} d {d} block {m} rows {a.sum():.0f} | ' + ' | '.join(f'{v:.1f} {nm(s)}' for s, v in T[:3]) + f' | critic {val([ref], a)[0]:.1f}, {di(ref, T[0][0])} swaps off | bootstrap distance median {np.median(dd):.0f} max {max(dd)} | {time.time() - t0:.0f}s', flush=True)
    if MINE.get('write') == '1': pickle.dump(dict(cs=cs, S=np.array([np.array(s) for s, _ in T[:6]]), g=np.array([v for _, v in T[:6]]), n=np.zeros(6), ref=ref), open(f'{D}/cand_{t}.pkl', 'wb'))
