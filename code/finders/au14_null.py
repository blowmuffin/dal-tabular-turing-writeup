"""auditor R3: is the best split of au13 more than luck? Same search on made-up test files WITHOUT G2: real rows of one half of train + held-out copies of the other eight generators at the EM counts (their ratios from the LightGBM reader of au02), lifts from the other half of the real rows. With add=<n>: n G2 rows on a random split of the right size glued from the pool's own real half are thrown in: how often is the split found?
The real test file is read twice: with the ratios of the file and with those of the same LightGBM reader (the fair comparison to the null).
MARK, written before the first run (12-25 05:5x): a table holds hidden G2 rows if its gain (LightGBM ratios) is above all 8 null pools and above their mean + 4 sd, and the file reader's gain is above the null mean + 4 sd too.
.venv/Scripts/python.exe -P research_notes/lever_hunt2/scripts/au14_null.py tables=T21,.. [reps=8] [add=0,30] -> cache/lever_hunt2/auditor/null.csv"""
import sys; MINE = dict(a.split('=', 1) for a in sys.argv[1:]); sys.path.insert(0, 'D:/kaggle/tabulardatakaggle/research_notes/lever_hunt2/scripts'); from au13_split import *
D = R0 + '/cache/lever_hunt2/auditor'; tau = float(MINE.get('tau', .8)); REP = int(MINE.get('reps', 8)); ADD = [int(a) for a in MINE.get('add', '0').split(',')]; KEEP = [0, 1, 3, 4, 5, 6, 7, 8, 9]
def held(t, cs, cat, R):  # held-out rows of the LightGBM reader with raw columns and ids, order as in au02
    z = np.load(f'{D}/fit/R_{t}.npz'); o = []
    for f in (0, 1):
        s = 1 - f; q = np.load(f'{R0}/cache/tv{s}/icl_gin2_test_s{s}_{t}.npz'); a = np.load(f'{D}/feat/au_s{s}_{t}.npz'); X, ids = [], []
        for si in (0, 1): X += [q[f'rx{si}'][:, -len(cs):], a[f'ax{si}'][:, -len(cs):]]; r = q['rid'].astype(str)[q['half'] != (si == 0)]; ids += [np.r_[r, np.full(len(q[f'rx{si}']) - len(r), '')], np.full(len(a[f'ax{si}']), '')]
        X = np.concatenate(X); F = pd.DataFrame({c: X[:, j].astype(float) for j, c in enumerate(cs)}); 
        for c in cat: F[c] = pd.Categorical.from_codes(X[:, cs.index(c)].astype(int), categories=R[c].cat.categories)
        o.append((F, np.concatenate(ids), z[f'y{f}'], z[f'LR{f}']))
    return o, z
def mix(L, w): m = L[:, KEEP].astype(float); a = (m + np.log(w)).max(1); return a + np.log(np.exp(m + np.log(w) - a[:, None]).sum(1)) - L[:, 0]
def em9(L): m = L[:, KEEP].astype(float); return GP.em(np.exp(m - m.max(1, keepdims=True)), np.r_[.7, np.full(8, .3 / 8)], 500, None)[0]
def halfE(r, X, num, cat, seed, kw_):  # lifts from one half of the real rows, read on the other half: normaliser of the ratios
    h = np.random.default_rng(seed).random(len(r)) < .5; e = FS.edges(r[h].reset_index(drop=True), r.loc[~h, X].reset_index(drop=True), num, cat, **kw_); return e
def norm_rows(r, cs, num, cat, E, kw_):  # rows x edges of E for held-out real rows (edges of E that the half also has, others 0)
    h = np.random.default_rng(99).random(len(r)) < .5; out = np.zeros((int((~h).sum()), len(E['i'])), np.float32); e = FS.edges(r[h].reset_index(drop=True), r.loc[~h, cs].reset_index(drop=True), num, cat, mi_min=0., most=10 ** 6); pos = {(i, j): k for k, (i, j) in enumerate(zip(e['i'], e['j']))}
    for k, q in enumerate(zip(E['i'], E['j'])):
        if q in pos: out[:, k] = np.clip(e['LX'][:, pos[q]], -6, 6)
    return out
if __name__ == '__main__':
    out = []; F2 = MINE.get('form', '2') == '2'; SE = (lambda LX, l, E, d, m, tau, NR, s=0: search2(LX, l, E, d, m, tau, NR, s)) if F2 else (lambda LX, l, E, d, m, tau, NR, s=0: search(LX, l, E, d, m, tau, s))
    for t in MINE['tables'].split(','):
        t0 = time.time(); tr, te, num, cat = C.load(t); f32 = lambda X: X.assign(**{c: X[c].astype(np.float32).astype(float) for c in num}); cs = num + cat; d = len(cs); m = int(round(.4 * d)); r = f32(tr[tr.label == 'real'].reset_index(drop=True)); te = f32(te); H, z = held(t, cs, cat, r); kw_ = dict(mi_min=.02, most=80); nm = lambda s: ' '.join(sorted(c for c, q in zip(cs, s) if q))
        P, i = GP.table(t, [0, 1, 2, 3], arm=ARM); ix = pd.Series(range(len(i)), index=i).loc[te.row_id.astype(str)].to_numpy(); logF, _ = logmix(P[ix], np.arange(len(ix))); E = FS.edges(r, te[cs], num, cat, **kw_); LX = np.clip(E['LX'], -6, 6).astype(np.float32); NR = norm_rows(r, cs, num, cat, E, kw_); S, g, n = SE(LX, logF.astype(np.float32), E, d, m, tau, NR); a = int(g.argmax()); tid = pd.Series(range(len(z['tid'])), index=z['tid'].astype(str)).loc[te.row_id.astype(str)].to_numpy(); LL = np.mean([z[f'LT{f}_{s}'][tid] for f in (0, 1) for s in (0, 1)], 0); w = em9(LL); S2, g2, n2 = SE(LX, mix(LL, w).astype(np.float32), E, d, m, tau, NR); b = int(g2.argmax()); cnt = np.round(w * len(te)).astype(int)
        row = dict(t=t, d=d, file_gain=g[a], file_rows=n[a], file_split=nm(S[a]), lgb_gain=g2[b], lgb_rows=n2[b], lgb_split=nm(S2[b]))
        for add in ADD:
            v, hit, rw = [], 0, []
            for s in range(REP):
                rng = np.random.default_rng([s, int(t[1:]), add]); F, ids, y, L = H[s % 2]; hf = dict(zip(r.row_id.astype(str), rng.random(len(r)) < .5)); A = r[[hf[q] for q in r.row_id.astype(str)]].reset_index(drop=True); ro = np.flatnonzero((y == 0) & np.array([not hf.get(q, True) for q in ids])); pick = [rng.choice(ro, cnt[0], replace=cnt[0] > len(ro))] + [rng.choice(np.flatnonzero(y == k), c, replace=False) for k, c in zip(KEEP[1:], cnt[1:]) if c and c <= (y == k).sum()]; pick = np.concatenate(pick); X = F.iloc[pick]; lm = mix(L[pick], w)
                if add:  # G2 rows on a random split; their ratio of the mixture is unknown to the reader: taken from the real rows they start from
                    q = rng.choice(ro, (2, add)); sp = np.zeros(d, int); sp[rng.permutation(d)[:m]] = 1; Y = F.iloc[q[0]].reset_index(drop=True); c1 = [c for c, u in zip(cs, sp) if u]; Y[c1] = F.iloc[q[1]].reset_index(drop=True)[c1]; X = pd.concat([X, Y], ignore_index=True); lm = np.r_[lm, mix(L[q[0]], w)]
                Eh = FS.edges(A, X[cs].reset_index(drop=True), num, cat, **kw_); Sn, gn, nn = SE(np.clip(Eh['LX'], -6, 6).astype(np.float32), lm.astype(np.float32), Eh, d, m, tau, norm_rows(A, cs, num, cat, Eh, kw_), s) if Eh is not None else (np.zeros((1, d)), np.zeros(1), np.zeros(1)); k = int(gn.argmax()); v.append(gn[k]); rw.append(nn[k]); hit += int(add and np.abs(Sn[k] - sp).sum() / 2 <= 1)
            row.update({f'null{add}': np.mean(v), f'sd{add}': np.std(v, ddof=1), f'max{add}': np.max(v), f'rows{add}': np.mean(rw), f'hit{add}': hit / REP})
        row['z'] = (row['lgb_gain'] - row['null0']) / row['sd0'] if 'null0' in row else np.nan; out.append(row); f = f'{D}/null{"2" if F2 else ""}.csv'; pd.DataFrame([row]).to_csv(f, mode='a', header=not os.path.exists(f), index=False); print({k: round(float(q), 1) if isinstance(q, (float, np.floating)) else q for k, q in row.items()}, f'{time.time() - t0:.0f}s', flush=True)
