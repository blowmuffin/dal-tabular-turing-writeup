"""auditor R3: in-table inputs (the 64 columns of arm V, test build) for a PANEL of other copies of the nine generators, so that the test file can choose between the copy in use and a rival. Same source half, same reference, same folds of the reference as cache/tv<seed>/icl_gin2_test_s<seed>_<t>.npz; those files are only read.
The four split columns are computed twice for every row: with the split in use (old) and with critic's split (new, cache/lever_hunt2/critic/split_final.pkl), so the rival G2 gets its own columns.
.venv/Scripts/python.exe -P research_notes/lever_hunt2/scripts/au01_feat.py seed=0 tables=T22,T38 -> cache/lever_hunt2/auditor/feat/au_s<seed>_<t>.npz: ax<side> (rows x 64), ay<side> (index into names), sx / st / sa<side> (new split columns of rx, rt, ax)"""
import os, sys, time, pickle, warnings; warnings.filterwarnings('ignore'); kw = dict(a.split('=', 1) for a in sys.argv[1:]); R0 = 'D:/kaggle/tabulardatakaggle'; seed = int(kw.get('seed', 0)); sys.argv = ['x', 'step=feat', 'mode=test', f'seed={seed}', 'more=1']; sys.path.insert(0, R0 + '/src')
import numpy as np, pandas as pd, common as C, zoo, gen2_dump as G; from gen2_dump import FS, FH, FM, FAMILIES, row_feats, assign_folds
PAN = {'G1w': 'rs:.1,.15,u,m', 'G1n': 'rs:.025,.15,u,m', 'G1r': 'rs:.05,.4,u,m', 'G2n': 'split', 'G3b': 'nn', 'G4f': 'seq:5,n,1', 'G4c': 'seq:60,n,1', 'G4s': 'seq:20,s,1', 'G5k': 'sm:2,r,c,a', 'G5v': 'sm:5,r,v,a', 'G7f': 'lc:6,1,g', 'G7m': 'lc:40,1,g', 'G8b': 'pb:10,0,0,w', 'G9n': 'dt:100,7,1,3,12,a', 'G9s': 'dt:100,40,1,3,12,a', 'G9w': 'dt:20,0.2,1,2,12,a'}
PANEL = kw.get('pan', '1'); PAN = PAN if PANEL == '1' else {'G9a': 'dt:100,0.1,1,3,12,a', 'G9b': 'dt:100,0.5,1,3,12,a', 'G9c': 'dt:100,2,1,3,12,a', 'G9n': 'dt:100,7,1,3,12,a', 'G9e': 'dt:100,28,1,3,12,a', 'G9f': 'dt:100,112,1,3,12,a'} if PANEL == '3' else {'G2g': 'split'} if PANEL == 'G' else {'G8x': 'scott', 'G9m': 'dt:50,3.5,1,3,12,a', 'G9q': 'dt:200,28,1,3,12,a', 'G9n': 'dt:100,7,1,3,12,a', 'G7p': 'lc:25,1,g', 'G7q': 'lc:80,1,g', 'G4r': 'seq:10,n,1', 'G5t': 'sm:10,r,c,a'}  # pan=2: second round; scott = G8 with Scott's bin width in every numeric column (au08 to au11), categories as before
def scott(A, num, cat, rng, n, lat):  # independent columns: histogram of 3.49 sd n^(-1/3), uniform inside a bin; categories redrawn from the column
    M, dec = zoo.enc(A, cat); cs = num + cat; isc = np.array([c in cat for c in cs]); B = np.zeros((n, len(cs)))
    for j in range(len(cs)):
        x = M[:, j]
        if isc[j] or x.std() == 0: B[:, j] = x[rng.integers(0, len(x), n)]; continue
        e = np.histogram_bin_edges(x, bins='scott'); h = np.histogram(x, e)[0]; i = rng.choice(len(h), n, p=h / h.sum()); B[:, j] = e[i] + rng.random(n) * (e[i + 1] - e[i])
    return zoo.to_frame(zoo.snap(B, M, isc, lat), A, cat, dec)
OUT = R0 + '/cache/lever_hunt2/auditor/feat'; SPL = pickle.load(open(R0 + '/cache/lever_hunt2/critic/split_final.pkl', 'rb')); N = int(kw.get('n', 400)); os.makedirs(OUT, exist_ok=True)
def anysplit(A, cs, rng, n):  # pan=G: every row on its own random split of the right size, a G2 that knows no split
    X, D = (A.iloc[rng.integers(0, len(A), n)].reset_index(drop=True) for _ in range(2)); mk = np.argsort(rng.random((n, len(cs))), 1).argsort(1) < int(round(.4 * len(cs)))
    for j, c in enumerate(cs): X[c] = X[c].where(~mk[:, j], D[c])
    return X
def one(t):
    f = f'{OUT}/au{"" if PANEL == "1" else PANEL}_s{seed}_{t}.npz'
    if os.path.exists(f): return
    b = G.base(t, 'test', seed); R, T, num, cat, half, _ = b; cs = num + cat; z = FS.table_split(t, R, num, cat, C.load(t)[1], seed); s2 = SPL[t]; assert s2['cs'] == cs; z2 = dict(s=np.asarray(s2['s']), used=np.arange(len(cs)), share=0., gain=0.); per = {c: FH.period(R[c].to_numpy(float), seed) for c in num}; M, dec = zoo.enc(R[cs], cat); isc = np.array([c in cat for c in cs]); lat = G.lattices(t, num, cat); g3 = f'{R0}/cache/grid_nn_t01/files/gen_nn_test_s{seed}_{t}.npz'; g3 = np.load(g3) if os.path.exists(g3) else None
    raw = lambda X: np.column_stack([(X[c].cat.codes.to_numpy() if c in cat else X[c].to_numpy()).astype(np.float32) for c in cs])
    def F(X, B, fb, fx, new=False):
        X = X.reset_index(drop=True); Q = np.full((len(X), 4), np.nan, np.float32)
        if new:
            for k in range(5):
                i = np.flatnonzero(fx == k)
                if len(i): Q[i] = FS._fold_scores(B[fb != k].reset_index(drop=True), X.iloc[i][cs].reset_index(drop=True), num, cat, z2)
            return Q
        H, V = np.full((len(X), 4), np.nan, np.float32), np.full((len(X), FM.N), np.nan, np.float32); a = pd.DataFrame(row_feats(X, B, num, cat, list(FAMILIES), fx, fb, 5)).to_numpy(np.float32)
        for k in range(5):
            i = np.flatnonzero(fx == k); W = B[fb != k].reset_index(drop=True)
            if len(i): H[i] = FH.summary(*FH.cell_scores(W, X.iloc[i], num, per)); Q[i] = FS._fold_scores(W, X.iloc[i][cs].reset_index(drop=True), num, cat, z) if z is not None else np.nan; V[i] = FM.more(W, X.iloc[i], num, cat, seed * 10 + k)
        return np.column_stack([a, H, Q, V, raw(X)])
    o = dict(names=np.array(list(PAN), 'U'), old=z['s'] if z is not None else -1, new=z2['s']); st = np.load(f'{R0}/cache/tv{seed}/icl_gin2_test_s{seed}_{t}.npz')
    for si, side in enumerate((True, False)):
        A, B = R.loc[half == side, cs].reset_index(drop=True), R.loc[half != side, cs].reset_index(drop=True); MA = M[half == side]; fb = assign_folds(len(B), 5, seed + 9); Y, fy, yy = [], [], []
        for i, (g, kind) in enumerate(PAN.items()):
            rng = np.random.default_rng([len(A), i, 4711, seed, si])
            if PANEL == 'G': X = anysplit(A, cs, rng, 1000)
            elif kind == 'split': X, D = (A.iloc[rng.integers(0, len(A), N)].reset_index(drop=True) for _ in range(2)); c1 = [cs[c] for c in range(len(cs)) if z2['s'][c] == 1]; X[c1] = D[c1]
            elif kind == 'nn':
                if g3 is None: continue
                X = zoo.to_frame(zoo.snap(g3[f'G3_{si}'][:N], MA, isc, lat), A, cat, dec)
            else: X = scott(A, num, cat, rng, N, lat) if kind == 'scott' else zoo.sample(kind, A, num, cat, rng, N, lat)
            for c in cat: X[c] = pd.Categorical(X[c], categories=R[c].cat.categories)
            Y.append(X[cs]); fy.append(assign_folds(len(X), 5, seed + 330 + i)); yy.append(np.full(len(X), i))
        Y, fy = pd.concat(Y, ignore_index=True), np.concatenate(fy)
        for c in cat: Y[c] = pd.Categorical(Y[c].astype(object), categories=R[c].cat.categories)
        o[f'ax{si}'], o[f'ay{si}'], o[f'sa{si}'] = F(Y, B, fb, fy), np.concatenate(yy), F(Y, B, fb, fy, True); ft = assign_folds(len(T), 5, seed + 2); o[f'st{si}'] = F(T[cs], B, fb, ft, True)
        # rows of the stored context, rebuilt from their raw columns (last len(cs) inputs) in stored order; folds as in gen2_dump.one
        X0, y0 = st[f'rx{si}'][:, -len(cs):], st[f'ry{si}'].astype(int); fr = pd.DataFrame({c: X0[:, j].astype(float) for j, c in enumerate(cs)})
        for c in num: v = np.sort(np.unique(np.r_[R[c].to_numpy(float), Y[c].to_numpy(float)])); fr[c] = X0[:, cs.index(c)].astype(float)
        for c in cat: fr[c] = pd.Categorical.from_codes(X0[:, cs.index(c)].astype(int), categories=R[c].cat.categories)
        fx = np.concatenate([assign_folds(int((y0 == c).sum()), 5, seed + (9 if c == 0 else 29 + c)) for c in range(10)]); assert len(fx) == len(y0) and (np.diff(y0) >= 0).all(); B32 = B.copy()
        for c in num: B32[c] = B[c].astype(np.float32).astype(float)
        q = np.full((len(fr), 4), np.nan, np.float32)
        for k in range(5): i = np.flatnonzero(fx == k); q[i] = FS._fold_scores(B32[fb != k].reset_index(drop=True), fr.iloc[i].reset_index(drop=True), num, cat, z2)
        o[f'sx{si}'] = q
        if si == 0:  # self check: the test rows' inputs come out as stored
            chk = F(T[cs].iloc[:200], B, fb, ft[:200]); print(t, 'max difference to the stored inputs %.2g' % np.nanmax(np.abs(chk - st['rt0'][:200])), end=' ')
    np.savez_compressed(f, **o)
for t in kw['tables'].split(',') if 'tables' in kw else C.TABLES:
    t0 = time.time(); one(t); print(t, f'{time.time() - t0:.0f}s', flush=True)
