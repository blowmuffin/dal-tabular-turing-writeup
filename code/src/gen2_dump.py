"""In-context features from copies of the identified generators, version 2 (IDEAS A131). Differences from src/gen_dump.py: G1..G9 each have their own copy, and the rows a copy is made from never serve as the real class:
one half A of the real reference is only the source of the copies, the other half B is both the reference every row is described against and the real class (each row of B, of a copy and of T is described against B without one of
five folds; for rows of B it is their own). Two sides. Copies: G1 rank swapping + redrawn categories, G2 two sub-rows on the table's column split (src/feats_split.py), G3 TVAE, G4 sequential CART, G5 SMOTE, G6 diffusion on normal
scores plus blown-up rows, G7 latent-class mixture, G8 independent histograms, G9 private tree of pairwise marginals (A135, A147). G3, G6 come from src/gen_nn.py (torch, GPU). No organizer label is an input.
Run: 1. <python> -P src/gen2_dump.py step=src mode=<cv|test> seed=<s>   2. <torch python> -P src/gen_nn.py mode= seed=   3. <python> -P src/gen2_dump.py step=feat mode= seed= [jobs=4] [n=600: rows per copy] [u=1: cv plus unlabeled test rows] [cond=1: IDEAS A139] [more=1: IDEAS A153] [refit=6: rows of a copy from so many fits, IDEAS A154] [share=.33 nonn=1: IDEAS A149] [aug=<folder with the pass-1 results icl_gen2s0_*>: test rows judged real join the reference, IDEAS A152; mode=test also needs tf=0|1|2: the third of the test rows that is scored, never part of the reference; one cache folder per third, then src/icl_merge.py; augq=.6: the 60 % with the highest P(real) instead of P(real) > 0.5] [k:G4=seq:5,n,1: another kind for one generator, IDEAS A160] [sub=0|1: copies from one random half of their source rows, diagnosis IDEAS A166] [blown=0: no artificial diverged rows in the G6 copy, for a sampler that makes them itself, IDEAS A163] [lat=0: round on the lattice of the source half, as before A145]   4. src/icl_run.py ... arms=gen2"""
import os, sys, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, zoo, feats_more as FM, feats_ssl as S, feats_split as FS, feats_heap as FH, feats_cond as FC
from feats import assign_folds, row_feats, FAMILIES
KIND = {'G1': 'rs:.05,.15,u,m', 'G2': 'split', 'G3': 'nn', 'G4': 'seq:20,n,1', 'G5': 'sm:5,r,c,a', 'G6': 'nn', 'G7': 'lc:15,1,g', 'G8': 'pb:40,0,0,w', 'G9': 'dt:20,0.8,1,2,12,a'}
UNL, COND, LAT = 'u=1' in sys.argv, 'cond=1' in sys.argv, 'lat=0' not in sys.argv; MORE = 'more=1' in sys.argv; REFIT = int(([a[6:] for a in sys.argv[1:] if a.startswith('refit=')] or ['1'])[0]); BLOWN = float(([a[6:] for a in sys.argv[1:] if a.startswith('blown=')] or ['.2'])[0]); SUB = int(([a[4:] for a in sys.argv[1:] if a.startswith('sub=')] or ['-1'])[0]); AUG = ([a[4:] for a in sys.argv[1:] if a.startswith('aug=')] or [None])[0]; TF = int(([a[3:] for a in sys.argv[1:] if a.startswith('tf=')] or ['-1'])[0]); AUGQ = float(([a[5:] for a in sys.argv[1:] if a.startswith('augq=')] or ['0'])[0]); SHARE = float(([a[6:] for a in sys.argv[1:] if a.startswith('share=')] or ['.5'])[0]); U = lambda s: np.array([str(v) for v in s], dtype='U'); FI = lambda x, mode, seed, t: os.path.join(C.CACHE, f'{x}_{mode}_s{seed}_{t}.npz')


TMAX = int(([a[5:] for a in sys.argv[1:] if a.startswith('tmax=')] or ['0'])[0])  # describe only the first rows of T, for files that serve the fine-tuning alone (IDEAS A182)
SRCX = 'srcx=1' in sys.argv  # with aug=: half of the rows judged real join the source of the copies, the other half the reference (IDEAS A176)
ALT = dict(a[2:].split('=', 1) for a in sys.argv[1:] if a.startswith('k:'))  # k:G4=seq:5,n,1
if 'nonn=1' in sys.argv: KIND = {g: k for g, k in KIND.items() if k != 'nn'}  # screens without the neural copies (IDEAS A149)


def base(t, mode, seed):  # with u=1 the cv rows T are followed by the table's unlabeled test rows, row_id prefixed U_ (IDEAS A136)
    sp = S.split(t, mode, seed)
    if sp is None: return None
    R, T, num, cat = sp; T = T.iloc[:TMAX] if TMAX else T.iloc[:40] if t[3:4] == 'w' else T; te = C.load(t)[1]; T = pd.concat([T, te.assign(row_id='U_' + te.row_id.astype(str), label=np.nan)], ignore_index=True) if UNL and mode == 'cv' else T
    R, T = R.reset_index(drop=True), T.reset_index(drop=True); rng = np.random.default_rng(seed + 9101 + C.tnum(t)); u = rng.random(len(R)); return R, T, num, cat, u < .5 if SHARE == .5 else np.minimum((u / SHARE).astype(int), 2), rng  # share < .5: 0 and 1 = sources of the two sides, 2 = never a source (IDEAS A149)


def src(t, mode, seed):
    b = base(t, mode, seed)
    if b is None: return
    R, T, num, cat, half, rng = b; M, dec = zoo.enc(R[num + cat], cat); np.savez_compressed(FI('gen_src', mode, seed, t), M=M, half=half, iscat=np.array([c in cat for c in num + cat]))


def lattices(t, num, cat): tr, te = C.load(t[:3])[:2]; r = tr[tr.label == 'real']; return {j: zoo.lattices(r[c].to_numpy(float), te[c].to_numpy(float)) for j, c in enumerate(num + cat) if c in num}


def make(R, A, M, MA, dec, isc, num, cat, z, nn, rng, n, lat=None):
    """n rows of every copy fitted on the source rows A: yields (index, generator, frame); without a column split there is no G2"""
    cs = num + cat
    for i, (g, kind) in enumerate(KIND.items()):
        if kind == 'split':
            if z is None: continue
            Y, D = (A.iloc[rng.integers(0, len(A), n)].reset_index(drop=True) for _ in range(2)); c1 = [cs[c] for c in range(len(cs)) if z['s'][c] == 1]; Y[c1] = D[c1]
        elif kind == 'nn':
            V = zoo.snap(nn[g][:n], MA, isc, lat)
            if g == 'G6' and len(num):  # diverged samples: most numerics on the ends of the source's range, categories at random
                w = int(BLOWN * n); q = rng.random((w, len(num))); lo, hi = MA[:, ~isc].min(0), MA[:, ~isc].max(0); p = rng.random((w, 1)) * .8 + .1; V[:w, ~isc] = np.where(q < .04, V[:w, ~isc], np.where(rng.random(q.shape) < p, lo, hi))
                for j in np.flatnonzero(isc): V[:w, j] = rng.integers(0, int(M[:, j].max()) + 1, w)
            Y = zoo.to_frame(V, A, cat, dec)
        elif REFIT > 1: Y = pd.concat([zoo.sample(kind, A.iloc[np.sort(rng.choice(len(A), int(.8 * len(A)), replace=False))].reset_index(drop=True), num, cat, rng, (n + REFIT - 1) // REFIT, lat) for _ in range(REFIT)], ignore_index=True).iloc[:n].reset_index(drop=True)  # IDEAS A154
        else: Y = zoo.sample(kind, A, num, cat, rng, n, lat)
        if g in ALT: Y = zoo.sample(ALT[g], A, num, cat, np.random.default_rng([len(A), i, 160]), n, lat)  # IDEAS A160: another kind for one generator; it has its own random stream, so the other copies stay as they are
        for c in cat: Y[c] = pd.Categorical(Y[c], categories=R[c].cat.categories)
        yield i, g, Y


def one(t, mode, seed, n=600):
    warnings.filterwarnings('ignore'); path = FI('icl_gin2', mode, seed, t)
    if os.path.exists(path): return t
    b = base(t, mode, seed)
    if b is None: return t + ' no labels'
    R, T, num, cat, half, rng = b; cs = num + cat; extra = None
    if AUG:
        q = np.load(os.path.join(AUG, f'icl_gen2s0_{mode}_s{seed}_{t}.npz')); assert (q['tid'] == U(T.row_id)).all()
        if mode == 'test':  # rows outside this third play the part of the unlabeled rows U_ of mode=cv; row ids of the scored third and of the labeled rows stay
            assert TF in (0, 1, 2); te = T.label.isna().to_numpy(); part = np.where(te, np.random.default_rng(seed + 5150 + C.tnum(t)).integers(0, 3, len(T)), -1); out = te & (part != TF); T['label'] = np.where(te & ~out, 'scored', T.label.astype(object)); T['row_id'] = np.where(out, 'U_' + T.row_id.astype(str), T.row_id.astype(str))
        else: assert UNL
        p, un = q['PT'].mean((0, 1))[:, 0], T.label.isna().to_numpy(); m = un & (p > (np.quantile(p[un], 1 - AUGQ) if AUGQ else .5)); extra, T = T.loc[m, cs].reset_index(drop=True), T[~m].reset_index(drop=True)
    z = FS.table_split(t, R, num, cat, C.load(t)[1], seed); per = {c: FH.period(R[c].to_numpy(float), seed) for c in num}; M, dec = zoo.enc(R[cs] if extra is None or not SRCX else pd.concat([R[cs], extra], ignore_index=True), cat); MX, M = M[len(R):], M[:len(R)]; ex = np.random.default_rng([seed, C.tnum(t), 176]).integers(0, 2, len(MX)); isc = np.array([c in cat for c in cs]); nn = np.load(FI('gen_nn', mode, seed, t)) if 'nn' in KIND.values() else {}; lat = lattices(t, num, cat) if LAT else None
    raw = lambda X: np.column_stack([(X[c].cat.codes.to_numpy() if c in cat else X[c].to_numpy()).astype(np.float32) for c in cs])
    def F(X, B, fb, fx):
        X, H, Q = X.reset_index(drop=True), np.full((len(X), 4), np.nan, np.float32), np.full((len(X), 4), np.nan, np.float32); V = np.full((len(X), FM.N if MORE else 0), np.nan, np.float32); a = pd.DataFrame(row_feats(X, B, num, cat, list(FAMILIES), fx, fb, 5)).to_numpy(np.float32)
        for k in range(5):
            i = np.flatnonzero(fx == k); W = B[fb != k].reset_index(drop=True)
            if len(i): H[i] = FH.summary(*FH.cell_scores(W, X.iloc[i], num, per)); Q[i] = FS._fold_scores(W, X.iloc[i][cs].reset_index(drop=True), num, cat, z) if z is not None else np.nan
            if len(i) and MORE: V[i] = FM.more(W, X.iloc[i], num, cat, seed * 10 + k)
        return np.column_stack([a, H, Q, V, raw(X)])
    o = dict(rid=U(R.row_id), tid=U(T.row_id), unl=T.label.isna().to_numpy(), half=half, krep=2, names=np.array(list(KIND), 'U'), v=2)
    for si, side in enumerate((True, False) if SHARE == .5 else (0, 1)):
        A, B = R.loc[half == side, cs].reset_index(drop=True), R.loc[half != side, cs].reset_index(drop=True); MA = M[half == side]; own = ex == si if SRCX and extra is not None else np.zeros(0, bool); A, MA, more = (pd.concat([A, extra[own]], ignore_index=True), np.concatenate([MA, MX[own]]), extra[~own]) if len(own) else (A, MA, extra); B = B if extra is None else pd.concat([B, more], ignore_index=True); q = np.random.default_rng([seed, C.tnum(t), si, 166]).integers(0, 2, len(A)) == SUB; A, MA = (A[q].reset_index(drop=True), MA[q]) if SUB in (0, 1) else (A, MA); fb = assign_folds(len(B), 5, seed + 9); Xs, ys = [F(B, B, fb, fb)], [np.zeros(len(B), int)]; raws, fx = [B], [fb]
        for i, g, Y in make(R, A, M, MA, dec, isc, num, cat, z, {g: nn[f'{g}_{si}'] for g, k in KIND.items() if k == 'nn'}, rng, n, lat):
            fx.append(assign_folds(len(Y), 5, seed + 30 + i)); raws.append(Y[cs]); Xs.append(F(Y[cs], B, fb, fx[-1])); ys.append(np.full(len(Y), i + 1))
        o[f'rx{si}'], o[f'ry{si}'], o[f'rt{si}'] = np.concatenate(Xs), np.concatenate(ys), F(T[cs], B, fb, assign_folds(len(T), 5, seed + 2))
        if COND:  # fit of every cell to the rest of its row (IDEAS A139), all rows of a side in one call so that every fold's models are fitted once
            W = pd.concat(raws + [T[cs]], ignore_index=True)
            for c in cat: W[c] = pd.Categorical(W[c].astype(object), categories=R[c].cat.categories)
            e, q = FC.cond_feats(W, B, num, cat, np.concatenate(fx + [assign_folds(len(T), 5, seed + 2)]), fb, 5, seed, lo=True, cells=True); e = np.column_stack([e.to_numpy(np.float32), q.astype(np.float32)]); k = len(o[f'rx{si}']); o[f'rx{si}'], o[f'rt{si}'] = np.column_stack([o[f'rx{si}'], e[:k]]), np.column_stack([o[f'rt{si}'], e[k:]])
        o[f'rf{si}'] = assign_folds(len(o[f'ry{si}']), 2, seed + 43 + si)
    np.savez_compressed(path, **o, **({'tf': TF} if AUG and mode == 'test' else {})); return t


def safe(f, t, *a):  # a training table Txxw<k> (IDEAS A173) may be left out, any other table stops the run
    try: return f(t, *a)
    except Exception as x:
        if t[3:4] != 'w': raise
        return f'skipped {t} {x!r}'[:200]


if __name__ == '__main__':
    kw = dict(a.split('=', 1) for a in sys.argv[1:]); f = {'src': src, 'feat': one}[kw['step']]; print(Parallel(n_jobs=int(kw.get('jobs', 4)))(delayed(safe)(f, t, kw['mode'], int(kw['seed']), *([int(kw['n'])] if kw['step'] == 'feat' and 'n' in kw else [])) for t in (kw['tables'].split(',') if 'tables' in kw else C.TABLES)))
