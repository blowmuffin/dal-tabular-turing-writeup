"""blockaudit (hunt 2, round 7): ONE rule for the column block of the G2 copy in every table.

G2 joins two real rows: the values of one block of round(.4 x columns) columns come from one row, the rest from another, with the same block for the whole table. The pipeline guesses the block with
src/feats_split.table_split; in some tables that guess is wrong and src/repair.py puts another block in its place. This script finds the block of every table by one rule, from the competition files and from what
src/gen_nn.py makes of them (copies of G3 and G6; do not leave them out: without them the script still runs, but it wrongly calls for a repair of T17). It knows no block and reads no file that does.

The test file is explained as a mixture: real rows + the other eight generators + rows joined at block s. gain(s) = log likelihood of the test rows with the last part minus without it, in nats.
 1. reader(): density of each other generator over the density of real rows, per test row. LightGBM on copies made from one half of the real rows against the other half; both ways; calibrated on rows left out. The share of real
    rows is held at .77 (the mean over the tables in which src/pop_size.py gives it), the shares of the generators come from EM.
 2. Joined: density of 'two real rows joined at block s' over the density of real rows. A logistic regression on a few numbers of the row and the block: pairwise log lifts inside and across the blocks (sum, tree, Gaussian ratio) and
    the same ratio from latent class models. The regression shared by all blocks only proposes; every finalist gets its own, fitted on rows joined at that block. (With the shared one alone the best of thousands of blocks
    is an error of the regression: up to 67 nats in a file without G2, 1 with the own one.)
 3. scan(): all blocks up to 20,000, else 3,000 random ones; from the best ones swaps of two columns until no swap helps; then the rows that the block names vote for a block (largest sum of their pairwise log lifts inside the two
    parts), and if that one is better, the climb goes on from there.
 4. use(): the blocks table_split gives on copy seeds 0 to 3, judged by the same likelihood.
 5. worth(): fresh rows joined at the block found, named and detected by this script's own mixture, once with the block found and once with the mean of the blocks in use. Points = change of naming AUC + detection AUC of that pair.
MARKS, fixed on dev draws of made-up files (ba_judge.py) before a true file was read:
 PRESENT  gain(best) >= log(number of blocks) + 3: a likelihood ratio that pays for the search and leaves a chance of e^-3 = 5 %.
 REPAIR   gain(best) - mean gain(blocks in use) >= the same number, and worth >= .03 points (the mark of the earlier tests of T17, T21, T30 and T35 in the real classifier).
HISTORY: the first version was fixed 12-26 05:19 IST and run on all tables; its result was then compared with the blocks in use, and a miss on T05 with labels=1 and two different blocks in T35 showed that the
 search of wide tables stopped early. After that the vote of the rows in step 3 was added (06:34). Likelihood and marks did not change; only T09 and T35 got another block, both with a higher likelihood, and no table changed its call. The author knew src/repair.py when writing the rule; the script does not read it.
TIME: 37 minutes for the 38 tables with two threads (11 to 254 seconds a table), without a GPU; the files of gen_nn.py not counted.
labels=1 adds the labeled G2 rows of the training file (T05 T06 T22 T29) as rows known to be joined; labels=hidden throws them into the test file unnamed; labels=0 (the default) leaves them out.
Run: OMP_NUM_THREADS=2 <venv python> -P ba_blocks.py [tables=T01,T02] [nn=<folder with gen_nn_test_s<seed>_<table>.npz>] [labels=0|1|hidden] [seed=0] [out=<csv>]"""
import itertools, os, sys, time, warnings
from math import comb, log
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
import common as C, zoo, feats_split as FS
from feats import row_feats, FAMILIES

KIND = {1: 'rs:.05,.15,u,m', 4: 'seq:20,n,1', 5: 'sm:5,r,c,a', 7: 'lc:15,1,g', 8: 'pb:40,0,0,w', 9: 'dt:20,0.8,1,2,12,a'}  # as KIND in src/gen2_dump.py
FOLDS, PAIRS, CLASSES, REAL, CAP, EXTRA, POINTS = 5, 120, (12, 25, 40), .77, .08, 3., .03
NT = int(os.environ.get('OMP_NUM_THREADS', 2))


# ---- small helpers
def size(d): return int(round(.4 * d))
def key(s): return tuple(int(v) for v in s)
def randblocks(n, d, rng): return np.array([rng.permutation(d) < size(d) for _ in range(n)]).astype(int)
def lse(z, ax): m = z.max(ax, keepdims=True); return np.squeeze(m, ax) + np.log(np.exp(z - m).sum(ax))
def fixed(X, num, cat, A): return X[num + cat].reset_index(drop=True).assign(**{c: pd.Categorical(X[c].astype(str), categories=[str(v) for v in A[c].cat.categories]) for c in cat})
def glue(X, Y, S): return pd.DataFrame({c: X[c].reset_index(drop=True).where(S[:, j] == 1, Y[c].reset_index(drop=True)) for j, c in enumerate(X.columns)}).astype(X.dtypes.to_dict())
def neighbours(s): a, b = np.flatnonzero(s), np.flatnonzero(1 - s); S = np.tile(s, (len(a) * len(b), 1)); k = np.arange(len(S)); S[k, np.repeat(a, len(b))] = 0; S[k, np.tile(b, len(a))] = 1; return S
def swaps(a, b): a, b = np.array(a), np.array(b); return int(np.ceil(min((a != b).sum(), (a == b).sum()) / 2))


def wauc(p, q, w):
    """share of the weight w of the scores q that lies below the scores p, ties half"""
    o = np.argsort(q); q, c = q[o], np.r_[0, np.cumsum(w[o])]; return float((c[np.searchsorted(q, p, 'left')] + c[np.searchsorted(q, p, 'right')]).mean() / 2 / c[-1])


def em(R, real=REAL, it=300):
    """shares of the classes, the share of real rows held fixed"""
    k = R.shape[1] - 1; w = np.r_[real, np.full(k, (1 - real) / k)]
    for _ in range(it): p = R * w; w = (p / p.sum(1, keepdims=True)).mean(0); w[1:] *= (1 - real) / w[1:].sum(); w[0] = real
    return w


def gain(O, it=60):
    """O: rows x blocks, log density of G2(block) over the mixture without G2 -> gain in nats, share (at most CAP; the largest share of any generator in the files is about .07)"""
    R = np.exp(np.clip(O, -30, 12)); p = np.full(R.shape[1], .02)
    for _ in range(it): q = p * R; p = np.clip((q / (1 - p + q)).mean(0), 1e-6, CAP)
    return np.log(1 - p + p * R).sum(0), p


# ---- what a row looks like
class Lifts:
    """log lifts of the pairs of columns, counted on weighted reference rows; a row of fold k is read without fold k"""
    def __init__(self, b, K, f, w):
        d, N, q = len(K), w.sum(), []
        for i in range(d):
            for j in range(i + 1, d): n = np.zeros((FOLDS, K[i], K[j])); np.add.at(n, (f, b[:, i], b[:, j]), w); a = n.sum(0); q.append(((a / N * self.lift(a)).sum(), i, j, np.stack([self.lift(a - n[k]) for k in range(FOLDS)])))
        q.sort(key=lambda x: -x[0]); q = [x for x in q[:PAIRS] if x[0] >= .02] or q[:3]; self.i, self.j, self.tab = np.array([x[1] for x in q]), np.array([x[2] for x in q]), [x[3] for x in q]
    @staticmethod
    def lift(n): N = n.sum(); e = np.outer((n.sum(1) + .5) / (N + .5 * n.shape[0]), (n.sum(0) + .5) / (N + .5 * n.shape[1])); return np.log((n + 20 * e) / (N + 20) / e)
    def __call__(self, q, f): return np.clip(np.column_stack([t[f, q[:, i], q[:, j]] for t, i, j in zip(self.tab, self.i, self.j)]), -5, 5).astype(np.float32)
    def forest(self, S):
        """blocks x pairs: maximum spanning forest inside each of the two parts (the pairs come sorted by mutual information)"""
        n, d = S.shape; comp = np.tile(np.arange(d), (n, 1)); out = np.zeros((n, len(self.i)), np.float32)
        for k, (a, b) in enumerate(zip(self.i, self.j)):
            ok = np.flatnonzero((S[:, a] == S[:, b]) & (comp[:, a] != comp[:, b]))
            if len(ok): out[ok, k] = 1; c = comp[ok]; r = np.arange(len(ok)); comp[ok] = np.where(c == c[r, b][:, None], c[r, a][:, None], c)
        return out


def latent(b, w, K, Z, rng, it=50, a=.5):
    """latent class model of the coded columns, rows weighted: log weights and log p(level | class) per column"""
    n, d = b.shape; w = w.astype(np.float32); N = w.sum(); H = [np.eye(k, dtype=np.float32)[b[:, j]] * w[:, None] for j, k in enumerate(K)]; R = rng.dirichlet(np.ones(Z) * .3, n).astype(np.float32); g = [(h.sum(0) + .5) / (N + .5 * k) for h, k in zip(H, K)]
    for _ in range(it):
        c = w @ R; pi = np.log((c + .5) / (N + .5 * Z)); P = [np.log((R.T @ h + a * k * q) / (c[:, None] + a * k)) for h, k, q in zip(H, K, g)]; l = pi + sum(p.T[b[:, j]] for j, p in enumerate(P)); l -= l.max(1, keepdims=True); R = np.exp(l); R /= R.sum(1, keepdims=True)
    return pi.astype(np.float32), [p.T.astype(np.float32) for p in P]


# ---- 1. the other generators
def neural(net, side, real0, A, num, cat, lat, rng, n, blown=.2):
    """copies of G3 (TVAE) and G6 (diffusion) as src/gen2_dump.py makes them from the output of src/gen_nn.py; real0 = all real rows of the table (they fix the codes of the categories)"""
    M, dec = zoo.enc(real0[num + cat], cat); isc = np.array([c in cat for c in num + cat]); o = {}
    for k in (3, 6):
        Y = net[f'G{k}_{side}']; V = zoo.snap(Y[rng.permutation(len(Y))[:n]], M, isc, lat)
        if k == 6 and len(num) and blown:  # diverged samples: most numbers at the ends of the range, categories at random
            w = int(blown * n); u = rng.random((w, len(num))); lo, hi = M[:, ~isc].min(0), M[:, ~isc].max(0); p = rng.random((w, 1)) * .8 + .1; V[:w, ~isc] = np.where(u < .04, V[:w, ~isc], np.where(rng.random(u.shape) < p, lo, hi))
            for j in np.flatnonzero(isc): V[:w, j] = rng.integers(0, int(M[:, j].max()) + 1, w)
        o[k] = fixed(zoo.to_frame(V, real0[num + cat], cat, dec), num, cat, A)
    return o


def reader(A, B, test, num, cat, lat, rng, n=600, nn=None):
    """-> function: rows -> density of every other generator over the density of real rows (column 0 = real = 1). A = source of the copies, B = reference and real class"""
    cs = num + cat; d = len(cs); copy = {k: fixed(zoo.sample(v, A, num, cat, rng, n, lat), num, cat, A) for k, v in KIND.items()}; copy.update(nn or {}); lab = [0] + sorted(copy); fb = rng.integers(0, FOLDS, len(B)); b, _, K = FS.codes(B, B, num, cat); lf = Lifts(np.column_stack(b), K, fb, np.ones(len(B))); full = lf.forest(np.zeros((1, d), int))[0]
    def describe(X, f):
        q = np.column_stack(FS.codes(B, X, num, cat)[1]); L = lf(q, f); T = np.zeros((len(L), d), np.float32)
        for k, (i, j) in enumerate(zip(lf.i, lf.j)): T[:, i] += L[:, k]; T[:, j] += L[:, k]
        return np.column_stack([pd.DataFrame(row_feats(X, B, num, cat, list(FAMILIES), f, fb, FOLDS)).to_numpy(float), T, L.sum(1), L @ full, L.min(1), (L < -1).sum(1), (L < -2).sum(1), q]).astype(np.float32)
    X = pd.concat([B] + [copy[k] for k in lab[1:]], ignore_index=True); z = np.concatenate([np.zeros(len(B), int)] + [np.full(len(copy[k]), i + 1) for i, k in enumerate(lab[1:])]); R = describe(X, np.r_[fb, rng.integers(0, FOLDS, len(X) - len(B))]); w = 1 / np.bincount(z)[z]; w *= len(w) / w.sum(); cv = rng.integers(0, 4, len(z)); oof = np.zeros((len(z), len(lab))); models = []
    par = dict(objective='multiclass', num_class=len(lab), learning_rate=.05, num_leaves=8, min_child_samples=20, feature_fraction=.4, bagging_fraction=.7, bagging_freq=1, lambda_l2=3, num_threads=NT, verbose=-1, seed=int(rng.integers(1 << 30)), deterministic=True, force_row_wise=True); lp = lambda m, r: np.log(np.clip(m.predict(r, num_threads=NT), 1e-6, 1))
    for k in range(4): m = lgb.train(par, lgb.Dataset(R[cv != k], z[cv != k], weight=w[cv != k]), 100); models.append(m); oof[cv == k] = lp(m, R[cv == k])
    cal = LogisticRegression(C=1., max_iter=300).fit(oof, z, sample_weight=w)
    def rate(X): r = describe(X, np.random.default_rng(len(X)).integers(0, FOLDS, len(X))); P = np.clip(cal.predict_proba(np.mean([lp(m, r) for m in models], 0)), 1e-5, 1); return P / P[:, :1]
    return rate, pd.concat([x.iloc[:300] for x in copy.values()], ignore_index=True)


# ---- 2. rows joined at a block
class Joined:
    """density of 'two real rows joined at block s' over the density of real rows. Reference: all real rows, and the test rows with their probability to be real; every row is read without its own fold, both parents of a joined row lie in that fold"""
    def __init__(self, real, test, pr, others, num, cat, rng, n2=5000):
        d = self.d = len(num + cat); nr, nt, no = self.nr, self.nt, self.no = len(real), len(test), len(others); f0 = self.f0 = rng.integers(0, FOLDS, nr + nt); w = np.r_[np.ones(nr), pr]; _, q, K = FS.codes(real, pd.concat([real, test, others], ignore_index=True), num, cat); q = self.codes = np.column_stack(q); r = q[:nr + nt]; S2 = randblocks(n2, d, rng); g, f2, _ = self.join(S2, rng); f = np.r_[f0, rng.integers(0, FOLDS, no), f2]
        self.lf = lf = Lifts(r, K, f0, w); self.lc = [[latent(r[f0 != k], w[f0 != k], K, Z, rng) for k in range(FOLDS)] for Z in CLASSES]; self.full = lf.forest(np.zeros((1, d), int))[0]; D = self.describe(np.concatenate([q, g]), f); self.data = tuple(x[:nr + nt + no] for x in D[:2]) + ([(v[:nr + nt + no], M[:nr + nt + no]) for v, M in D[2]],)
        x = D[0][:nr]; p = [rng.permutation(nr) for _ in range(d)]; u = np.column_stack([t[f0[:nr], r[p[i], i], r[p[j], j]] for t, i, j in zip(lf.tab, lf.i, lf.j)]).clip(-5, 5); self.mr, self.Vr, self.mu, self.vu = x.mean(0), np.cov(x.T).reshape(D[0].shape[1], -1), u.mean(0), u.var(0) + 1e-3  # lifts of real rows and of rows with shuffled columns
        ir, io, ig = np.arange(nr), nr + nt + np.arange(no), nr + nt + no + np.arange(n2); k = [rng.permutation(ir)[:1000], rng.permutation(io)[:800]]; self.neg = np.concatenate(k); self.wneg = np.concatenate([np.full(len(x), .5 / len(x)) for x in k]).astype(np.float32); self.test = np.arange(nr, nr + nt)
        i = np.r_[np.repeat(ir, 3), np.repeat(io, 2), ig]; S = np.concatenate([randblocks(len(i) - n2, d, rng), S2]); z = np.r_[np.zeros(len(i) - n2), np.ones(n2)]; w = np.r_[np.full(3 * nr, .25 / 3 / nr), np.full(2 * no, .25 / 2 / no), np.full(n2, .5 / n2)] * len(i); self.lr = {}
        for lc in (False, True):
            F = np.concatenate([self.feats(D, i[a:a + 20000], S[a:a + 20000], True, lc) for a in range(0, len(i), 20000)]); m, s = F.mean(0), F.std(0) + 1e-6; q = LogisticRegression(C=.05, max_iter=300).fit((F - m) / s, z, sample_weight=w); b = q.coef_[0] / s; self.lr[lc] = b.astype(np.float32), float(q.intercept_[0] - (b * m).sum())

    def join(self, S, rng, only=None):
        """codes of rows joined at the blocks S, their folds, the two parents (real rows of the same fold; only: mask of allowed parents)"""
        f = np.sort(rng.integers(0, FOLDS, len(S))); ok = np.ones(self.nr, bool) if only is None else only; p = [np.concatenate([rng.choice(np.flatnonzero((self.f0[:self.nr] == k) & ok), (f == k).sum()) for k in range(FOLDS)]) for _ in range(2)]; return np.where(S == 1, self.codes[p[0]], self.codes[p[1]]), f, p

    def describe(self, q, f):
        L, o = self.lf(q, f), []
        for lc in self.lc:
            v, M = np.zeros((len(q), lc[0][0].size), np.float32), np.zeros((len(q), self.d, lc[0][0].size), np.float32)
            for k in range(FOLDS): i = f == k; v[i] = lc[k][0]; M[i] = np.stack([p[q[i, j]] for j, p in enumerate(lc[k][1])], 1)
            o.append((v, M))
        return L, np.exp(np.clip(-L, -3, 4)), o

    @staticmethod
    def dens(C_, i, S, pair):
        """latent classes: log f(block) + log f(rest) - log f(row)"""
        a = [[], [], []]; S = S.astype(np.float32)
        for w, M in C_:
            w, M = w[i], M[i]; t = M.sum(1); W = np.einsum('ndz,nd->nz', M, S) if pair else np.tensordot(M, S, (1, 1)); w, t = (w, t) if pair else (w[:, :, None], t[:, :, None])
            for o, z in zip(a, (w + W, w + t - W, w + t)): o.append(lse(z, 1))
        a = [lse(np.stack(x), 0) for x in a]; return a[0] + a[1] - a[2]

    def feats(self, D, i, S, pair=False, lc=True):
        """pair: row i[k] at block S[k]; else every row at every block"""
        lf = self.lf; I = (S[:, lf.i] == S[:, lf.j]).astype(np.float32); F, O = lf.forest(S), 1 - I; L, E = D[0][i], D[1][i]; T, Tf, Et = L.sum(1), L @ self.full, E.sum(1); sd = lambda M, V: np.sqrt(np.einsum('ij,ij->i', M @ V, M) + .05); mo, mi, so, si, uo, su = O @ self.mr, I @ self.mr, sd(O, self.Vr), sd(I, self.Vr), O @ self.mu, np.sqrt(O @ self.vu + .05)
        if pair: W, Ti, Ei = (L * I).sum(1), (L * F).sum(1), (E * I).sum(1)
        else: W, Ti, Ei = L @ I.T, L @ F.T, E @ I.T; T, Tf, Et = T[:, None], Tf[:, None], Et[:, None]
        X = T - W; z1, z2 = (X - mo) / so, (X - uo) / su; info = np.broadcast_to((mo - uo) / 10, X.shape); a = np.stack([Ti - Tf] + ([self.dens(D[2], i, S, pair)] if lc else []) + [.5 * z1 ** 2 - .5 * z2 ** 2 + np.log(so / su)], -1).clip(-12, 12); b = np.stack([z1, z2, (W - mi) / si, np.log((Et - Ei) / np.maximum(O.sum(1), 1) + 1e-3), np.log(Ei / np.maximum(I.sum(1), 1) + 1e-3)], -1).clip(-6, 6)
        return np.concatenate([a, np.maximum(a, 0), b, b ** 2, info[..., None], a * info[..., None]], -1).astype(np.float32)

    def shared(self, rows, S, lc=True):
        """test rows x blocks from the regression shared by all blocks, log odds against (real + others) / 2. Their mean over that background must be 1 at every block; what is missing or too much is taken off"""
        b, c = self.lr[lc]; q = np.r_[self.test[rows], self.neg]; n = len(rows); h = max(4, int(1.2e5 / len(q))); out = []
        for a in range(0, len(S), h): F = self.feats(self.data, q, S[a:a + h], False, lc) @ b + c; out.append(F[:n] - np.log(self.wneg @ np.exp(np.clip(F[n:], -30, 6))))
        return np.concatenate(out, 1)

    def own(self, s, new=None, n2=3000):
        """the regression of one block: 3,000 rows joined at s against real rows and the other copies -> log odds of the test rows (and of new rows, a pair codes, folds)"""
        rng = np.random.default_rng(int(''.join(map(str, key(s))), 2)); S = np.array([s]); ot = self.nr + self.nt + np.arange(self.no); q, f, _ = self.join(np.tile(s, (n2, 1)), rng); F = np.concatenate([self.feats(self.data, np.r_[np.arange(self.nr), ot], S)[:, 0], self.feats(self.describe(q, f), np.arange(n2), S)[:, 0]]); z = np.r_[np.zeros(self.nr + self.no), np.ones(n2)]; w = np.r_[np.full(self.nr, .25 / self.nr), np.full(self.no, .25 / self.no), np.full(n2, .5 / n2)] * len(z); m, sd = F.mean(0), F.std(0) + 1e-6
        r = LogisticRegression(C=.05, max_iter=300).fit((F - m) / sd, z, sample_weight=w); o = lambda x: r.decision_function((x - m) / sd); a = o(self.feats(self.data, self.test, S)[:, 0]); return a if new is None else (a, o(self.feats(self.describe(*new), np.arange(len(new[0])), S)[:, 0]))


# ---- 3. to 5. one table
class Table:
    """real, test: frames; half: which real rows are the source on side 0 (the split of src/gen2_dump.py, on which the nets were fitted); known: mask of test rows known to be joined"""
    def __init__(self, real, test, num, cat, lat, seed=0, net=None, half=None, real0=None, known=None):
        self.real, self.test = real, test = fixed(real, num, cat, real), fixed(test, num, cat, real); self.cs, self.num, self.cat, self.d, self.n = num + cat, num, cat, len(num + cat), len(test); rng = self.rng = np.random.default_rng([seed, len(real), len(test), 77]); self.half = half = rng.random(len(real)) < .5 if half is None else np.asarray(half); self.known = np.zeros(self.n, bool) if known is None else np.asarray(known); u = self.free = ~self.known
        rd = [reader(real[half == h].reset_index(drop=True), real[half != h].reset_index(drop=True), test, num, cat, lat, rng, nn=None if net is None else neural(net, k, real if real0 is None else real0, real, num, cat, lat, rng, 600)) for k, h in enumerate((True, False))]; self.rate = [r for r, _ in rd]; self.rats = [r(test) for r in self.rate]
        rat = self.rat = np.exp(np.mean([np.log(r) for r in self.rats], 0)); self.w = em(rat[u]); self.logM, self.logN = np.log(rat @ self.w), self.bg(rat); pr = np.where(u, self.w[0] * np.exp(-self.logM), 0); self.sides = [Joined(real, test, pr, o, num, cat, rng) for _, o in rd]; self.memo = {}; self.sub = np.sort(rng.permutation(np.flatnonzero(u))[:2500])
    @staticmethod
    def bg(rat): return np.log(.5 + .5 * rat[:, 1:].mean(1))  # density of the background (real + others) / 2 over the density of real rows

    def fast(self, S, lc=True):
        r = self.sub if not lc else np.arange(self.n); o = []
        for a in range(0, len(S), 500): O = np.logaddexp(*[J.shared(r, S[a:a + 500], lc) for J in self.sides]) - log(2) + (self.logN - self.logM)[r][:, None]; o.append(gain(O[self.free[r]])[0] + O[self.known[r]].sum(0))
        return np.concatenate(o)

    def value(self, s):
        """gain of block s in nats (+ the log ratios of the rows known to be joined)"""
        k = key(s)
        if k not in self.memo: O = np.logaddexp(*[J.own(np.array(k)) for J in self.sides]) - log(2) + self.logN - self.logM; g, p = gain(O[self.free][:, None]); q = p[0] * np.exp(np.clip(O, -30, 12)); self.memo[k] = float(g[0] + O[self.known].sum()), float(p[0] * self.free.sum()), np.where(self.known, 1, q / (1 - p[0] + q)).astype(np.float32)
        return self.memo[k][0]

    def rows_to_block(self, s, starts=60):
        """the rows that block s names (weight = their probability to be joined) and the block they prefer: largest sum of their pairwise log lifts inside the two parts, by swaps from s and from random blocks"""
        self.value(s); w = self.memo[key(s)][2]; d = self.d; A = np.zeros((d, d)); best = None
        for J in self.sides: v = w @ J.data[0][J.test]; np.add.at(A, (J.lf.i, J.lf.j), v); np.add.at(A, (J.lf.j, J.lf.i), v)
        for x in np.concatenate([np.array([s]), randblocks(starts, d, np.random.default_rng(d))]):
            while True:
                w1, w0 = A @ x, A @ (1 - x); a, b = np.flatnonzero(x), np.flatnonzero(1 - x); D = (w0[a] - w1[a])[:, None] + (w1[b] - w0[b])[None] - 2 * A[np.ix_(a, b)]; i, j = np.unravel_index(D.argmax(), D.shape)
                if D[i, j] <= 1e-6: break
                x[a[i]], x[b[j]] = 0, 1
            v = float((A * np.equal.outer(x, x)).sum())
            if best is None or v > best[0] + 1e-6: best = v, key(x)
        return best[1]

    def climb(self, s, b, look=8):
        """swaps of two columns, at every step the `look` best neighbours by the shared regression get their own; where no swap helps, the block that the named rows prefer is tried"""
        while True:
            q = neighbours(np.array(s)); q = q[np.argsort(-self.fast(q))[:look]]; u = np.array([self.value(x) for x in q]); i = int(u.argmax())
            if u[i] > b + 1e-6: s, b = q[i], u[i]; continue
            c = self.rows_to_block(s)
            if self.value(c) <= b + 1e-6: return key(s), b
            s, b = c, self.value(c)

    def scan(self, most=20000, keep=300, first=24, climbs=3):
        """-> local optima, best first: [(block, gain)]. All blocks (above `most`: 3,000 random ones) with the cheap terms of the shared regression, the best `keep` with all terms, the best `first` with their own regression, climbs from the best `climbs`"""
        d, m = self.d, size(self.d); S = np.array([np.isin(range(d), c) for c in itertools.combinations(range(d), m)]).astype(int) if comb(d, m) <= most else np.unique(randblocks(3000, d, self.rng), axis=0); S = S[np.argsort(-self.fast(S, False))[:keep]]; S = S[np.argsort(-self.fast(S))[:first]]; v = np.array([self.value(s) for s in S]); return sorted(dict(self.climb(S[k], v[k]) for k in np.argsort(-v)[:climbs]).items(), key=lambda x: -x[1])

    def use(self, t, real, test, seeds=(0, 1, 2, 3)):
        """blocks of the pipeline: feats_split.table_split on copy seeds 0 to 3, as src/gen2_dump.py calls it for the test build"""
        o = [FS.table_split(t, real.reset_index(drop=True), self.num, self.cat, test.reset_index(drop=True), s) for s in seeds]; return [None if z is None or z['s'].min() == z['s'].max() else key(z['s']) for z in o]

    def worth(self, s, uses, n=500):
        """points (naming AUC + detection AUC) that fresh rows joined at s gain when the mixture knows s instead of the blocks in use (their mean, as the file means its copy seeds)"""
        o = []
        for k, J in enumerate(self.sides):
            A = self.half == (k == 0); rng = np.random.default_rng([k, 91]); S = np.tile(s, (n, 1)); q, f, p = J.join(S, rng, A); Y = glue(self.real.iloc[p[0]], self.real.iloc[p[1]], S); rat = np.concatenate([self.rats[k], self.rate[k](Y)]); M, N, u = rat @ self.w, self.bg(rat), self.free
            def post(b):  # probability of real and of G2 for test rows and fresh rows
                if b is None: G, w2 = np.zeros(len(M)), .02
                else: self.value(b); w2 = max(self.memo[key(b)][1] / u.sum(), .02); G = np.exp(np.clip(np.concatenate(J.own(np.array(b), (q, f))) + N, -30, 30))
                D = (1 - w2) * M + w2 * G; return self.w[0] * (1 - w2) / D, w2 * G / D
            best = post(s); old = [np.mean(x, 0) for x in zip(*[post(b) for b in uses])]; wr, wo = best[0][:self.n] * u, np.clip(1 - best[0] - best[1], 0, 1)[:self.n] * u
            def score(P): r, g = P; nm = g / np.maximum(1 - r, 1e-9); return wauc(nm[self.n:], nm[:self.n], wo), wauc(-r[self.n:], -r[:self.n], wr)
            o.append((*score(best), *score(old)))
        a = np.mean(o, 0); return a[0] + a[1] - a[2] - a[3], a

    def report(self, t, real, test):
        o = self.scan(); s, g = o[0]; uses = self.use(t, real, test); gu = [0. if b is None else self.value(b) for b in uses]; mark = log(comb(self.d, size(self.d))) + EXTRA; pts, a = self.worth(s, uses); nm = lambda b: '-' if b is None else ' '.join(sorted(c for c, v in zip(self.cs, b) if v)); near = [x for x, _ in o[1:]] or [None]
        return dict(table=t, columns=self.d, size=size(self.d), block=nm(s), gain=round(g, 1), rows=round(self.memo[s][1]), mark=round(mark, 1), present=g >= mark, second=nm(near[0]), gain_second=round(o[1][1], 1) if len(o) > 1 else np.nan, use=' | '.join(nm(b) for b in uses), gain_use='/'.join(f'{x:.1f}' for x in gu), off='/'.join('-' if b is None else str(swaps(b, s)) for b in uses), better=round(g - np.mean(gu), 1), naming=round(a[0], 3), naming_use=round(a[2], 3), detection=round(a[1], 3), detection_use=round(a[3], 3), points=round(pts, 3), repair=bool(g - np.mean(gu) >= mark and pts >= POINTS))


def run(t, seed=0, nn=None, labels='0'):
    tr, te, num, cat = C.load(t); real = tr[tr.label == 'real'].reset_index(drop=True); lat = {j: zoo.lattices(real[c].to_numpy(float), te[c].to_numpy(float)) for j, c in enumerate(num + cat) if c in num}; lab = tr[tr.label == 'G2'] if labels != '0' else tr.iloc[:0]; test = pd.concat([te[num + cat], lab[num + cat]], ignore_index=True); f = os.path.join(nn or C.CACHE, f'gen_nn_test_s{seed}_{t}.npz'); net = np.load(f) if os.path.exists(f) else None
    T = Table(real, test, num, cat, lat, seed, net=net, half=np.random.default_rng(seed + 9101 + C.tnum(t)).random(len(real)) < .5, known=np.arange(len(test)) >= len(te) if labels == '1' else None); r = T.report(t, real, te); return dict(r, nets=net is not None, labeled=len(lab)), T


if __name__ == '__main__':
    kw = dict(a.split('=', 1) for a in sys.argv[1:]); out, t0 = [], time.time()
    for t in kw['tables'].split(',') if 'tables' in kw else C.TABLES:
        t1 = time.time(); r, _ = run(t, int(kw.get('seed', 0)), kw.get('nn'), kw.get('labels', '0')); r['seconds'] = round(time.time() - t1); out.append(r)
        print(f"{t} {'REPAIR ' if r['repair'] else 'present' if r['present'] else '-      '} {r['block']} | gain {r['gain']} ({r['rows']} rows, mark {r['mark']}), next {r['gain_second']} | table_split: gain {r['gain_use']}, swaps off {r['off']} | better by {r['better']} | naming {r['naming_use']} -> {r['naming']}, detection {r['detection_use']} -> {r['detection']}, points {r['points']} | {r['seconds']}s", flush=True)
        if 'out' in kw: pd.DataFrame([r]).to_csv(kw['out'], mode='a', header=not os.path.exists(kw['out']), index=False)
    print(f'{len(out)} tables, {(time.time() - t0) / 60:.1f} min')
