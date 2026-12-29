"""In-table self-training on unlabeled test rows (IDEAS A136), GPU; python with torch and tabicl. Pass 1: TabICLv2 on the copies of src/gen2_dump.py scores the unlabeled rows U (both sides averaged, prior: real 0.5, the nine copies share the rest).
Pass 2: confident rows of U join the context with their guessed class; a row is never in the context that scores it (mode=cv: T rows are not in U; mode=test: U = the test rows, cut into `folds` parts; files with `tf` (IDEAS A152): one third is scored, U = the others, as in cv).
Variants: s1 = copies only, posterior > 0.7; s2 = all classes, posterior > 0.5; s3 = s2 with class shares from EM; s4 = s3 with a third pass.
Run: <python> -P src/icl_self.py mode=cv seed=0 [variants=s2] [cap=600] [ens=4] [folds=3] [tables=] [budget=] [ft=cache/ft_g{}.ckpt: fine-tuned weights, src/ft_icl.py] [cap2=150: rows per copy in the second pass, IDEAS A179] [p1=gen2V0: labels from a stored arm, IDEAS A180] [model=limix lens=4: LimiX-2 in the place of TabICLv2, src/icl_limix.py]  -> cache/icl_gen2<v>_<mode>_s<seed>_<t>.npz, pass 1 as v = s0"""
import os, sys, time, warnings
import numpy as np
if 'model=limix' not in sys.argv: from tabicl import TabICLClassifier
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from base_model import check
warnings.filterwarnings('ignore'); kw = dict(a.split('=') for a in sys.argv[1:]); mode, seed, cap, ens, folds = kw['mode'], int(kw['seed']), int(kw.get('cap', 600)), int(kw.get('ens', 4)), int(kw.get('folds', 3)); VAR = kw.get('variants', 's2').split(','); CACHE = os.environ.get('TT_CACHE', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cache'))


WEIGHTS = None  # fine-tuned weights of the other group of tables (IDEAS A159), set per table in run()


def fill(X, ref): m = np.nan_to_num(np.nanmedian(np.where(np.isfinite(ref), ref, np.nan), 0)); return np.where(np.isfinite(X), X, m).astype(np.float32)


def fit_predict(X, y, Q, nc):
    if kw.get('model') == 'limix': sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))) if 'icl_limix' not in sys.modules else None; import icl_limix; return icl_limix.fit_predict(X, y, Q, nc, int(kw.get('lens', 4)), seed)  # IDEAS A157
    m = TabICLClassifier(n_estimators=ens, random_state=seed, device=kw.get('device', 'cuda'), **({'model_path': WEIGHTS} if WEIGHTS else {})).fit(X, y); check(m, bool(WEIGHTS)); P = np.zeros((len(Q), nc), np.float32); P[:, m.classes_.astype(int)] = m.predict_proba(Q); return P


def balanced(P, n): w = np.r_[.5, np.full(P.shape[1] - 1, .5 / (P.shape[1] - 1))] / np.maximum(n / n.sum(), 1e-9) * (n > 0); P = P * w; return P / P.sum(1, keepdims=True)  # posterior under the fixed prior


def em(P, it=300):  # posterior after the shares of the classes in these rows are estimated by EM; P = posterior under the fixed prior
    n = np.r_[.5, np.full(P.shape[1] - 1, .5 / (P.shape[1] - 1))]; Q = np.clip(P, 1e-6, 1) / n; Q /= Q.max(1, keepdims=True); w = n.copy()
    for _ in range(it): R = Q * w; R /= R.sum(1, keepdims=True); w = R.mean(0)
    v = np.r_[max(w[0], .5), np.maximum(w[1:], .002)]; R = Q * v / v.sum(); return R / R.sum(1, keepdims=True)


def pseudo(P, v):  # s1 copies only, flat prior; s2 all classes, flat prior; s3 all classes, EM prior; s4 = s3 with a third pass
    if v in ('s3', 's4'): P = em(P)
    c, p = P.argmax(1), P.max(1); return (c, (c > 0) & (p > .7)) if v == 's1' else (c, p > .5)


CAP2 = int(kw.get('cap2', cap))  # rows per copy in the second pass (IDEAS A179)


def fewer(X, y, s): r = np.random.default_rng(seed + 991 + s); i = np.concatenate([np.flatnonzero(y == 0)] + [np.sort(r.permutation(np.flatnonzero(y == c))[:CAP2]) for c in np.unique(y) if c]); return X[i], y[i]


def stored(t, z):  # p1=gen2V0: labels from a stored arm of the main cache instead of a first pass; p1=gen2V2 gives a third pass (IDEAS A180)
    q = np.load(os.path.join(kw.get('p1dir', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cache')), f"icl_{kw['p1']}_{mode}_s{seed}_{t}.npz")); assert (q['tid'] == z['tid']).all() and list(q['names']) == list(z['names']); return q['PT'][:, 0].astype(np.float32)


def run(t):
    global WEIGHTS; WEIGHTS = kw['ft'].format(1 - int(t[1:]) % 2) if 'ft' in kw else None
    z = np.load(os.path.join(CACHE, f'icl_gin2_{mode}_s{seed}_{t}.npz')); mode_ = 'cv' if 'tf' in z.files else mode; rng = np.random.default_rng(seed + 377 + int(t[1:])); nc = len(z['names']) + 1; unl = z['unl'] if 'unl' in z.files else np.array([str(i).startswith('U_') for i in z['tid']]); S = []  # unl: rows without a label, the test rows
    for s in (0, 1): X, y = z[f'rx{s}'], z[f'ry{s}']; i = np.concatenate([np.where(y == 0)[0]] + [rng.permutation(np.where(y == c)[0])[:cap] for c in np.unique(y) if c]); S.append((fill(X[i], X), y[i], fill(z[f'rt{s}'], X)))
    P1 = np.stack([balanced(fit_predict(X, y, Q, nc), np.bincount(y, minlength=nc)) for X, y, Q in S]) if 'p1' not in kw else stored(t, z); out = {'s0': P1}; M = P1.mean(0); part = np.where(unl, rng.integers(0, folds, len(unl)), -1) if mode_ != 'cv' else np.full(len(unl), -1)
    def second(M, v):
        q0 = pseudo(np.where(unl[:, None], M, np.nan)[unl], v); c, ok = np.zeros(len(unl), int), np.zeros(len(unl), bool); c[unl], ok[unl] = q0; P2 = np.zeros_like(P1); cnt[v] = np.bincount(c[ok], minlength=nc).tolist()
        for s, (X_, y_, Q) in enumerate(S):
            for k in (range(folds) if mode_ != 'cv' else [-1]):
                use = ok & (part != k) if mode_ != 'cv' else ok; X, y = (X_, y_) if CAP2 >= cap else fewer(X_, y_, s); q = (part == k) | ((part == -1) & (k == 0)) if mode_ != 'cv' else np.ones(len(unl), bool); X2, y2 = np.concatenate([X, Q[use]]), np.r_[y, c[use]]; P2[s][q] = balanced(fit_predict(X2, y2, Q[q], nc), np.bincount(y2, minlength=nc))
        return P2
    cnt = {}
    for v in [v for v in VAR if v != 's0']: out[v] = second(M, v)  # variants=s0: the first pass alone
    if 's4' in VAR:  # third pass: labels from the second (mode=cv: rows of U were in its context there, so their scores are too sure; mode=test: scored out of fold)
        out['s4'] = second(out['s4'].mean(0), 's4')
    return out, z['names'], z['tid'], cnt


if __name__ == '__main__':
    t0 = time.time()
    for t in kw['tables'].split(',') if 'tables' in kw else [f'T{i:02d}' for i in range(1, 39)]:
        f = lambda v: os.path.join(CACHE, f'icl_gen2{v}_{mode}_s{seed}_{t}.npz')
        if os.path.exists(f(VAR[-1])) or not os.path.exists(os.path.join(CACHE, f'icl_gin2_{mode}_s{seed}_{t}.npz')): continue
        if time.time() - t0 > 60 * float(kw.get('budget', 1e9)): print('budget reached before', t); break
        t1 = time.time(); o, names, tid, n = run(t); [np.savez_compressed(f(v), PT=P[:, None], names=names, tid=tid) for v, P in o.items()]; print(t, '%.0f s' % (time.time() - t1), n, flush=True)
    print('done %.1f min' % ((time.time() - t0) / 60))
