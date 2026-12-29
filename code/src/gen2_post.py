"""Last step of the build: the nine generator copies, scored inside each table with self-training on the test rows (src/gen2_dump.py, gen_nn.py, icl_self.py: cache/icl_gen2s2_test_s<seed>_<t>.npz), enter the submission file.
P = P(real), P(copy of G1..G9) under the fixed prior (real 0.5, copies 1/18 each), mean over seeds. Soft prior per table (IDEAS A137): EM on the test rows gives the share of every class; a generator above 1 % weighs 1.02, any other 0.02.
G columns (A132): P_mix(g) x Q(g)^q, renormalised; Q = posterior among the nine generators under the soft prior; P_mix = the naming columns of `base`.
synthetic (A133 / A136): L(det) + 0.04 rel + w L(hp), L(p) = -log(1.001 - p) on the rank inside the table; hp = log odds of synthetic under the soft prior, det and rel from cache/icl_parts_test<tag>_s<seed>.parquet (src/icl_post.py), means over seeds.
Run: <python> -P src/gen2_post.py base=<csv> name=<out> seeds=<of the copies> [detseeds=<of the detector>] [tag=_icl_heap] [w=1: 3 since IDEAS A161 / A168] [q=2] [a=1: exponent of the naming columns of base; a=0.2 q=1 since IDEAS A171] [prior=1] [floor=G1:.5,G4:.5,G5:.5,G6:.3: weight in `synthetic` of a generator that EM puts at 1 % or less, 0.02 for those not named; the G columns keep 0.02, IDEAS A177] [pres=1: weights graded by the likelihood ratio of a generator's presence, times the EM share in the G columns, IDEAS A187-A189] [pop=1: with pres=1, the share of real rows held at the value of src/pop_size.py where that is safe, IDEAS A197] [qmin=1e-3: floor of Q in the G columns, 1e-5 since IDEAS A192] [arm=gen2s2+gen2A2: mean of several models, IDEAS A152] [garm=<models for the G columns, if other than arm; own seeds per model with gen2Z2@0,1>: IDEAS A167] [avg=mean|geo: IDEAS A150] [det=1: 0 keeps `synthetic` of the base file]"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
L = lambda p: -np.log(1.001 - np.clip(p, 0, 1)); PRI = np.r_[.5, np.full(9, .5 / 9)]


def pos(v, tab): g = pd.Series(np.asarray(v, float)).groupby(np.asarray(tab)); return ((g.rank() - .5) / g.transform('size')).to_numpy()


def shares(P, it=500):
    Q = P / PRI; Q = Q / Q.max(1, keepdims=True); w = PRI.copy()
    for _ in range(it): R = Q * w; R /= R.sum(1, keepdims=True); w = R.mean(0)
    return w


def em(R, w, it, real=None):
    for _ in range(it):
        r = R * w; r /= r.sum(1, keepdims=True); w = r.mean(0)
        if real is not None: w[1:] *= (1 - real) / w[1:].sum(); w[0] = real  # share of real rows known (IDEAS A197)
    return w, np.log((R * w).sum(1)).sum()


def presence(P, floor, real=None):
    """weights of the nine generators for `synthetic` and for the G columns (IDEAS A187 / A188); D = log likelihood of the test rows with a generator minus without it, EM refitted"""
    R = np.clip(P, 1e-6, 1) / PRI; R = R / R.max(1, keepdims=True); w, l = em(R, PRI.copy(), 150, real); D = np.empty(9)
    for g in range(9): v = w.copy(); v[g + 1] = 0; v = np.maximum(v, 1e-6 * (np.arange(10) != g + 1)); D[g] = l - em(R, v / v.sum(), 60, real)[1]
    p = 1 / (1 + np.exp(-np.maximum(D, 0))); return floor + (1.02 - floor) * p, (.02 + p) * np.maximum(w[1:] / max(w[1:].sum(), 1e-9), .03)


def soft(P, own, prior=True, floor=.02, v=None):
    """log odds of synthetic, posterior among the nine generators, shares; own = the rows the shares are estimated on (the unlabeled test rows)"""
    P = np.clip(P, 1e-6, 1); w = shares(P[own]); v = v if v is not None else np.where(w[1:] > .01, 1.02, floor) if prior else np.ones(9); Z = P[:, 1:] / PRI[1:] * v / v.sum(); return np.log(Z.sum(1)) - np.log(P[:, 0] / PRI[0]), Z / Z.sum(1, keepdims=True), w


def average(X, avg):
    """X = models x rows x classes -> rows x classes: mean of the probabilities, or geo = mean of their logarithms, renormalised (IDEAS A150)"""
    if avg == 'mean': return X.mean(0)
    P = np.exp(np.log(np.clip(X, 1e-6, 1)).mean(0)); return P / P.sum(1, keepdims=True)


def table(t, seeds, mode='test', arm='gen2s2', avg='mean'):
    """average over seeds and sides of P; rows as in the first file"""
    if '@' in arm:  # gen2s2@0,1,2,3+gen2Z2@0,1 = own seeds per model, every model weighs the same (IDEAS A167)
        R = [table(t, [int(s) for s in (m.split('@') + [','.join(map(str, seeds))])[1].split(',')], mode, m.split('@')[0], avg) for m in arm.split('+')]; assert all((i == R[0][1]).all() for _, i in R); return average(np.stack([p for p, _ in R]), avg), R[0][1]
    X, ids = [], None
    for m, s in [(m, s) for m in arm.split('+') for s in seeds]:
        z = np.load(os.path.join(C.CACHE, f'icl_{m}_{mode}_s{s}_{t}.npz')); assert list(z['names']) == C.GENS; i = [str(x) for x in z['tid']]; ids = ids or i; assert ids == i; X.append(z['PT'].mean((0, 1)).astype(float)[None] if avg == 'mean' else z['PT'].reshape(-1, *z['PT'].shape[-2:]).astype(float))
    return average(np.concatenate(X), avg), np.array(ids)


def name_cols(P, Q, q=2., a=1., lo=1e-3): e = a * np.log(np.clip(P, 1e-4, 1)) + q * np.log(np.clip(Q, lo, 1)); e = np.exp(e - e.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


if __name__ == '__main__':
    kw = dict(a.split('=', 1) for a in sys.argv[1:]); seeds = [int(s) for s in kw['seeds'].split(',')]; ds = [int(s) for s in kw.get('detseeds', kw['seeds']).split(',')]; ids = C.test_ids().reset_index(drop=True); ids['row_id'] = ids.row_id.astype(str); assert ids.row_id.is_unique
    sub = pd.read_csv(os.path.join(C.SUBS, kw['base']), dtype={'row_id': str}); assert (sub.row_id == ids.row_id).all(); hp, Q, W = np.full(len(ids), np.nan), np.full((len(ids), 9), np.nan), {}; FL = dict(x.split(':') for x in kw['floor'].split(',')) if 'floor' in kw else {}; assert set(FL) <= set(C.GENS); FL = np.array([float(FL.get(g, .02)) for g in C.GENS])
    POP = {}
    if kw.get('pop') == '1': import pop_size; assert kw.get('pres') == '1'; POP = pop_size.share(); print('real share held in', len(POP), 'tables')
    for t, ix in ids.groupby('table').indices.items(): P, i = table(t, seeds, arm=kw.get('arm', 'gen2s2'), avg=kw.get('avg', 'mean')); te = set(ids.row_id.iloc[ix]); own = np.array([x in te for x in i]); vs, vg = presence(P[own], FL, POP.get(t)) if kw.get('pres') == '1' else (None, None); a, b, W[t] = soft(P, own, kw.get('prior', '1') == '1', v=vg); a = soft(P, own, kw.get('prior', '1') == '1', FL, vs)[0]; k = pd.Series(range(len(i)), index=i).loc[ids.row_id.iloc[ix]].to_numpy(); hp[ix], Q[ix] = a[k], b[k]
    assert not ('garm' in kw and 'pres' in kw), 'pres= is not built for garm='
    for t, ix in ids.groupby('table').indices.items() if 'garm' in kw else []: P, i = table(t, seeds, arm=kw['garm'], avg=kw.get('avg', 'mean')); te = set(ids.row_id.iloc[ix]); b = soft(P, np.array([x in te for x in i]), kw.get('prior', '1') == '1')[1]; Q[ix] = b[pd.Series(range(len(i)), index=i).loc[ids.row_id.iloc[ix]].to_numpy()]  # other members for the G columns (IDEAS A167)
    assert np.isfinite(hp).all() and np.isfinite(Q).all(); sub[C.GENS] = np.round(name_cols(sub[C.GENS].to_numpy(), Q, float(kw.get('q', 2)), float(kw.get('a', 1)), float(kw.get('qmin', 1e-3))), 6); W = pd.DataFrame(W, index=['real'] + C.GENS).T; print('mean share', W.mean().round(3).to_dict()); print('generators above 1 % per table', (W[C.GENS] > .01).sum(1).value_counts().sort_index().to_dict())
    if kw.get('det', '1') == '1':
        P = 0
        for s in ds: x = pd.read_parquet(os.path.join(C.CACHE, f"icl_parts_test{kw.get('tag', '_icl_heap')}_s{s}.parquet")); x = x.set_index(x.row_id.astype(str)); P = P + x[~x.index.duplicated()].loc[ids.row_id, ['det', 'rel']] / len(ds)
        v = pd.Series(L(pos(P.det, ids.table)) + .04 * P.rel.to_numpy() + float(kw.get('w', 1)) * L(pos(hp, ids.table))); g = v.groupby(ids.table); sub['synthetic'] = ((v - g.transform('min')) / (g.transform('max') - g.transform('min'))).round(6)
    print(kw['name'], C.write_submission(sub, kw['name']))
