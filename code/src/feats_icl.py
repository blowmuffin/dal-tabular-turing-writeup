"""In-context features, step 3 (IDEAS A111 / A113): row features from the TabICLv2 outputs of src/icl_run.py. No organizer label behind any of them.
i_c_*: how unlikely each value is given the rest of its row (percentile of -log density among reference rows of the same fold), summed up over the columns; i_p_*: where numeric values sit in their predicted
distribution (0 = centre, 1 = tail); i_s_*: probability of the four corruption kinds; i_r_*: probability of the eight replica kinds; *_syn = 1 - P(real).
Reference and T rows get the same treatment: one model that never saw the row (symmetric, LESSONS mistakes row 1). mean_scores() gives the in-table detection scores averaged over all models of a task.
Cache: cache/b2icl_<mode>_s<seed>_<t>.parquet."""
import os, warnings
import numpy as np, pandas as pd
import common as C

KINDS = ['gc_grid', 'cart', 'indep', 'smote', 'clip', 'shrink', 'wide', 'splice']
ICL_COLS = ['i_c_lg', 'i_c_mean', 'i_c_max', 'i_c_hi', 'i_c_lo', 'i_c_top3', 'i_c_num', 'i_c_cat', 'i_p_ext', 'i_p_hi', 'i_p_mid', 'i_p_pos', 'i_s_syn', 'i_s_ind', 'i_s_half', 'i_s_one', 'i_s_blk', 'i_r_syn'] + ['i_r_' + k for k in KINDS]
pct = lambda ref, v: (np.searchsorted(np.sort(ref), v, 'left') + np.searchsorted(np.sort(ref), v, 'right')) / (2 * max(len(ref), 1))


def _files(t, mode, seed):
    return {a: os.path.join(C.CACHE, f'icl_{a}_{mode}_s{seed}_{t}.npz') for a in ('in', 'ssl', 'rep', 'cond')}


def _upct(LR, L, ref):  # in-column percentile of L among the reference rows `ref` of LR
    return np.stack([pct(LR[ref, j], L[:, j]) if np.isfinite(LR[ref, j]).all() else np.full(len(L), np.nan) for j in range(L.shape[1])], 1)


def _cond(U, P, isnum):
    m = lambda A, f: f(A, axis=1) if A.shape[1] else np.full(len(A), np.nan); e = np.abs(2 * P[:, isnum] - 1); s = np.sort(U, 1)
    return [m(-np.log(1.001 - U), np.nanmean), m(U, np.nanmean), m(U, np.nanmax), m((U > .9) * 1., np.nanmean), m((U < .1) * 1., np.nanmean), m(s[:, -3:], np.nanmean), m(U[:, isnum], np.nanmean), m(U[:, ~isnum], np.nanmean),
            m(e, np.nanmean), m((e > .95) * 1., np.nanmean), m((e < .3) * 1., np.nanmean), m(P[:, isnum], np.nanmean)]


def addon(t, mode, seed):
    path = os.path.join(C.CACHE, f'b2icl_{mode}_s{seed}_{t}.parquet')
    if os.path.exists(path): return pd.read_parquet(path)
    f = _files(t, mode, seed)
    if not all(os.path.exists(p) for p in f.values()): return None
    warnings.simplefilter('ignore', RuntimeWarning)
    z, s, r, c = (np.load(f[a]) for a in ('in', 'ssl', 'rep', 'cond')); fr, ft, nT = z['fr'], z['ft'], len(z['tid']); iT = np.arange(nT); p = z['R'].shape[1]; isnum = np.arange(p) < p - int(z['ncat'])
    LT, UT = c['LT'][ft, iT], c['UT'][ft, iT]; VR, VT = np.full(c['LR'].shape, np.nan), np.full(LT.shape, np.nan)
    for k in range(int(fr.max()) + 1): VR[fr == k], VT[ft == k] = _upct(c['LR'], c['LR'][fr == k], fr == k), _upct(c['LR'], LT[ft == k], fr == k)
    ST, RT = s['PT'][ft, iT], r['PT'][np.where(z['tside'], 0, 1), z['tf'], iT]
    def block(V, P, S, Q): S, Q = np.where(S.sum(0) > 0, S, np.nan), np.where(Q.sum(0) > 0, Q, np.nan); return np.column_stack(_cond(V, P, isnum) + [1 - S[:, 0]] + [S[:, i] for i in range(1, 5)] + [1 - Q[:, 0]] + [Q[:, i] for i in range(1, 9)])
    BR, BT = block(VR, c['UR'], s['PR'], r['PR']), block(VT, UT, ST, RT); out = []
    for role, ids, B in (('R', z['rid'], BR), ('T', z['tid'], BT)):
        d = pd.DataFrame({'row_id': [str(i) for i in ids], 'role': role})
        for i, n in enumerate(ICL_COLS): d[n] = B[:, i]; g = BR[:, i][np.isfinite(BR[:, i])]; d['p_' + n] = np.where(np.isfinite(B[:, i]), pct(g, np.nan_to_num(B[:, i])), np.nan) if len(g) else np.nan
        out.append(d)
    out = pd.concat(out, ignore_index=True); out.to_parquet(path); return out


def mean_scores(t, mode, seed):
    """T rows: the three in-table detection scores, each the mean over all models of its task (index = row_id)."""
    z, s, r, c = (np.load(_files(t, mode, seed)[a]) for a in ('in', 'ssl', 'rep', 'cond')); fr = z['fr']; warnings.simplefilter('ignore', RuntimeWarning)
    lg = np.mean([np.nanmean(-np.log(1.001 - _upct(c['LR'], c['LT'][k], fr == k)), 1) for k in range(int(fr.max()) + 1)], 0)
    return pd.DataFrame({'cond': lg, 'ssl': 1 - s['PT'].mean(0)[:, 0], 'rep': 1 - r['PT'].mean((0, 1))[:, 0]}, index=[str(i) for i in z['tid']])


def attach(D, mode, seed):
    A = pd.concat([a.assign(table=t) for t in D.table.unique() if (a := addon(t, mode, seed)) is not None], ignore_index=True)
    return D.merge(A, on=['table', 'row_id', 'role'], how='left', validate='many_to_one')
