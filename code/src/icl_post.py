"""Detection score with the in-context terms (IDEAS A111 / A114): every part is read as a percentile p among the table's REAL reference rows, so the form does not depend on the synthetic share of a table.
S = L(p_detector) + 0.04 * (r_miss + q_miss) + L(p_i_r_syn) + 0.5 * L(p_i_s_syn) + L(p_i_c_lg) [+ g5 * L(p of i_r_smote / P(real))], L(p) = -log(1.001 - p), mean over seeds, min-max scaled inside the table.
Detector percentiles are out of fold: the table's reference rows and its T rows are cut into KD folds; fold k of both is scored by a detector that never saw fold k of the reference rows (a detector that trained
on them would rank them too low). mode=cv leaves the whole table out (same as b2.py cv) and prints the AUCs; mode=test replaces `synthetic` in a submission file, G columns untouched.
Run: <python> -P src/icl_post.py mode=cv seeds=1 [icl=1] [heap=1] [g5=0]      <python> -P src/icl_post.py mode=test base=<csv> name=<out> seeds=0,1,2 [icl=1] [reuse=1: read the parts of an earlier run]"""
import os, sys, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, b2, feats_rel as FR, feats_icl as FI
from feats import assign_folds
KD = 3; L = lambda p: -np.log(1.001 - np.clip(p, 0, 1))
BASE = dict(det='all', att='pct', ext=True, attm='lrz', detm='blend', cond=1, ssl=1, lat=True, sib=True)


def pct(ref, v): ref = np.sort(ref); return (np.searchsorted(ref, v, 'left') + np.searchsorted(ref, v, 'right')) / (2 * len(ref))


def det_p(D, t, O, seed, mode):
    """percentile of the T rows of table t among its reference rows, mean over the detector's members"""
    warnings.filterwarnings('ignore'); b2.OPT.update(O); own = (D.table == t).to_numpy(); R = np.where(own & (D.role == 'R').to_numpy())[0]; T = np.where(own & (D.role == 'T').to_numpy())[0]; cols = b2.feat_cols('all'); out = np.zeros(len(T))
    if mode == 'cv':
        for m in b2.det_train(D[~own], seed, 300)[1:]: out += pct(m.predict_proba(D.iloc[R][cols])[:, 1], m.predict_proba(D.iloc[T][cols])[:, 1])
    else:
        fr, ft = assign_folds(len(R), KD, seed + 61), assign_folds(len(T), KD, seed + 62)
        for k in range(KD):
            keep = np.ones(len(D), bool); keep[R[fr == k]] = False; keep &= ~((D.role == 'T') & D.label.isna()).to_numpy()
            for m in b2.det_train(D[keep], seed, 300)[1:]: out[ft == k] += pct(m.predict_proba(D.iloc[R[fr == k]][cols])[:, 1], m.predict_proba(D.iloc[T[ft == k]][cols])[:, 1])
    return pd.Series(out / 2, index=D.row_id.to_numpy()[T].astype(str))


def parts(mode, seed, O, jobs=3):
    b2.OPT.update(O); D = b2.load_all(mode, seed, 300); D = D[list(dict.fromkeys(['table', 'row_id', 'role', 'label'] + b2.feat_cols('all')))]; tabs = sorted(D.table.unique()); P = Parallel(n_jobs=jobs)(delayed(det_p)(D, t, O, seed, mode) for t in tabs); out = []
    for t, p in zip(tabs, P):
        a = FI.addon(t, mode, seed); a = a[a.role == 'T'].assign(row_id=lambda x: x.row_id.astype(str)).set_index('row_id').loc[p.index]; Rr = FI.addon(t, mode, seed); Rr = Rr[Rr.role == 'R']; r = FR.addon(t, mode, seed)
        rel = r[r.role == 'T'].assign(row_id=lambda x: x.row_id.astype(str)).drop_duplicates('row_id').set_index('row_id').loc[p.index][['r_miss', 'q_miss']].fillna(0).sum(1).to_numpy() if r is not None else 0.; q = lambda x: (x.i_r_smote / (1 - x.i_r_syn + 1e-4)).fillna(0).to_numpy(float)
        out.append(pd.DataFrame({'table': t, 'row_id': p.index, 'label': D[(D.table == t) & (D.role == 'T')].label.to_numpy(), 'det': p.to_numpy(), 'rel': rel, 'rep': a.p_i_r_syn.fillna(.5).to_numpy(), 'ssl': a.p_i_s_syn.fillna(.5).to_numpy(), 'cond': a.p_i_c_lg.fillna(.5).to_numpy(), 'g5': pct(q(Rr), q(a))}))
    return pd.concat(out, ignore_index=True)


def combine(X, g5=0.): return L(X.det) + 0.04 * X.rel + L(X.rep) + 0.5 * L(X.ssl) + L(X.cond) + g5 * L(X.g5)


if __name__ == '__main__':
    kw = dict(a.split('=', 1) for a in sys.argv[1:]); mode, seeds, g5 = kw['mode'], [int(s) for s in kw['seeds'].split(',')], float(kw.get('g5', 0)); O = dict(BASE, icl=kw.get('icl', '0') == '1', heap=kw.get('heap', '0') == '1', gen=kw.get('gen', '0') == '1', gen2=kw.get('gen2', '0') == '1'); tag = ('_icl' if O['icl'] else '') + ('_heap' if O['heap'] else '') + ('_gen' if O['gen'] else '') + ('_gen2' if O['gen2'] else ''); warnings.filterwarnings('ignore')
    if mode == 'cv':
        from sklearn.metrics import roc_auc_score
        for s in seeds:
            X = parts('cv', s, O); X.to_parquet(os.path.join(C.CACHE, f"icl_parts_cv{tag}_s{s}.parquet")); X['S'] = combine(X, g5); X['S5'] = combine(X, .5); o = []
            for t, d in X.groupby('table'):
                for g in sorted(set(d.label) - {'real'}): m = d.label.isin(['real', g]); o.append(dict(table=t, gen=g, **{c: roc_auc_score(d.label[m] == g, d[c][m]) for c in ('det', 'rep', 'ssl', 'cond', 'S', 'S5')}))
            o = pd.DataFrame(o); o.to_csv(os.path.join(C.CACHE, f"icl_post_cv{tag}_s{s}.csv"), index=False); print('seed', s, o.drop(columns=['table', 'gen']).mean().round(4).to_dict()); print(o.groupby('gen')[['det', 'rep', 'ssl', 'cond', 'S', 'S5']].mean().round(3).T.to_string())
    else:
        sub = pd.read_csv(os.path.join(C.SUBS, kw['base']), dtype={'row_id': str}); tab = C.test_ids().table.to_numpy(); acc = np.zeros(len(sub))
        for s in seeds: f = os.path.join(C.CACHE, f'icl_parts_test{tag}_s{s}.parquet'); X = pd.read_parquet(f) if kw.get('reuse') == '1' else parts('test', s, O); X.to_parquet(f); v = pd.Series(combine(X, g5).to_numpy(), index=X.row_id); v = v[~v.index.duplicated()].reindex(sub.row_id); assert v.notna().all(); acc += v.to_numpy() / len(seeds); print('seed', s, flush=True)
        g = pd.Series(acc).groupby(tab); sub['synthetic'] = ((acc - g.transform('min')) / (g.transform('max') - g.transform('min'))).round(6).to_numpy(); print(kw['name'], C.write_submission(sub, kw['name']))
