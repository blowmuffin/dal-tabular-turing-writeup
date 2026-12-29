"""B2: two-stage model (IDEAS A9).

Stage 1, per table (`build`): reference R = train real rows (cv: the 60 % not held out). Rows T to score
(cv: labeled synthetic + 40 % held-out real rows = the pseudo-test of b1_adv; test: test rows + labeled
synthetic rows). For R and T rows: row-level features against R with symmetric reference folds
(src/feats.py grid, match, dist; `extra_feats` below: range and spacing to the nearest reference value),
and an adversarial out-of-fold score (R vs T, raw + row features). Each aggregate also as its percentile
among the R rows of the table, plus a few table descriptors, so that stage 2 can pool tables.
Cached in cache/b2_<mode>_s<seed>_<table>.parquet.

Stage 2, across tables: detector = LightGBM, R rows (0) vs labeled synthetic rows (1) of the training
tables; attribution = 9-class LightGBM on labeled synthetic rows. cv: leave-table-out over the 32
tables with labels, scored with common.score on the pseudo-test. test: trained on all tables, writes
subs/<name>.csv.

Usage: .venv/Scripts/python.exe -P src/b2.py cv   [seed=0] [n_est=300] [det=all] [att=all] [tag=b2]
       .venv/Scripts/python.exe -P src/b2.py test [seed=0] [n_est=300] [det=all] [att=all] [name=b2]
det / att = feature set of the stage-2 detector / attribution model: all, nodesc, pct (see feat_cols).
ext=1 adds the exact-extreme features (IDEAS A11); its features are cached under b2_<mode>_s<seed>_ext_<t>.
cls=1 adds grid-hit / beyond-range / exact-extreme / spacing means per numeric-column cardinality class
(IDEAS A13), stage 2 only (the adversarial score does not see them); cache tag _cls.
attm = attribution model: lgb (default), reg (regularized LightGBM), lr (multinomial logistic regression); IDEAS A17.
detm = detector: lgb (default), lr (logistic regression), blend (mean within-table rank of both); IDEAS A18.
"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from b1_adv import params  # noqa: E402
from feats import assign_folds, row_feats  # noqa: E402

REF_K = 5
FAMS = ('grid', 'match', 'dist')
FRAC = 0.4
AGG_BASE = ['g_hit_share', 'g_miss_frac', 'g_cat_logf_min', 'g_cat_logf_mean', 'm_max', 'm_2nd', 'm_gap',
       'm_n_at_max', 'd_nn1', 'd_nn2', 'd_ratio', 'e_oor_share', 'e_logd_mean', 'e_logd_max',
       'e_near_share', 'adv']
AGG_EXT = ['e_ext_share', 'e_ext_any']  # option ext=1 (IDEAS A11, dp1 I9)
CLS_BINS = (10, 50, 500)  # real cardinality classes of numeric columns: <=10, 11-50, 51-500, >500
AGG_CLS = [f'c{k}_{s}' for k in range(4) for s in ('hit', 'oor', 'ext', 'ld')]  # option cls=1 (IDEAS A13)
AGG_COND = ['c_res_mean', 'c_res_max', 'c_res_hi', 'c_nll_mean', 'c_nll_max', 'c_depth_mean', 'c_out5', 'c_in50']  # option cond=1 (IDEAS A24)
AGG_COND2 = ['c_res_lo', 'c_res_lo25', 'c_res_med', 'c_nll_lo']  # option cond=2 (IDEAS A27)
AGG_SSL = ['s_ind', 's_half', 's_one', 's_blk']  # option ssl=1 (IDEAS A28), src/feats_ssl.py, cached apart
AGG_SSL2 = ['s_nn', 's_smote', 's_knn', 's_shr']  # option ssl=2 adds these (IDEAS A29)
AGG_CJ = ['k_tup_seen', 'k_tup_logn', 'k_pair_unseen', 'k_pair_minlog']  # option cj=1 (IDEAS A30), src/feats_cj.py
AGG_POOL = ['v_shift_mean', 'v_shift_max', 'v_shift_min', 'v_pool_seen', 'q_nn1', 'q_nn5', 'q_gap']  # option pool=1 (IDEAS A31), test mode only
AGG_SSL3 = ['s_gc', 's_gmm', 's_noise', 's_cart']  # option ssl=3 adds these to ssl=1 (IDEAS A34)
AGG_SIDE = ['e_min_share', 'e_max_share', 'e_below_share', 'e_above_share', 'c_low_depth', 'c_high_depth']  # option side=1 (IDEAS A36)
AGG_REP = ['r_gc_grid', 'r_clip', 'r_shrink', 'r_wide', 'r_smote', 'r_cart', 'r_indep']  # option rep=1 (IDEAS A40)
AGG_DQ = ['q_nn1', 'q_nn2', 'q_ratio', 'q_nn5']  # option dq=1 (IDEAS A41)
AGG_LAT = ['l_d2', 'l_s2', 'l_ratio', 'l_wmax', 'l_w2']  # option lat=1 (IDEAS A55), src/feats_lat.py
AGG_RNN = ['rn1_02', 'rn2_02', 'rn1_003', 'rp_ml', 'rp_n']  # option rnn=1 (IDEAS A88), src/feats_rnn.py
AGG_FP = ['f_d10', 'f_d10hi', 'f_spk', 'f_clf', 'f_lcc', 'f_lcn', 'f_lnn', 'f_tup', 'f_sd1', 'f_sgain']  # option fp=1 (IDEAS A89), src/feats_fp.py
AGG_REC = ['rc_share', 'rc_share2', 'rc_log', 'rc_n', 'rc_seen']  # option rec=1 (IDEAS A92), src/feats_rec.py
AGG_PU = ['pu']  # option pu=1 (IDEAS A94), src/feats_pu.py, test mode only
AGG_REP2 = ['r2_gc_grid', 'r2_cart', 'r2_indep', 'r2_smote', 'r2_clip', 'r2_shrink', 'r2_wide', 'r2_splice']  # option rep2=1 (IDEAS A97), src/feats_rep2.py
from feats_gen2 import GEN2_COLS as AGG_GEN2  # option gen2=1 (IDEAS A131), src/feats_gen2.py; needs src/gen2_dump.py, src/gen_nn.py and src/icl_run.py arms=gen2 first
from feats_gen import GEN_COLS as AGG_GEN  # option gen=1 (IDEAS A125), src/feats_gen.py; needs src/gen_dump.py and src/icl_run.py arms=gen first
from feats_heap import HEAP_COLS as AGG_HEAP  # option heap=1 (IDEAS A124), src/feats_heap.py
from feats_split import SPL_COLS as AGG_SPL  # option spl=1 (IDEAS A121), src/feats_split.py
from feats_zoo import ZOO_COLS as AGG_ZOO  # option zoo=1 (IDEAS A120), src/feats_zoo.py
from feats_icl import ICL_COLS as AGG_ICL  # option icl=1 (IDEAS A111 / A113), src/feats_icl.py; needs src/icl_dump.py and src/icl_run.py first
AGG_SIBT = ['st_best', 'st_top5']  # option sibt=1 (IDEAS A108), src/feats_sibt.py, test mode only
AGG_SIB = ['sb_best', 'sb_top5', 'sb_raw']  # option sib=1 (IDEAS A87), src/feats_sib.py
AGG_REL = ['r_n', 'r_on', 'r_llr', 'q_llr']  # option rel=1 (IDEAS A85), src/feats_rel.py
AGG_TAIL = ['x_n', 'x_ll', 'x_lt', 'x_odd', 'x_miss']  # option tail=1 (IDEAS A62), src/feats_tail.py
AGG_DAT = ['z_det_mean', 'z_det_max'] + ['z_G%d' % i for i in range(1, 10)]  # option dat=1 (IDEAS A47)
AGG_WH = ['w_ll', 'w_surp_max', 'w_miss_hi', 'w_hit_lo']  # option wh=1 (IDEAS A26), src/feats_wh.py, cached apart
DESC = ['t_n_num', 't_n_cat', 't_log_n', 't_hit_mean', 't_mmax_mean', 't_dnn1_med']
R_PER_TABLE = 1500  # real rows per table in the stage-2 detector's training set


def extra_feats(X, R, num, fold_x, fold_r, K, ext=False, cls=False):
    """Per numeric column, against the reference without the row's fold: out of the reference range;
    distance to the nearest reference value in units of the median gap between reference values.
    Row: share out of range, mean and max of log1p(distance), share of off-grid values within half a gap."""
    n = len(X)
    if not num:
        return pd.DataFrame(index=X.index)
    oor = np.zeros((n, len(num)))
    ld = np.zeros((n, len(num)))
    exv = np.zeros((n, len(num)))
    for ci, c in enumerate(num):
        xv = X[c].to_numpy(dtype='float64')
        rv = R[c].to_numpy(dtype='float64')
        for j in range(K):
            sx = fold_x == j
            if not sx.any():
                continue
            u = np.unique(rv[fold_r != j])
            gap = np.median(np.diff(u)) if len(u) > 1 else 1.0
            gap = gap if gap > 0 else 1.0
            x = xv[sx]
            oor[sx, ci] = (x < u[0]) | (x > u[-1])
            exv[sx, ci] = (x == u[0]) | (x == u[-1])
            i = np.clip(np.searchsorted(u, x), 1, len(u) - 1) if len(u) > 1 else np.zeros(len(x), int)
            dist = np.minimum(np.abs(x - u[i - 1]), np.abs(u[i] - x)) if len(u) > 1 else np.abs(x - u[0])
            ld[sx, ci] = np.log1p(dist / gap)
    off = ld > 0
    near = (ld > 0) & (ld < np.log1p(0.5))
    out = pd.DataFrame({'e_oor_share': oor.mean(1), 'e_logd_mean': ld.mean(1), 'e_logd_max': ld.max(1),
                        'e_near_share': near.sum(1) / np.maximum(off.sum(1), 1)}, index=X.index)
    if ext:
        out['e_ext_share'] = exv.mean(1)
        out['e_ext_any'] = exv.max(1)
    if cls:
        card = np.array([R[c].nunique() for c in num])
        k_of = np.searchsorted(np.array(CLS_BINS), card, side='left')  # <=10 -> 0, 11-50 -> 1, ...
        sig = {'hit': (ld == 0).astype('float64'), 'oor': oor, 'ext': exv, 'ld': ld}
        for k in range(4):
            sel = k_of == k
            for s, M in sig.items():
                out[f'c{k}_{s}'] = M[:, sel].mean(1) if sel.any() else np.nan
    return out


def adv_oof(XR, XT, k, seed, n_est):
    """Out-of-fold p(T|x) for R rows and T rows (R = 0, T = 1, classes weighted to equal mass)."""
    rng = np.random.default_rng(seed)
    fr, ft = rng.integers(0, k, len(XR)), rng.integers(0, k, len(XT))
    sr, st = np.zeros(len(XR)), np.zeros(len(XT))
    for f in range(k):
        X = pd.concat([XR[fr != f], XT[ft != f]], ignore_index=True)
        y = np.r_[np.zeros((fr != f).sum()), np.ones((ft != f).sum())]
        w = np.where(y == 1, (y == 0).sum() / max((y == 1).sum(), 1), 1.0)
        m = lgb.LGBMClassifier(**params(n_est, seed + f)).fit(X, y, sample_weight=w)
        if (fr == f).any():
            sr[fr == f] = m.predict_proba(XR[fr == f])[:, 1]
        if (ft == f).any():
            st[ft == f] = m.predict_proba(XT[ft == f])[:, 1]
    return sr, st


def build(t, mode, seed, n_est):
    tagx = ('_ext' if OPT['ext'] else '') + ('_cls' if OPT['cls'] else '') + ('_cond' if OPT['cond'] else '') + ('2' if OPT['cond'] == 2 else '')
    path = os.path.join(C.CACHE, f'b2_{mode}_s{seed}{tagx}_{t}.parquet')
    if os.path.exists(path):
        return pd.read_parquet(path)
    tr, te, num, cat = C.load(t)
    real, syn = tr[tr.label == 'real'], tr[tr.label != 'real']
    if mode == 'cv':
        if len(syn) == 0:
            return None
        hold = np.random.default_rng(seed + C.tnum(t)).random(len(real)) < FRAC
        R = real[~hold]
        T = pd.concat([syn, real[hold]], ignore_index=True)
    else:
        R = real
        T = pd.concat([te.assign(label=np.nan), syn], ignore_index=True)
    fold_r = assign_folds(len(R), REF_K, seed + 1000)
    fold_t = assign_folds(len(T), REF_K, seed + 1002)
    parts = []
    for X, fx in ((R, fold_r), (T, fold_t)):
        f = row_feats(X, R, num, cat, FAMS, fx, fold_r, REF_K)
        f = pd.concat([f, extra_feats(X, R, num, fx, fold_r, REF_K, OPT['ext'], OPT['cls'])], axis=1)
        if OPT['cond']:
            from feats_cond import cond_feats
            f = pd.concat([f, cond_feats(X, R, num, cat, fx, fold_r, REF_K, seed, lo=OPT['cond'] == 2)], axis=1)
        if 'g_miss_n' in f:
            f['g_miss_frac'] = f['g_miss_n'] / max(len(num), 1)
        parts.append(f.reset_index(drop=True))
    FR, FT = parts
    cols = num + cat
    nocls = [c for c in FR.columns if c not in AGG_CLS and c not in AGG_COND + AGG_COND2]  # class aggregates feed stage 2 only, not adv
    XR = pd.concat([R[cols].reset_index(drop=True), FR[nocls]], axis=1)
    XT = pd.concat([T[cols].reset_index(drop=True), FT[nocls]], axis=1)
    FR['adv'], FT['adv'] = adv_oof(XR, XT, 5, seed, n_est)
    rows = []
    for role, X, F in (('R', R, FR), ('T', T, FT)):
        d = pd.DataFrame({'row_id': X.row_id.to_numpy(), 'table': t, 'role': role,
                          'label': X.label.to_numpy() if 'label' in X else np.nan})
        for a in agg():
            if a in F:
                ref = np.sort(FR[a].to_numpy())
                v = F[a].to_numpy()
                d[a] = v
                if np.isnan(ref).all():
                    d['p_' + a] = np.nan
                else:
                    d['p_' + a] = (np.searchsorted(ref, v, 'left') + np.searchsorted(ref, v, 'right')) / (2 * len(ref))
            else:
                d[a] = np.nan
                d['p_' + a] = np.nan
        rows.append(d)
    out = pd.concat(rows, ignore_index=True)
    out['t_n_num'], out['t_n_cat'], out['t_log_n'] = len(num), len(cat), np.log(len(R))
    out['t_hit_mean'] = FR['g_hit_share'].mean() if 'g_hit_share' in FR else np.nan
    out['t_mmax_mean'] = FR['m_max'].mean()
    out['t_dnn1_med'] = FR['d_nn1'].median()
    out['label'] = out['label'].astype(object)
    os.makedirs(C.CACHE, exist_ok=True)
    out.to_parquet(path, index=False)
    return out


def agg():
    return AGG_BASE + (AGG_EXT if OPT['ext'] else []) + (AGG_CLS if OPT['cls'] else []) + (AGG_COND if OPT['cond'] else []) + (AGG_COND2 if OPT['cond'] == 2 else []) + (AGG_WH if OPT['wh'] else []) + (AGG_SSL if OPT['ssl'] else []) + (AGG_SSL2 if OPT['ssl'] == 2 else []) + (AGG_SSL3 if OPT['ssl'] == 3 else []) + (AGG_CJ if OPT['cj'] else []) + (AGG_POOL if OPT['pool'] else []) + (AGG_SIDE if OPT['side'] else []) + (AGG_REP if OPT['rep'] else []) + (AGG_DQ if OPT['dq'] else []) + (AGG_LAT if OPT.get('lat') else []) + (AGG_TAIL if OPT.get('tail') else []) + (AGG_REL if OPT.get('rel') else []) + (AGG_SIB if OPT.get('sib') else []) + (AGG_RNN if OPT.get('rnn') else []) + (AGG_FP if OPT.get('fp') else []) + (AGG_SIBT if OPT.get('sibt') else []) + (AGG_REP2 if OPT.get('rep2') else []) + (AGG_REC if OPT.get('rec') else []) + (AGG_ICL if OPT.get('icl') else []) + (AGG_ZOO if OPT.get('zoo') else []) + (AGG_SPL if OPT.get('spl') else []) + (AGG_HEAP if OPT.get('heap') else []) + (AGG_GEN if OPT.get('gen') else []) + (AGG_GEN2 if OPT.get('gen2') else []) + (AGG_DAT if OPT['dat'] else []) + (AGG_PU if OPT.get('pu') == 2 else [])


def feat_cols(kind='all'):
    """all = raw aggregates + percentiles + table descriptors; nodesc = without descriptors;
    pct = percentiles among the table's real rows only (fully table-relative)."""
    if kind == 'all':
        return agg() + ['p_' + a for a in agg()] + DESC
    if kind == 'nodesc':
        return agg() + ['p_' + a for a in agg()]
    if kind == 'pct':  # attdrop=<prefix,prefix>: leave feature groups out of the naming model (IDEAS A60)
        drop = tuple(x for x in str(OPT.get('attdrop') or '').split(',') if x)
        return ['p_' + a for a in agg() if not (drop and a.startswith(drop))]
    if kind == 'pctw':  # normal scores of the percentiles, whitened per table against its real rows (IDEAS A59)
        return ['zw_' + a for a in agg()]
    if kind == 'pctb':  # percentiles and their whitened normal scores together
        return ['p_' + a for a in agg()] + ['zw_' + a for a in agg()]
    raise ValueError(kind)


OPT = dict(det='all', att='all', ext=False, cls=False, attm='lgb', detm='lgb', cond=False, wh=False, ssl=False, cj=False, pool=False, side=False, rep=False, dq=False, dat=False, lat=False, tail=False)  # command line: det=<kind> att=<kind> ext=0|1 cls=0|1


def det_train(D, seed, n_est):
    R = D[D.role == 'R'].sample(frac=1.0, random_state=seed).groupby('table').head(R_PER_TABLE)
    S = D[(D.role == 'T') & D.label.isin(C.GENS)]
    X = pd.concat([R, S], ignore_index=True)
    y = np.r_[np.zeros(len(R)), np.ones(len(S))]
    w = np.where(y == 1, len(R) / len(S), 1.0)
    if float(OPT.get('hardw', 1)) != 1:  # hard generators weighted up, total positive weight unchanged (IDEAS A80)
        h = np.r_[np.ones(len(R)), np.where(S.label.isin(['G1', 'G4', 'G5']).to_numpy(), float(OPT['hardw']), 1.0)]
        w = np.where(y == 1, w * h * (y == 1).sum() / h[y == 1].sum(), 1.0)
    Xf = X[feat_cols(OPT['det'])]
    if OPT['detm'].startswith('mc'):  # real + nine generators as ten classes, each class the same total weight (IDEAS A25)
        yc = np.r_[np.zeros(len(R), int), S.label.map({g: i + 1 for i, g in enumerate(C.GENS)}).to_numpy()]
        kinds = {'mc': ('lgb',), 'mclr': ('lr',), 'mcblend': ('lgb', 'lr'), 'mix': ('lgb', 'lr')}[OPT['detm']]
        ms = [_MC(k).fit(Xf, yc, seed, n_est) for k in kinds]
        if OPT['detm'] == 'mix':  # ten-class models + the two binary models, four ranks
            ms += [lgb.LGBMClassifier(**params(n_est, seed)).fit(Xf, y, sample_weight=w), _LRDet().fit(Xf, y, w)]
        return ('blend', *ms) if len(ms) > 1 else ms[0]
    if OPT['detm'] == 'lr':
        return _LRDet().fit(Xf, y, w)
    tree = lgb.LGBMClassifier(**params(n_est, seed)).fit(Xf, y, sample_weight=w)
    if OPT['detm'] == 'blend':
        return ('blend', tree, _LRDet().fit(Xf, y, w))
    if OPT['detm'] in ('blend_xgb', 'blend_rf', 'blend_xr'):  # user's question 12-19: XGBoost, random forest (IDEAS A61b)
        ms = [tree, _LRDet().fit(Xf, y, w)]
        if OPT['detm'] in ('blend_xgb', 'blend_xr'):
            ms.append(_SKDet('xgb', seed).fit(Xf, y, w))
        if OPT['detm'] in ('blend_rf', 'blend_xr'):
            ms.append(_SKDet('rf', seed).fit(Xf, y, w))
        return ('blend', *ms)
    if OPT['detm'] in ('blend_et', 'blend_nn', 'blend_cb', 'blend5'):  # more model kinds in the rank blend (IDEAS A61)
        ms = [tree, _LRDet().fit(Xf, y, w)]
        if OPT['detm'] in ('blend_et', 'blend5'):
            ms.append(_SKDet('et', seed).fit(Xf, y, w))
        if OPT['detm'] in ('blend_nn', 'blend5'):
            ms.append(_SKDet('nn', seed).fit(Xf, y, w))
        if OPT['detm'] in ('blend_cb', 'blend5'):
            ms.append(_SKDet('cb', seed).fit(Xf, y, w))
        return ('blend', *ms)
    if OPT['detm'] == 'blendz':  # LR half on normal scores (IDEAS A52)
        return ('blend', tree, _LRDet(z=True).fit(Xf, y, w))
    if OPT['detm'] == 'blend3':  # tree + both LR scalings
        return ('blend', tree, _LRDet().fit(Xf, y, w), _LRDet(z=True).fit(Xf, y, w))
    return tree


class _MC:
    """Ten-class model (0 = real, 1..9 = generators), balanced class weights; predict_proba[:, 1] = 1 - p(real)."""
    def __init__(self, kind):
        self.kind = kind

    def fit(self, X, yc, seed, n_est):
        cnt = np.bincount(yc); w = (len(yc) / (len(cnt) * np.maximum(cnt, 1)))[yc]
        if self.kind == 'lgb':
            self.m = lgb.LGBMClassifier(**dict(params(n_est, seed), objective='multiclass')).fit(X, yc, sample_weight=w)
        else:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
            self.med = X.median(); Z = X.fillna(self.med).fillna(0).to_numpy()
            self.sc = StandardScaler().fit(Z)
            self.m = LogisticRegression(C=0.1, max_iter=3000).fit(self.sc.transform(Z), yc, sample_weight=w)
        return self

    def predict_proba(self, X):
        if self.kind == 'lgb':
            P = self.m.predict_proba(X)
        else:
            P = self.m.predict_proba(self.sc.transform(X.fillna(self.med).fillna(0).to_numpy()))
        p0 = P[:, list(self.m.classes_).index(0)]
        return np.c_[p0, 1 - p0]


class _SKDet:
    """Other detector kinds for the rank blend (IDEAS A61): et = extremely randomized trees, nn = small MLP on
    standardized inputs (percentile columns as normal scores), cb = CatBoost. NaN -> training median."""
    def __init__(self, kind, seed):
        self.kind, self.seed = kind, seed

    def _x(self, X):
        X = X.fillna(self.med).fillna(0)
        if self.kind == 'nn':
            from scipy.stats import norm
            pc = [c for c in X.columns if c.startswith('p_')]
            X = X.copy(); X[pc] = norm.ppf(np.clip(X[pc].to_numpy(float), 0.002, 0.998))
            return self.sc.transform(X.to_numpy(float)) if hasattr(self, 'sc') else X.to_numpy(float)
        return X.to_numpy(float)

    def fit(self, X, y, w):
        self.med = X.median()
        if self.kind == 'et':
            from sklearn.ensemble import ExtraTreesClassifier
            self.m = ExtraTreesClassifier(n_estimators=400, min_samples_leaf=5, max_features=0.3, n_jobs=4, random_state=self.seed).fit(self._x(X), y, sample_weight=w)
        elif self.kind == 'xgb':
            import xgboost as xgb
            self.m = xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, n_jobs=4, random_state=self.seed, verbosity=0).fit(self._x(X), y, sample_weight=w)
        elif self.kind == 'rf':
            from sklearn.ensemble import RandomForestClassifier
            self.m = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features=0.3, n_jobs=4, random_state=self.seed).fit(self._x(X), y, sample_weight=w)
        elif self.kind == 'cb':
            from catboost import CatBoostClassifier
            self.m = CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, verbose=0, random_seed=self.seed, thread_count=4).fit(self._x(X), y, sample_weight=w)
        else:
            from sklearn.neural_network import MLPClassifier
            from sklearn.preprocessing import StandardScaler
            Z = self._x(X); self.sc = StandardScaler().fit(Z); Z = self.sc.transform(Z)
            idx = np.random.default_rng(self.seed).choice(len(y), len(y), p=w / w.sum())  # class balance by resampling
            self.m = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=60, early_stopping=True, random_state=self.seed).fit(Z[idx], y[idx])
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self._x(X))


class _LRDet:
    """Logistic regression detector: NaN -> training median, standardized, class-weighted (IDEAS A18).
    z=True: percentile columns (p_*) -> normal scores, clipped at 0.002 / 0.998 (IDEAS A52)."""
    def __init__(self, z=False):
        self.z = z

    def _x(self, X):
        X = X.fillna(self.med).fillna(0)
        if self.z:
            from scipy.stats import norm
            pc = [c for c in X.columns if c.startswith('p_')]
            X = X.copy(); X[pc] = norm.ppf(np.clip(X[pc].to_numpy(float), 0.002, 0.998))
        return X.to_numpy()

    def fit(self, X, y, w):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        self.med = X.median()
        Z = self._x(X)
        self.sc = StandardScaler().fit(Z)
        self.m = LogisticRegression(C=0.1, max_iter=3000).fit(self.sc.transform(Z), y, sample_weight=w)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self.sc.transform(self._x(X)))


class _LRBag:
    """Mean probability of normal-score LRs, each fitted on a resample (with replacement, inside each generator)
    of the labeled (table, generator) pairs (IDEAS A54)."""
    N = 20

    def __init__(self, C=0.1):
        self.C = C

    def fit(self, X, y, tab, seed):
        rng = np.random.default_rng(seed); self.classes_ = np.unique(y); self.ms = []
        key = pd.Series(tab).astype(str) + '|' + pd.Series(y).astype(str)
        idx = {k: np.flatnonzero(key.to_numpy() == k) for k in key.unique()}
        by_g = {g: [k for k in idx if k.endswith('|' + str(g))] for g in self.classes_}
        for _ in range(self.N):
            rows = np.concatenate([idx[k] for g in self.classes_ for k in rng.choice(by_g[g], len(by_g[g]))])
            self.ms.append((_LR(z=True) if self.C == 0.1 else _LR(z=True, C=self.C)).fit(X.iloc[rows], y[rows]))
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.ms], axis=0)


class _AttBlend2:
    """Mean of the probabilities of the LR on percentiles and the LR on normal scores (IDEAS A51)."""
    def fit(self, X, y):
        self.a = _LR().fit(X, y); self.b = _LR(z=True).fit(X, y); self.classes_ = self.a.classes_
        return self

    def predict_proba(self, X):
        return (self.a.predict_proba(X) + self.b.predict_proba(X)) / 2


class _AttBlend:
    """Mean of the class probabilities of the multinomial LR and a small regularized LightGBM (IDEAS A49)."""
    def fit(self, X, y, seed, n_est):
        p = dict(params(n_est, seed), objective='multiclass', num_class=9, n_estimators=150, num_leaves=7, min_child_samples=40, colsample_bytree=0.5)
        self.a = _LR().fit(X, y); self.b = lgb.LGBMClassifier(**p).fit(X, y); self.classes_ = self.a.classes_
        return self

    def predict_proba(self, X):
        P = np.zeros((len(X), 9)); Q = np.zeros((len(X), 9))
        P[:, self.a.classes_.astype(int)] = self.a.predict_proba(X); Q[:, self.b.classes_.astype(int)] = self.b.predict_proba(X)
        return ((P + Q) / 2)[:, self.classes_.astype(int)]


class _LR:
    """Multinomial logistic regression on standardized features, NaN -> 0.5 (percentile scale)."""
    def __init__(self, z=False, C=0.1, sq=False):
        self.sq = sq
        self.z, self.C = z, C  # z: percentiles -> normal scores, so the tails count for more (IDEAS A51)

    def _x(self, X):
        pc = [c.startswith('p_') for c in X.columns]
        if not all(pc):  # raw aggregates next to percentiles (att=nodesc, IDEAS A56): median fill, z on p_ only
            if not hasattr(self, 'med'):
                self.med = X.median()
            X = X.fillna(self.med).fillna(0).to_numpy(float)
        else:
            X = X.fillna(0.5).to_numpy()
        if self.z:
            from scipy.stats import norm
            pc = np.array(pc); X = X.copy(); X[:, pc] = norm.ppf(np.clip(X[:, pc], 0.002, 0.998))
            if getattr(self, 'sq', False):  # squared normal scores: extreme in either direction (IDEAS A57)
                X = np.c_[X, X[:, pc] ** 2]
        return X

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        X = self._x(X)
        self.sc = StandardScaler().fit(X)
        self.m = LogisticRegression(C=self.C, max_iter=2000).fit(self.sc.transform(X), y)
        self.classes_ = self.m.classes_
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self.sc.transform(self._x(X)))


class _LRSub:
    """Two sub-classes per generator (IDEAS A96): the generator's training tables split by 2-means on the table centroids
    of the normal scores; 18-class LR; a generator's probability is the sum over its sub-classes."""
    def fit(self, X, y, tables, seed):
        from sklearn.cluster import KMeans
        self.b = _LR(z=True); Z = self.b._x(X); y2 = y * 2
        for g in np.unique(y):
            m = y == g; tb = pd.unique(tables[m])
            if len(tb) < 4: continue
            cen = np.array([Z[m & (tables == t)].mean(0) for t in tb]); k = KMeans(2, n_init=10, random_state=seed).fit_predict(cen)
            if min(k.sum(), len(k) - k.sum()) < 2: continue  # a lone table is no class
            y2[m] += pd.Series(tables[m]).map(dict(zip(tb, k))).to_numpy()
        self.b.fit(X, y2); self.classes_ = np.unique(y); return self

    def predict_proba(self, X):
        P = self.b.predict_proba(X); g = self.b.classes_ // 2
        return np.column_stack([P[:, g == c].sum(1) for c in self.classes_])


def attr_train(D, seed, n_est):
    S = D[(D.role == 'T') & D.label.isin(C.GENS)]
    y = S.label.map({g: i for i, g in enumerate(C.GENS)}).to_numpy()
    X = S[feat_cols(OPT['att'])]
    if OPT['attm'] == 'lr':
        return _LR().fit(X, y)
    if OPT['attm'] == 'lrz':
        return _LR(z=True).fit(X, y)
    if OPT['attm'] == 'lrzq':
        return _LR(z=True, sq=True).fit(X, y)
    if OPT['attm'] in ('lrz03', 'lrz3'):  # penalty strength of the normal-score LR (IDEAS A53)
        return _LR(z=True, C=0.03 if OPT['attm'] == 'lrz03' else 0.3).fit(X, y)
    if OPT['attm'] == 'lrzbag':  # mean over resamples of the (table, generator) pairs (IDEAS A54)
        return _LRBag().fit(X, y, S.table.to_numpy(), seed)
    if OPT['attm'] == 'lrzstk':  # stack of banked items: resampled tables + C=0.03 (IDEAS A66; run with tail=1)
        return _LRBag(C=0.03).fit(X, y, S.table.to_numpy(), seed)
    if OPT['attm'] == 'lrzsub':  # two sub-classes per generator (IDEAS A96)
        return _LRSub().fit(X, y, S.table.to_numpy(), seed)
    if OPT['attm'] == 'lrzb':  # mean of the two input scalings
        return _AttBlend2().fit(X, y)
    if OPT['attm'] == 'lrreg':  # mean of LR and small regularized LightGBM probabilities (IDEAS A49)
        return _AttBlend().fit(X, y, seed, n_est)
    p = dict(params(n_est, seed), objective='multiclass', num_class=9)
    if OPT['attm'] == 'reg':
        p.update(n_estimators=150, num_leaves=7, min_child_samples=40, colsample_bytree=0.5)
    return lgb.LGBMClassifier(**p).fit(X, y)


def predict(D, det, att):
    Xd = D[feat_cols(OPT['det'])]
    if isinstance(det, tuple):  # blend: mean of within-table percentile ranks of the tree and the LR scores
        tab = D.table.to_numpy()
        r = [pd.Series(m.predict_proba(Xd)[:, 1]).groupby(tab).rank(pct=True).to_numpy() for m in det[1:]]
        syn = np.mean(r, axis=0)
    else:
        syn = det.predict_proba(Xd)[:, 1]
    out = pd.DataFrame({'row_id': D.row_id.to_numpy(), 'synthetic': syn})
    P = att.predict_proba(D[feat_cols(OPT['att'])])
    full = np.zeros((len(D), 9))
    full[:, att.classes_.astype(int)] = P
    for i, g in enumerate(C.GENS):
        out[g] = full[:, i]
    return out


def add_whitened(D, shrink=0.2):
    """zw_<a>: normal scores of p_<a> (clip 0.002 / 0.998, missing = 0), ZCA-whitened inside each table with the
    covariance of the table's real rows (shrunk to its diagonal), so that real rows have identity covariance in
    every table and a generator's offset is measured in the same units everywhere (IDEAS A59)."""
    from scipy.stats import norm
    cols = ['p_' + a for a in agg()]; out = np.zeros((len(D), len(cols))); pos = {}
    tab = D.table.to_numpy(); role = D.role.to_numpy()
    for t in pd.unique(tab):
        m = tab == t
        Z = norm.ppf(np.clip(D.loc[m, cols].fillna(0.5).to_numpy(float), 0.002, 0.998))
        R = Z[role[m] == 'R']
        S = np.cov(R, rowvar=False) if len(R) > 2 else np.eye(len(cols))
        S = np.nan_to_num(S); d = np.clip(np.diag(S), 1e-6, None)
        S = (1 - shrink) * S + shrink * np.diag(d)
        w, V = np.linalg.eigh(S); w = np.clip(w, 1e-6, None)
        out[m] = (Z - R.mean(0)) @ (V / np.sqrt(w)) @ V.T if len(R) > 2 else Z
    return pd.concat([D.reset_index(drop=True), pd.DataFrame(out, columns=['zw_' + a for a in agg()])], axis=1)


def load_all(mode, seed, n_est, tables=None):
    frames = []
    for t in tables or C.TABLES + [f'{t}v{k}' for k in range(1, int(OPT.get('virt') or 0) + 1) for t in C.TABLES]:  # virt=<V>: virtual tables (IDEAS A95)
        t0 = time.time()
        d = build(t, mode, seed, n_est)
        if d is not None:
            frames.append(d)
            print(f'{t} rows={len(d)} ({time.time() - t0:.0f}s)', flush=True)
    D = pd.concat(frames, ignore_index=True)
    # a stage-1 table built while an add-on option was on carries that add-on's names as empty columns: drop them, the add-on brings its own
    addon_cols = AGG_WH + AGG_SSL + AGG_SSL2 + AGG_SSL3 + AGG_CJ + AGG_POOL + AGG_SIDE + AGG_REP + AGG_DQ + AGG_DAT + AGG_LAT + AGG_TAIL + AGG_REL + AGG_SIB + AGG_RNN + AGG_FP + AGG_REC + AGG_REP2 + AGG_PU + AGG_SIBT + AGG_ICL + AGG_ZOO + AGG_SPL + AGG_HEAP + AGG_GEN + AGG_GEN2
    D = D.drop(columns=[c for a in addon_cols for c in (a, 'p_' + a) if c in D.columns])
    if OPT['wh']:
        from feats_wh import attach
        D = attach(D, mode, seed)
    if OPT['ssl']:
        from feats_ssl import attach as attach_ssl
        D = attach_ssl(D, mode, seed)
        if OPT['ssl'] in (2, 3):
            D = attach_ssl(D, mode, seed, v=OPT['ssl'])
    if OPT['cj']:
        from feats_cj import attach as attach_cj
        D = attach_cj(D, mode, seed)
    if OPT['pool']:
        from feats_pool import attach as attach_pool
        D = attach_pool(D, mode, seed)
    if OPT['side']:
        from feats_side import attach as attach_side
        D = attach_side(D, mode, seed)
    if OPT['rep']:
        from feats_rep import attach as attach_rep
        D = attach_rep(D, mode, seed)
    if OPT['dq']:
        from feats_dq import attach as attach_dq
        D = attach_dq(D, mode, seed)
    if OPT['lat']:
        from feats_lat import attach as attach_lat
        D = attach_lat(D, mode, seed)
    if OPT['tail']:
        from feats_tail import attach as attach_tail
        D = attach_tail(D, mode, seed)
    if OPT.get('rnn'):
        from feats_rnn import attach as attach_rnn
        D = attach_rnn(D, mode, seed)
    if OPT.get('rec'):
        from feats_rec import attach as attach_rec
        D = attach_rec(D, mode, seed)
    if OPT.get('rep2'):
        from feats_rep2 import attach as attach_rep2
        D = attach_rep2(D, mode, seed)
    if OPT.get('sibt'):
        from feats_sibt import attach as attach_sibt
        D = attach_sibt(D, mode, seed)
    if OPT.get('fp'):
        from feats_fp import attach as attach_fp
        D = attach_fp(D, mode, seed)
    if OPT.get('sib'):
        from feats_sib import attach as attach_sib
        D = attach_sib(D, mode, seed)
    for _o, _m in (('zoo', 'feats_zoo'), ('spl', 'feats_split'), ('heap', 'feats_heap'), ('gen', 'feats_gen'), ('gen2', 'feats_gen2')):  # IDEAS A120, A121, A124, A125, A131
        if OPT.get(_o): D = __import__(_m).attach(D, mode, seed)
    if OPT.get('icl'):
        from feats_icl import attach as attach_icl
        D = attach_icl(D, mode, seed)
    if OPT.get('rel'):
        from feats_rel import attach as attach_rel
        D = attach_rel(D, mode, seed)
    if OPT['dat']:
        from feats_datum import attach as attach_dat
        D = attach_dat(D, mode, seed)
    if OPT.get('pu'):  # last: the PU model reads every other row feature
        from feats_pu import attach as attach_pu
        OPT['pu'] = 1; D = attach_pu(D, mode, seed, agg()); OPT['pu'] = 2
    if OPT['att'] in ('pctw', 'pctb'):
        D = add_whitened(D)
    return D


def run_cv(seed, n_est, tag):
    D = load_all('cv', seed, n_est)
    preds, truths = [], []
    for t in sorted(D.table.unique()):
        tr_, te_ = D[D.table != t], D[(D.table == t) & (D.role == 'T')]
        preds.append(predict(te_, det_train(tr_, seed, n_est), attr_train(tr_, seed, n_est)))
        truths.append(te_[['row_id', 'table', 'label']])
    pred, truth = pd.concat(preds, ignore_index=True), pd.concat(truths, ignore_index=True)
    final, per = C.score(truth, pred, single_gen='half')
    per.to_csv(os.path.join(C.CACHE, f'cv_{tag}_pairs.csv'), index=False)
    truth.merge(pred, on='row_id').to_csv(os.path.join(C.CACHE, f'cv_{tag}_rows.csv'), index=False)
    m = truth.merge(pred, on='row_id')
    s = m[m.label.isin(C.GENS)]
    pooled = {g: roc_auc_score(s.label == g, s[g]) for g in C.GENS}
    multi = per[per.attr.notna()]
    print(f'[{tag}] LTO det_mean={per.det.mean():.5f} score(half)={final:.5f} '
          f'pooled_attr_mean={np.mean(list(pooled.values())):.4f} '
          f'in-table attr ({len(multi)} pairs)={multi.attr.mean():.4f} acc={np.mean(s[C.GENS].to_numpy().argmax(1) == s.label.map({g: i for i, g in enumerate(C.GENS)}).to_numpy()):.3f}')
    print(per.groupby('gen').det.mean().round(4).to_frame('det').T.to_string())
    print(pd.Series(pooled).round(4).to_frame('pooled_attr').T.to_string())


def run_test(seed, n_est, name):
    D = load_all('test', seed, n_est)
    det, att = det_train(D, seed, n_est), attr_train(D, seed, n_est)
    te_ = D[(D.role == 'T') & D.label.isna()]
    path, sha = C.write_submission(predict(te_, det, att), name)
    print(f'wrote {path}\nsha256 {sha}')


if __name__ == '__main__':
    mode = sys.argv[1]
    kw = dict(a.split('=', 1) for a in sys.argv[2:])
    seed, n_est = int(kw.get('seed', 0)), int(kw.get('n_est', 300))
    OPT.update(det=kw.get('det', 'all'), att=kw.get('att', 'all'), ext=kw.get('ext', '0') == '1',
               cls=kw.get('cls', '0') == '1', attm=kw.get('attm', 'lgb'), detm=kw.get('detm', 'lgb'), cond=int(kw.get('cond', '0')), wh=kw.get('wh', '0') == '1', ssl=int(kw.get('ssl', '0')), cj=kw.get('cj', '0') == '1', pool=kw.get('pool', '0') == '1', side=kw.get('side', '0') == '1', rep=kw.get('rep', '0') == '1', dq=kw.get('dq', '0') == '1', lat=kw.get('lat', '0') == '1', tail=kw.get('tail', '0') == '1', attdrop=kw.get('attdrop', ''), dat=kw.get('dat', '0') == '1')
    OPT['hardw'] = float(kw.get('hardw', '1'))
    OPT['rel'] = kw.get('rel', '0') == '1'
    OPT['sib'] = kw.get('sib', '0') == '1'
    OPT['rnn'] = kw.get('rnn', '0') == '1'
    OPT['icl'] = kw.get('icl', '0') == '1'
    OPT['zoo'], OPT['spl'], OPT['heap'], OPT['gen'], OPT['gen2'] = (kw.get(k, '0') == '1' for k in ('zoo', 'spl', 'heap', 'gen', 'gen2'))
    OPT['fp'] = kw.get('fp', '0') == '1'
    OPT['rec'] = kw.get('rec', '0') == '1'
    OPT['sibt'] = kw.get('sibt', '0') == '1'
    OPT['rep2'] = kw.get('rep2', '0') == '1'
    OPT['virt'] = int(kw.get('virt', '0'))
    OPT['pu'] = int(kw.get('pu', '0'))
    if mode == 'cv':
        run_cv(seed, n_est, kw.get('tag', 'b2'))
    elif mode == 'test':
        run_test(seed, n_est, kw.get('name', 'b2'))
    else:
        raise SystemExit(__doc__)
