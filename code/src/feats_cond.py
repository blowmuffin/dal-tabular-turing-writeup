"""Row features about fit: (1) how well each value is predicted from the other columns of its row by a model
fitted on real reference rows (broken dependence between columns), (2) how deep in the tails each numeric
value sits in the real distribution of its column. Symmetric folds as in feats.py: a row in fold j is
described by models and quantiles that never saw reference fold j, and its residual is ranked among the
residuals of the reference rows of fold j (which are out of sample for that model)."""
import numpy as np, pandas as pd, lightgbm as lgb

COND_COLS = ['c_res_mean', 'c_res_max', 'c_res_hi', 'c_nll_mean', 'c_nll_max', 'c_depth_mean', 'c_out5', 'c_in50']
TOPK = 8


def _pct(ref, v):
    ref = np.sort(ref)
    return (np.searchsorted(ref, v, 'left') + np.searchsorted(ref, v, 'right')) / (2 * max(len(ref), 1))


def cond_feats(X, R, num, cat, fold_x, fold_r, K, seed=0, n_est=60, lo=False, cells=False):  # cells: also return the percentile of every cell's residual (rows x columns)
    n = len(X); cols = num + cat
    qn = np.full((n, len(num)), np.nan); qc = np.full((n, len(cat)), np.nan); dep = np.full((n, len(num)), np.nan)
    Xc, Rc = X[cols].reset_index(drop=True), R[cols].reset_index(drop=True)
    codes = {}
    for c in cat:
        top = Rc[c].astype(str).value_counts().index[:TOPK]
        mp = {v: i for i, v in enumerate(top)}
        codes[c] = (Rc[c].astype(str).map(mp).fillna(len(top)).astype(int).to_numpy(),
                    Xc[c].astype(str).map(mp).fillna(len(top)).astype(int).to_numpy())
    p = dict(n_estimators=n_est, learning_rate=0.1, num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.8, verbose=-1, n_jobs=4, random_state=seed)
    for j in range(K):
        sx = np.where(fold_x == j)[0]
        if len(sx) == 0:
            continue
        tr_, ho = np.where(fold_r != j)[0], np.where(fold_r == j)[0]
        for ci, c in enumerate(num):
            oth = [k for k in cols if k != c]
            rv = Rc[c].to_numpy(float); xv = Xc[c].to_numpy(float)
            s = np.sort(rv[tr_]); u = (np.searchsorted(s, xv[sx], 'left') + np.searchsorted(s, xv[sx], 'right')) / (2 * len(s))
            dep[sx, ci] = np.abs(2 * u - 1)
            if len(oth) == 0 or len(ho) == 0:
                continue
            m = lgb.LGBMRegressor(**p).fit(Rc.iloc[tr_][oth], rv[tr_])
            qn[sx, ci] = _pct(np.abs(m.predict(Rc.iloc[ho][oth]) - rv[ho]), np.abs(m.predict(Xc.iloc[sx][oth]) - xv[sx]))
        for ci, c in enumerate(cat):
            oth = [k for k in cols if k != c]
            yr, yx = codes[c]
            if len(oth) == 0 or len(ho) == 0 or len(np.unique(yr[tr_])) < 2:
                continue
            m = lgb.LGBMClassifier(**p).fit(Rc.iloc[tr_][oth], yr[tr_])
            cl = {v: i for i, v in enumerate(m.classes_)}
            def nll(F, y):
                P = m.predict_proba(F)
                idx = np.array([cl.get(v, -1) for v in y])
                pr = np.where(idx >= 0, P[np.arange(len(y)), np.maximum(idx, 0)], 1e-6)
                return -np.log(np.clip(pr, 1e-6, 1))
            qc[sx, ci] = _pct(nll(Rc.iloc[ho][oth], yr[ho]), nll(Xc.iloc[sx][oth], yx[sx]))
    out = pd.DataFrame(index=X.index)
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out['c_res_mean'] = np.nanmean(qn, 1) if len(num) else np.nan
            out['c_res_max'] = np.nanmax(qn, 1) if len(num) else np.nan
            out['c_res_hi'] = np.nanmean(qn > 0.9, 1) if len(num) else np.nan
            out['c_nll_mean'] = np.nanmean(qc, 1) if len(cat) else np.nan
            out['c_nll_max'] = np.nanmax(qc, 1) if len(cat) else np.nan
            out['c_depth_mean'] = np.nanmean(dep, 1) if len(num) else np.nan
            out['c_out5'] = np.nanmean(dep > 0.95, 1) if len(num) else np.nan
            out['c_in50'] = np.nanmean(dep < 0.5, 1) if len(num) else np.nan
            if lo:  # rows that fit too well (IDEAS A27)
                out['c_res_lo'] = np.nanmean(qn < 0.1, 1) if len(num) else np.nan
                out['c_res_lo25'] = np.nanmean(qn < 0.25, 1) if len(num) else np.nan
                out['c_res_med'] = np.nanmedian(qn, 1) if len(num) else np.nan
                out['c_nll_lo'] = np.nanmean(qc < 0.25, 1) if len(cat) else np.nan
    return (out, np.column_stack([qn, qc])) if cells else out
