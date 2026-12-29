"""Cross-table naming model trained on the test rows of the other tables (IDEAS A199, A201). The members of the file (TabICLv2 on our copies, inside each table) give every test row a posterior; the rows that are surely one generator (P >= 0.7 after the table's EM shares) join the
2,000 labeled rows as training rows of one linear 9-class model on table-relative features, so it sees about 200 table-generator pairs instead of 40. The tables of the scored rows are left out of its training altogether (labeled and test rows). No test row is labeled by hand; the host
allows pseudo-labels and the use of all tables together (docs/host_answers.md). Features: the 35 normal scores of the naming model (src/dann_dump.py, seed 0) and 29 columns of the in-table inputs (4 digit columns, 25 of feats_more) as percentiles among the table's real reference rows.
Run: <python> -P src/cross_name.py base=<csv> name=<out> arm=<members as in gen2_post.py> seeds=0,1,2,3 inputs=<folder with icl_gin2_test_s0_*, inputs of arm V> [check=<parquet of the tested predictions of the labeled rows>]
-> base with the G columns replaced by the model's probabilities; src/gen2_post.py reads it as its base (exponent a=0.2). `synthetic` is not touched."""
import os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings('ignore')
import common as C, gen2_post as GP
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
PMIN, CAP, REG, K = .7, 50, .02, 8


def percentiles(q, r):
    """29 columns of one table's in-table inputs as percentiles among its real reference rows, mean over the two sides; r = number of raw columns at the end"""
    F = []
    for k in (0, 1):
        ref, x = q[f'rx{k}'][q[f'ry{k}'] == 0], q[f'rt{k}']; j = np.r_[np.arange(-r - 33, -r - 29), np.arange(-r - 25, -r)]; f = np.full((len(x), len(j)), np.nan)
        for a, c in enumerate(j):
            v = np.sort(ref[:, c][np.isfinite(ref[:, c])]); u = x[:, c]
            if len(v): f[:, a] = np.where(np.isfinite(u), (np.searchsorted(v, u, 'left') + np.searchsorted(v, u, 'right')) / 2 / len(v), np.nan)
        F.append(f)
    return pd.DataFrame(np.nanmean(np.stack(F), 0), index=q['tid'].astype(str))


def rows(arm, seeds, inputs):
    """features, class (0-8, -1 = not a training row), table, row id, labeled? of all labeled and test rows"""
    z = np.load(os.path.join(C.CACHE, 'dann_mat_s0.npz')); M = pd.DataFrame(z['Z']).assign(table=z['table'], label=z['label'], row_id=z['row_id']); O = []
    for t, m in M.groupby('table'):
        num, cat = C.load(t)[2:4]; F = percentiles(np.load(os.path.join(inputs, f'icl_gin2_test_s0_{t}.npz')), len(num) + len(cat)); P, ids = GP.table(t, seeds, arm=arm); P = pd.DataFrame(P, index=ids); assert m.row_id.isin(F.index).all() and m.row_id.isin(P.index).all(), t
        p = P.loc[m.row_id].to_numpy(); lab = m.label.isin(C.GENS).to_numpy(); p = p / GP.PRI * GP.shares(np.clip(p[(m.label == '').to_numpy()], 1e-6, 1)); p = p / p.sum(1, keepdims=True); c = p.argmax(1)
        y = np.where(lab, m.label.map({g: i + 1 for i, g in enumerate(C.GENS)}).fillna(0).astype(int), np.where((c > 0) & (p.max(1) >= PMIN), c, 0)) - 1; O.append((np.column_stack([m[list(range(35))].to_numpy(), F.loc[m.row_id].to_numpy()]).astype(np.float32), y, np.full(len(m), t), m.row_id.to_numpy(), lab))
    return [np.concatenate(x) for x in zip(*O)]


def fit(X, Y, T):
    """linear model; every table-generator pair weighs as much as its rows, at most CAP, every generator the same in total. Solved to convergence on one thread: sums on several threads round differently (1e-5 in the file, up to 0.005 at sklearn's default tolerance), so the file would depend on OMP_NUM_THREADS"""
    n = pd.DataFrame(dict(t=T, y=Y)).groupby(['t', 'y']).y.transform('size').to_numpy(); w = np.minimum(n, CAP) / n; w = w / pd.Series(w).groupby(Y).transform('sum').to_numpy() * len(Y) / 9
    with threadpool_limits(1): return make_pipeline(StandardScaler(), LogisticRegression(C=REG, max_iter=5000, tol=1e-8)).fit(X, Y, logisticregression__sample_weight=w)


def one(f, x):
    with threadpool_limits(1): return f(x)


if __name__ == '__main__':
    kw = dict(a.split('=', 1) for a in sys.argv[1:]); X, Y, T, I, lab = rows(kw['arm'], [int(s) for s in kw['seeds'].split(',')], kw['inputs']); X = np.nan_to_num(X.astype(float), nan=.5); P = np.full((len(X), 9), np.nan)
    with_l = np.array(sorted(set(T[lab]))); fold = {t: i % K for i, t in enumerate(np.random.default_rng(199).permutation(with_l))}; parts = [[t for t in with_l if fold[t] == f] for f in range(K)] + [[t] for t in sorted(set(T) - set(with_l))]  # tables without labels: one model each
    for out in parts: o = np.isin(T, out); tr = ~o & (Y >= 0); m = fit(X[tr], Y[tr], T[tr]); P[o] = one(m.predict_proba, X[o])
    assert np.isfinite(P).all(); k = (Y >= 0) & ~lab; print('training rows', int((Y >= 0).sum()), 'of them test rows', int(k.sum()), 'in', pd.DataFrame(dict(t=T[k], y=Y[k])).groupby(['t', 'y']).size().ge(5).sum(), 'pairs of 5 rows or more;', len(parts), 'models')
    if 'check' in kw: c = pd.read_parquet(kw['check']); d = pd.DataFrame(P[lab], columns=C.GENS, index=T[lab] + '_' + pd.Index(I[lab]).astype(str)).loc[c.index]; print('labeled rows against the tested predictions: largest difference %.2e' % np.abs(d.to_numpy() - c.to_numpy()).max(), 'lowest rank correlation of a column %.6f' % min(d[g].corr(c[g], method='spearman') for g in C.GENS))
    ids = C.test_ids().reset_index(drop=True); sub = pd.read_csv(os.path.join(C.SUBS, kw['base']), dtype={'row_id': str}); assert (sub.row_id == ids.row_id.astype(str)).all(); q = pd.DataFrame(P[~lab], index=I[~lab]); assert q.index.is_unique and len(q) == len(ids); sub[C.GENS] = np.round(q.loc[sub.row_id].to_numpy(), 6); print(kw['name'], C.write_submission(sub, kw['name']))
