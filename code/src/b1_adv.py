"""B1: detection by adversarial validation, one table at a time. Attribution left flat (G1..G9 = 1/9).

Idea: test = real rows (same distribution as the train real rows) + synthetic rows. A classifier
"train-real (0) vs test (1)" estimates p(test|x), which is monotone in p_syn(x)/p_real(x), so it ranks
the test rows of a table by how synthetic they look. The labeled synthetic rows of the table join the
positives. Every test row is scored by a model that did not see it (k folds over test and train-real rows).

Modes
  cv    pseudo-test from the training data, on the tables that have labeled synthetic rows:
        pseudo-test = all labeled synthetic rows + a share of the real rows, pseudo-train = the other real rows.
        Prints the local metric (G columns flat, so attribution = 0.5 where defined).
  test  scores the real test files and writes subs/<name>.csv.

Usage: .venv/Scripts/python.exe -P src/b1_adv.py cv [k=5] [seed=0] [frac=0.4] [n_est=300] [feats=] [tag=b1]
       .venv/Scripts/python.exe -P src/b1_adv.py test [k=5] [seed=0] [n_est=300] [feats=] [name=b1_adv]
feats = row-level feature families of src/feats.py joined with '+' (grid, match, dist), computed against the
real rows the detector uses as class 0 (leave-self-out for those rows); absent = raw features only (B1).
"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from feats import assign_folds, row_feats  # noqa: E402

REF_K = 5  # reference folds of the row-level features (src/feats.py)


def params(n_est, seed):
    return dict(n_estimators=n_est, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                random_state=seed, verbose=-1, n_jobs=4)


def detect(Xr, Xt, Xs, k, seed, n_est):
    """OOF p(test|x) for the rows of Xt. Xr: real rows (label 0); Xt: rows to score (label 1);
    Xs: extra known positives (labeled synthetic), always in training. Classes weighted to equal mass."""
    rng = np.random.default_rng(seed)
    fr = rng.integers(0, k, len(Xr))
    ft = rng.integers(0, k, len(Xt))
    out = np.zeros(len(Xt))
    for f in range(k):
        parts = [Xr[fr != f], Xt[ft != f]] + ([Xs] if Xs is not None and len(Xs) else [])
        X = pd.concat(parts, ignore_index=True)
        y = np.r_[np.zeros((fr != f).sum()), np.ones(len(X) - (fr != f).sum())]
        w = np.where(y == 1, (y == 0).sum() / max((y == 1).sum(), 1), 1.0)
        m = lgb.LGBMClassifier(**params(n_est, seed + f))
        m.fit(X, y, sample_weight=w)
        if (ft == f).any():
            out[ft == f] = m.predict_proba(Xt[ft == f])[:, 1]
    return out


def with_feats(R, Xs, num, cat, fams, seed):
    """Raw features plus row-level features against R. Xs: list of frames; the first must be R itself.
    Every row gets a reference fold; its reference is R without that fold (symmetric for real rows)."""
    cols = num + cat
    if not fams:
        return [x[cols] for x in Xs]
    fold_r = assign_folds(len(R), REF_K, seed + 1000)
    out = []
    for i, x in enumerate(Xs):
        fx = fold_r if i == 0 else assign_folds(len(x), REF_K, seed + 1001 + i)
        f = row_feats(x, R, num, cat, fams, fx, fold_r, REF_K)
        out.append(pd.concat([x[cols].reset_index(drop=True), f.reset_index(drop=True)], axis=1))
    return out


def flat_g(n):
    return pd.DataFrame(np.full((n, 9), 1 / 9), columns=C.GENS)


def run_cv(k, seed, frac, n_est, tag, fams=()):
    truths, preds = [], []
    t0 = time.time()
    for t in C.TABLES:
        tr, _, num, cat = C.load(t)
        feats = num + cat
        if (tr.label != 'real').sum() == 0:
            continue
        rng = np.random.default_rng(seed + C.tnum(t))
        real = tr[tr.label == 'real']
        hold = rng.random(len(real)) < frac
        ptest = pd.concat([tr[tr.label != 'real'], real[hold]], ignore_index=True)
        XR, XP = with_feats(real[~hold], [real[~hold], ptest], num, cat, fams, seed)
        s = detect(XR, XP, None, k, seed, n_est)
        truths.append(ptest[['row_id', 'label']].assign(table=t))
        preds.append(pd.concat([ptest[['row_id']].reset_index(drop=True),
                                pd.Series(s, name='synthetic'), flat_g(len(ptest))], axis=1))
    truth = pd.concat(truths, ignore_index=True)
    pred = pd.concat(preds, ignore_index=True)
    final, per = C.score(truth, pred, single_gen='half')
    os.makedirs(C.CACHE, exist_ok=True)
    per.to_csv(os.path.join(C.CACHE, f'cv_{tag}_pairs.csv'), index=False)
    truth.merge(pred, on='row_id').to_csv(os.path.join(C.CACHE, f'cv_{tag}_rows.csv'), index=False)
    print(f'[{tag}] pairs={len(per)} det_mean={per.det.mean():.5f} det_min={per.det.min():.4f} '
          f'score(half)={final:.5f}  ({time.time() - t0:.0f}s)')
    print(per.groupby('gen').det.agg(['mean', 'count']).round(4).T.to_string())


def run_test(k, seed, n_est, name, fams=()):
    preds = []
    t0 = time.time()
    for t in C.TABLES:
        tr, te, num, cat = C.load(t)
        feats = num + cat
        real = tr[tr.label == 'real']
        syn = tr[tr.label != 'real']
        XR, XT, XS = with_feats(real, [real, te, syn], num, cat, fams, seed)
        s = detect(XR, XT, XS, k, seed, n_est)
        preds.append(pd.concat([te[['row_id']].reset_index(drop=True),
                                pd.Series(s, name='synthetic'), flat_g(len(te))], axis=1))
        print(f'{t} n_test={len(te)} mean_s={s.mean():.3f}', flush=True)
    sub = pd.concat(preds, ignore_index=True)
    path, sha = C.write_submission(sub, name)
    print(f'wrote {path}\nsha256 {sha}  ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    mode = sys.argv[1]
    kw = dict(a.split('=', 1) for a in sys.argv[2:])
    k, seed, n_est = int(kw.get('k', 5)), int(kw.get('seed', 0)), int(kw.get('n_est', 300))
    fams = tuple(f for f in kw.get('feats', '').split('+') if f)
    if mode == 'cv':
        run_cv(k, seed, float(kw.get('frac', 0.4)), n_est, kw.get('tag', 'b1'), fams)
    elif mode == 'test':
        run_test(k, seed, n_est, kw.get('name', 'b1_adv'), fams)
    else:
        raise SystemExit(__doc__)
