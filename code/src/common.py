"""Shared helpers: paths, loading, the local metric, submission checks.

Paths come from environment variables so the same code runs in a Kaggle kernel:
TT_DATA (folder with train/, test/, sample_submission.csv), TT_CACHE, TT_SUBS.
"""
import hashlib
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get('TT_DATA', os.path.join(ROOT, 'data'))
CACHE = os.environ.get('TT_CACHE', os.path.join(ROOT, 'cache'))
SUBS = os.environ.get('TT_SUBS', os.path.join(ROOT, 'subs'))
TABLES = [f'T{i:02d}' for i in range(1, 39)]
GENS = [f'G{i}' for i in range(1, 10)]
SUB_COLS = ['row_id', 'synthetic'] + GENS


def tnum(t):
    """Table number for seeding; a virtual table Txxv<k> (IDEAS A95) gets xx + 1000 k, a table of copies Txxc<k> (IDEAS A144) xx + 1000 (100 + k), a training table Txxw<k> (IDEAS A173) xx + 1000 (200 + k)."""
    return int(t[1:3]) + (1000 * (int(t[4:]) + {'c': 100, 'w': 200}.get(t[3], 0)) if len(t) > 3 else 0)


def load(t):
    """Train and test of one table, features typed. Returns (train, test, num_cols, cat_cols).
    Categorical = any feature column that is not >99 % numeric in train (codes like 'L406', 'L_RARE').
    Categoricals are pandas 'category' with one shared category list over train+test."""
    cop = t if t[3:4] == 'c' else None  # Txxc<k>: half of the real rows + rows of the nine copies, file of src/copy_tables.py (IDEAS A144)
    if cop: t = t[:3]
    virt, t = (t if len(t) > 3 else None), t[:3]  # Txxv<k>: virtual table, a seeded random 35 % of the feature columns dropped (IDEAS A95)
    tr = pd.read_csv(os.path.join(DATA, 'train', f'{t}.csv'), dtype=str, keep_default_na=False, na_values=[''])
    te = pd.read_csv(os.path.join(DATA, 'test', f'{t}.csv'), dtype=str, keep_default_na=False, na_values=[''])
    feats = [c for c in tr.columns if c.startswith('f')]
    if virt and virt[3] == 'w':  # Txxw<k>: table for the fine-tuning only (IDEAS A173): 6 to 14 random columns, 500 to 4,000 random real rows, no labeled synthetic row
        r = np.random.default_rng([7919, tnum(virt)]); k = int(r.integers(6, max(7, min(15, len(feats))))); kept = set(r.permutation(feats)[:k].tolist()); drop = [c for c in feats if c not in kept]; tr, te = tr[tr.label == 'real'].drop(columns=drop), te.drop(columns=drop); feats = [c for c in feats if c in kept]
        n = min(len(tr), int(np.exp(r.uniform(np.log(500), np.log(4000))))); tr = tr.iloc[np.sort(r.permutation(len(tr))[:n])].reset_index(drop=True)
    elif virt:
        keep = max(5, int(round(0.65 * len(feats)))); kept = set(np.random.default_rng(7919 * tnum(virt)).permutation(feats)[:keep].tolist()) if len(feats) > keep else set(feats)
        drop = [c for c in feats if c not in kept]; tr, te = tr.drop(columns=drop), te.drop(columns=drop); feats = [c for c in feats if c in kept]
    num, cat = [], []
    for c in feats:
        (num if pd.to_numeric(tr[c], errors='coerce').notna().mean() > 0.99 else cat).append(c)
    for c in num:
        tr[c] = pd.to_numeric(tr[c], errors='coerce').astype('float64')
        te[c] = pd.to_numeric(te[c], errors='coerce').astype('float64')
    for c in cat:
        cats = sorted(set(tr[c].dropna()) | set(te[c].dropna()))
        tr[c] = pd.Categorical(tr[c], categories=cats)
        te[c] = pd.Categorical(te[c], categories=cats)
    if cop:
        d = pd.read_parquet(os.path.join(CACHE, f'copytab_{cop}.parquet'))
        for c in cat: d[c] = pd.Categorical(d[c], categories=tr[c].cat.categories)
        tr = d
    return tr, te, num, cat


def auc(y, s):
    """ROC AUC; nan when only one class is present."""
    y = np.asarray(y)
    if y.min() == y.max():
        return np.nan
    return roc_auc_score(y, s)


def score(truth, pred, single_gen='skip'):
    """Local version of the metric on the Evaluation page.

    truth: DataFrame with row_id, table, label ('real' or 'G1'..'G9').
    pred:  DataFrame with row_id, synthetic, G1..G9.
    For each (table, generator) present in truth:
        det  = AUC(synthetic; rows of g vs real rows of the table)
        attr = AUC(G_g;      rows of g vs other synthetic rows of the table)
        pair = 0.5 det + 0.5 attr
    Final = mean over pairs. When a table holds only one generator, attr is undefined;
    single_gen='skip' drops attr for that pair (pair = det), 'half' sets attr = 0.5.
    The organizers' handling of that case is unknown (docs/PROBLEM.md, assumption register A3).
    Returns (final, per-pair DataFrame)."""
    m = truth[['row_id', 'table', 'label']].merge(pred, on='row_id', how='left', validate='1:1')
    if m[['synthetic'] + GENS].isna().any().any():
        raise ValueError('prediction missing for some truth rows')
    out = []
    for t, d in m.groupby('table', sort=True):
        real = d.label == 'real'
        syn = ~real
        for g in sorted(d.loc[syn, 'label'].unique()):
            isg = (d.label == g).to_numpy()
            dsel = (real | (d.label == g)).to_numpy()
            det = auc(isg[dsel], d.loc[dsel, 'synthetic'].to_numpy())
            ssel = syn.to_numpy()
            attr = auc(isg[ssel], d.loc[ssel, g].to_numpy())
            if np.isnan(attr):
                pair = det if single_gen == 'skip' else 0.5 * det + 0.25
            else:
                pair = 0.5 * det + 0.5 * attr
            out.append(dict(table=t, gen=g, n_gen=int(isg.sum()), n_real=int(real.sum()),
                            det=det, attr=attr, pair=pair))
    per = pd.DataFrame(out)
    return float(per.pair.mean()), per


def test_ids():
    """row_ids of the sample submission, in its order, with their table."""
    ss = pd.read_csv(os.path.join(DATA, 'sample_submission.csv'), dtype={'row_id': str}, usecols=['row_id'])
    tabs = []
    for t in TABLES:
        te = pd.read_csv(os.path.join(DATA, 'test', f'{t}.csv'), dtype=str, usecols=['row_id'])
        tabs.append(te.assign(table=t))
    tab = pd.concat(tabs, ignore_index=True)
    return ss.merge(tab, on='row_id', how='left', validate='1:1')


def check_submission(sub):
    """Format rules of the Submission page: same columns and order as the sample, every test row_id
    exactly once, all values finite. Raises on the first problem."""
    if list(sub.columns) != SUB_COLS:
        raise ValueError(f'columns {list(sub.columns)} != {SUB_COLS}')
    ids = test_ids()
    if len(sub) != len(ids):
        raise ValueError(f'{len(sub)} rows, expected {len(ids)}')
    if sub.row_id.duplicated().any():
        raise ValueError('duplicate row_id')
    if set(sub.row_id.astype(str)) != set(ids.row_id):
        raise ValueError('row_id set differs from the test set')
    v = sub[SUB_COLS[1:]].to_numpy(dtype='float64')
    if not np.isfinite(v).all():
        raise ValueError('non-finite values')
    return True


def write_submission(sub, name):
    """Check, order like the sample submission, write subs/<name>.csv, return (path, sha256)."""
    os.makedirs(SUBS, exist_ok=True)
    sub = sub.copy()
    sub['row_id'] = sub.row_id.astype(str)
    sub = test_ids()[['row_id']].merge(sub, on='row_id', how='left', validate='1:1')[SUB_COLS]
    check_submission(sub)
    path = os.path.join(SUBS, f'{name}.csv')
    sub.to_csv(path, index=False, float_format='%.6f', lineterminator='\n')
    sha = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    return path, sha
