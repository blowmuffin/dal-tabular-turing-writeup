"""A69 step 1 (.venv): normal-score matrix of the test-mode naming features of one seed for src/dann_cols.py.
Run: .venv/Scripts/python.exe -P src/dann_dump.py seed=<s>  -> cache/dann_mat_s<s>.npz"""
import os, sys, warnings
import numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, b2
from scipy.stats import norm
kw = dict(a.split('=') for a in sys.argv[1:]); seed = int(kw.get('seed', 0))
b2.OPT.update(det='all', att='pct', ext=True, attm='lrz', detm='blend', cond=1, ssl=1, lat=True)
D = b2.load_all('test', seed, 300); cols = b2.feat_cols('pct'); D = D[D.role == 'T']
Z = norm.ppf(np.clip(D[cols].fillna(0.5).to_numpy(float), 0.002, 0.998)).astype('float32')
np.savez_compressed(os.path.join(C.CACHE, f'dann_mat_s{seed}.npz'), Z=Z, table=D.table.to_numpy().astype(str), label=D.label.fillna('').to_numpy().astype(str), row_id=D.row_id.to_numpy().astype(str))
print(Z.shape)
