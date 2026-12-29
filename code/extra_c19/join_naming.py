"""IDEAS A267: signal file for add_naming.py from the output of naming.py (log p of nine classes per table, one block per form): g_k = log p_k - log sum of the rivals.
python -P extra_c19/join_naming.py in=<folder of naming.py> form=all file=<signal.parquet>"""
import os,sys; sys.path.insert(0,os.environ.get('TT_SRC',os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'src'))); import numpy as np,pandas as pd,common as C
kw=dict(a.split('=',1) for a in sys.argv[1:]); o=[]
for t in C.TABLES:
    d=pd.read_parquet(os.path.join(kw['in'],f'more_{t}.parquet')); d=d[d.form==kw['form']].reset_index(drop=True); L=d[C.GENS].to_numpy(); tr,te=C.load(t)[:2]; assert len(d) and np.isfinite(L).all() and set(te.row_id.astype(str))<=set(d.row_id.astype(str)) and d.row_id.is_unique,(t,len(d)); o.append(pd.DataFrame(np.stack([L[:,g]-np.logaddexp.reduce(np.delete(L,g,1),1) for g in range(9)],1),columns=[f'g{i}' for i in range(1,10)]).assign(table=t,row_id=d.row_id.astype(str)))
F=pd.concat(o,ignore_index=True); F.to_parquet(kw['file']); print(kw['form'],len(F),'rows',F.table.nunique(),'tables')
