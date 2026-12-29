# G2: how many columns come from the second row? Pairs of columns: sum over G2 rows of the log lift (positive = pair kept, negative = pair cut). Best two-block split for every block size, rows = labelled G2 rows and test rows named G2 with P >= .7
import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'D:/kaggle/tabulardatakaggle/src')
import numpy as np, pandas as pd, common as C, feats_split as FS
from itertools import combinations
D='D:/kaggle/tabulardatakaggle/cache/lever_hunt2/engineer/'; tabs=sys.argv[1].split(',') if len(sys.argv)>1 else C.TABLES; PM=float(sys.argv[2]) if len(sys.argv)>2 else .7; res=[]
for t in tabs:
    tr,te,num,cat=C.load(t); cs=num+cat; d=len(cs); r=tr[tr.label=='real'].reset_index(drop=True); z=np.load(D+f'post_{t}.npz'); ids=z['tid'].astype(str); P=pd.Series(z['P'][:,2],index=ids); lab=tr[tr.label=='G2']; a=te[te.row_id.astype(str).map(P).fillna(0).to_numpy()>=PM]
    X=pd.concat([lab[cs],a[cs]],ignore_index=True); nl,na=len(lab),len(a)
    if nl+na<12: continue
    E=FS.edges(r,X,num,cat,mi_min=.02,most=400)
    if E is None: continue
    L=np.clip(E['LX'],-6,6); W=np.zeros((d,d)); W[E['i'],E['j']]=L.sum(0); W+=W.T
    rng=np.random.default_rng(0); J=lambda s: float((W*np.equal.outer(s,s)).sum()/2); best={}
    def add(s):
        m=int(min(s.sum(),d-s.sum())); v=J(s)
        if v>best.get(m,(-1e18,))[0]: best[m]=(v,s.copy())
    for m in range(0,d//2+1):  # best split of every size by swaps
        for st in range(30):
            s=np.zeros(d,int); s[rng.permutation(d)[:m]]=1; v=J(s)
            while m:
                F=W@(2*s-1); gain=-1e18; o1,o0=np.flatnonzero(s==1),np.flatnonzero(s==0); G=np.empty((len(o1),len(o0)))
                # change of J when i leaves block 1 and k enters
                w1=W@s; w0=W@(1-s)
                for q,i in enumerate(o1): G[q]=(w0[i]-w1[i])+(w1[o0]-w0[o0])-2*W[i,o0]
                q=np.unravel_index(G.argmax(),G.shape)
                if G[q]<=1e-9: break
                s[o1[q[0]]],s[o0[q[1]]]=0,1; v+=G[q]
            add(s)
    top=max(best,key=lambda m:best[m][0]); b=best[top][1]; b=b if b.sum()<=d-b.sum() else 1-b; Js={m:round(best[m][0]-best[top][0],1) for m in best}
    info=[cs[j] for j in range(d) if np.abs(W[j]).max()<nl*.05+na*.05+1]
    print(f'{t} d{d} rows {nl}+{na} best small block {top} ({top/d:.2f}); .4d = {.4*d:.1f} | loss against the best by size',Js,'| small block',' '.join(sorted(cs[j] for j in range(d) if b[j])),'| no information',info,flush=True); res.append((t,d,nl+na,top,Js))
pd.to_pickle(res,D+'g2size.pkl')
