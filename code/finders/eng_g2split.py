# G2 split of every table with the block size fixed at round(.4 d), from soft weights (P(G2) of the file's members on unlabeled test rows; arg lab=1 adds the labelled G2 rows); against the split the G2 copy was built on (feats_split.table_split, test mode, seeds 0-3)
import sys, os, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'D:/kaggle/tabulardatakaggle/src')
import numpy as np, pandas as pd, pickle, common as C, feats_split as FS
from joblib import Parallel, delayed
D='D:/kaggle/tabulardatakaggle/cache/lever_hunt2/engineer/'; LAB='lab=1' in sys.argv
def best(W,m,starts=60,seed=0):
    d=len(W); rng=np.random.default_rng(seed); found={}
    for st in range(starts):
        s=np.zeros(d,int); s[rng.permutation(d)[:m]]=1; v=float((W*np.equal.outer(s,s)).sum()/2)
        while True:
            w1=W@s; w0=W@(1-s); o1,o0=np.flatnonzero(s==1),np.flatnonzero(s==0); G=(w0[o1]-w1[o1])[:,None]+(w1[o0]-w0[o0])[None]-2*W[np.ix_(o1,o0)]; q=np.unravel_index(G.argmax(),G.shape)
            if G[q]<=1e-9: break
            s[o1[q[0]]],s[o0[q[1]]]=0,1; v+=G[q]
        k=tuple(s) if d!=2*m else tuple(s^s[0]); found[k]=v
    f=sorted(found.items(),key=lambda a:-a[1]); return np.array(f[0][0]),f[0][1],f
def one(t):
    tr,te,num,cat=C.load(t); cs=num+cat; d=len(cs); r=tr[tr.label=='real'].reset_index(drop=True); z=np.load(D+f'post_{t}.npz'); P=pd.Series(z['P'][:,2],index=z['tid'].astype(str)); w=P.reindex(te.row_id.astype(str)).fillna(0).to_numpy(); w=np.where(w>=.3,w,0); X=te[cs]; lab=tr[tr.label=='G2']
    if LAB and len(lab): X=pd.concat([X,lab[cs]],ignore_index=True); w=np.r_[w,np.ones(len(lab))]
    E=FS.edges(r,X,num,cat,mi_min=.02,most=400)
    if E is None: return t,None
    L=np.clip(E['LX'],-6,6); W=np.zeros((d,d)); W[E['i'],E['j']]=w@L; W+=W.T; m=int(round(.4*d)); s,v,f=best(W,m)
    # margin of every column: best split with that column on the other side
    old=[]
    for sd in range(4):
        o=FS.table_split(t,r,num,cat,te,sd); old.append(None if o is None else np.array(o['s']))
    dis=[None if o is None else int(min((o!=s).sum(),(o==s).sum())) for o in old]; J=lambda q: float((W*np.equal.outer(q,q)).sum()/2)
    # columns that matter: those with a tie (swap costs < 3 nats) are free
    w1=W@s; w0=W@(1-s); o1,o0=np.flatnonzero(s==1),np.flatnonzero(s==0); G=-((w0[o1]-w1[o1])[:,None]+(w1[o0]-w0[o0])[None]-2*W[np.ix_(o1,o0)]); free=[cs[o1[a]]+'~'+cs[o0[b]] for a,b in zip(*np.where(G<3))]
    return t,dict(cs=cs,s=s,J=v,n=float(w.sum()),old=old,dis=dis,loss=[None if o is None else round(v-J(o),1) for o in old],small=sorted(cs[j] for j in range(d) if s[j]),free=free,W=W)
if __name__=='__main__':
    R=dict(Parallel(3)(delayed(one)(t) for t in C.TABLES)); pickle.dump(R,open(D+('g2split_lab.pkl' if LAB else 'g2split.pkl'),'wb'))
    for t,r in R.items():
        if r is None: print(t,'no edges'); continue
        print(t,'d',len(r['cs']),'G2 weight %.0f'%r['n'],'small',' '.join(r['small']),'| columns on the wrong side in the copies (seeds 0-3)',r['dis'],'loss in nats',r['loss'],'| swaps that cost < 3 nats',len(r['free']),r['free'][:4])
