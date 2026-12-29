# Is there a floor of 30 rows per (table, generator) pair in the test files? Counts by EM on the stored in-table posteriors in the form of the file (V + N + 2 W, seeds 0-3, mean), unlabeled test rows only,
# standard error of every count from the information matrix. arg pop=1: total of real rows held at 0.75 N - train where N is safe
import sys, os; sys.path.insert(0, 'D:/kaggle/tabulardatakaggle/src')
import numpy as np, pandas as pd, common as C, gen2_post as G
D='D:/kaggle/tabulardatakaggle/cache/lever_hunt2/engineer/'; o=[]; PRI=G.PRI; pop=pd.read_csv('D:/kaggle/tabulardatakaggle/cache/pop_size.csv').set_index('table'); T={}
for t in C.TABLES:
    P,i=G.table(t,[0,1,2,3],arm='gen2V2+gen2N2+gen2W2+gen2W2'); tr,te,num,cat=C.load(t); s=set(te.row_id.astype(str)); k=np.array([x in s for x in i]); np.savez_compressed(D+f'post_{t}.npz',P=P,tid=i,own=k); P=np.clip(P[k],1e-7,1)/PRI; n=len(P); r=(tr.label=='real').sum()
    known=pop.posterior[t]>=.9; real=(.75*pop.N[t]-r)/n if known else None
    for md,rl in (('free',None),('pop',real)):
        if md=='pop' and rl is None: continue
        q,_=G.em(P/P.max(1,keepdims=True),PRI.copy(),4000,rl); f=(P*q).sum(1,keepdims=True); g=P/f; act=q*n>.5
        if md=='pop': act[0]=False
        a=act.sum(); B=np.eye(a)-1/a; V=np.linalg.pinv(B@(g[:,act].T@g[:,act])@B); se=np.full(10,np.nan); se[act]=n*np.sqrt(np.maximum(np.diag(V),0)); T[t,md]=(len(num)+len(cat),n,q*n,se,rl)
        for h in range(1,10):
            if q[h]*n>.5: o.append((md,t,len(num)+len(cat),n,h,q[h]*n,se[h]))
o=pd.DataFrame(o,columns=['md','t','d','n','g','c','se']); o.to_csv(D+'emcounts.csv',index=False)
for md in ('free','pop'):
    for lim in (5,6,7,8,1e9):
        x=o[(o.md==md)&(o.se<lim)]; print(md,'se <',lim,'pairs',len(x),'hist by 5 from 0:',np.histogram(x.c,np.arange(0,105,5))[0],'above 100:',(x.c>100).sum())
for (t,md),(d,n,c,se,rl) in sorted(T.items(),key=lambda v:-v[1][0]): print(f'{t} {md:4s} d{d} n{n} real {c[0]:.0f} syn {n-c[0]:.0f} | '+' '.join(f'{c[h]:.0f}({se[h]:.0f})' if c[h]>.5 else '.' for h in range(1,10)))
