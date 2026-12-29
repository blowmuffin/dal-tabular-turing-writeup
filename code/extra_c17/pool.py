"""IDEAS A266: `contrast` (contrast.py) with the copies of several runs pooled in one model. Labeled rows as queries (q=all: test rows too).
For c17: README.md of this folder."""
import os,sys,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from contrast import *
i_,n_=map(int,kw.get('part','0/1').split('/')); os.makedirs(OUT,exist_ok=True); RU=[int(k) for k in kw['runs'].split(',')]
lab=[t for t in C.TABLES if kw.get('q')=='all' or (C.load(t)[0].label!='real').any()]; lab=kw['tables'].split(',') if 'tables' in kw else sorted(lab,key=lambda t:-len(C.load(t)[2])-len(C.load(t)[3]))
def fit(X,y,s,n): return lgb.LGBMClassifier(n_estimators=n,learning_rate=.07,num_leaves=15,min_child_samples=40,colsample_bytree=.4,subsample=.7,subsample_freq=1,reg_lambda=5.,n_jobs=2,verbose=-1,random_state=s).fit(X,y)
for t in lab[i_::n_]:
    f=f'{OUT}/more_{t}.parquet'; t0=time.time()
    if os.path.exists(f): continue
    T=Tab(t)
    if kw.get('q')!='all': k=np.isin(T.ids,C.load(t)[0].row_id.astype(str)); T.X=T.X[k]; T.ids=T.ids[k]
    D,Q={},{}
    for K in RU:
        for r,(A,B) in enumerate(rotations(len(T.M),t,K)): rng=np.random.default_rng([r,C.tnum(t),K]); F,_=T.feats(B,T.copies(A,rng,1000,2,tuple((K+j)%4 for j in range(3)))+[T.X],r+100*K); D.setdefault(K,[]).append((np.concatenate(F[:9]),np.concatenate([np.full(len(x),i) for i,x in enumerate(F[:9])]))); Q.setdefault(K,[]).append(F[9])
    t1=time.time(); o={}
    if 'pools' not in kw:
        S=[]
        for K in RU: m=fit(np.concatenate([a for a,_ in D[K]]),np.concatenate([b for _,b in D[K]]),K,200); S.append(sum(lp(m,q) for q in Q[K])/len(Q[K]))
        o['one']=S[0]; o['mean']=np.mean(S,0)
    if 'pools' in kw:  # IDEAS A267: pools=4:400,12:800 = number of runs : number of trees
        y0=np.concatenate([b for K in RU for _,b in D[K]]); W0=np.empty((len(y0),D[RU[0]][0][0].shape[1]),np.float32); a0=0; ends={}
        for j,K in enumerate(RU):  # one array for all runs, the lists are freed on the way (memory; same rows in the same order)
            for h in range(4): x=D[K][h][0]; W0[a0:a0+len(x)]=x; a0+=len(x); D[K][h]=None
            ends[j+1]=a0
        assert a0==len(y0)
        for z in kw['pools'].split(','):
            n,tr=map(int,z.split(':')); X,y=W0[:ends[n]],y0[:ends[n]]; m=fit(X,y,7,tr); o[f'pool{n}']=np.mean([lp(m,x) for K in RU[:n] for x in Q[K]],0); del m
        pd.concat([pd.DataFrame(v,columns=GN).assign(table=t,row_id=T.ids.astype(str),form=k) for k,v in o.items()],ignore_index=True).to_parquet(f); print(t,X.shape,f'features {t1-t0:.0f}s, all {time.time()-t0:.0f}s',flush=True); continue
    X=np.concatenate([a for K in RU for a,_ in D[K]]); y=np.concatenate([b for K in RU for _,b in D[K]]); m=fit(X,y,7,400); q=[x for K in RU for x in Q[K]]; o['pool']=sum(lp(m,x) for x in q)/len(q)
    pd.concat([pd.DataFrame(v,columns=GN).assign(table=t,row_id=T.ids.astype(str),form=k) for k,v in o.items()],ignore_index=True).to_parquet(f); print(t,X.shape,f'features {t1-t0:.0f}s, all {time.time()-t0:.0f}s',flush=True)
