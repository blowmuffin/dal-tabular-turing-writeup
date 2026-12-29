"""IDEAS A273: the pooled `contrast` model with a tenth class "real" for detection, with and without the old features of naming.py. cv split of the pseudo-test (cache/icl_parts_cv_icl_heap_s<seed>, as in A261): the held-out real rows never enter a source, a reference, a relation, a lattice or the real class.
Our test, not needed for the file: python -P extra_c19/detection.py seeds=1,2 nruns=2 trees=400 nn=cache/m part=0/3 out=<folder> [forms=tenall]     (nn=cache/m: folder cache/m<seed>)
For a file (add_detection.py): mode=test seeds=0,1,2,3 nn=<folder of gen_nn_test> scores the test rows of all 38 tables; every real row of the train file may be source, reference or real class; seed s uses the neural fit s."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from naming import *
TEST=kw.get('mode')=='test'; _load=C.load; _np=np.load; NN0=kw['nn']; S0=[None]
np.load=lambda f,*a,**k: _np(f'{NN0}{S0[0]}/gen_nn_cv_s{S0[0]}_'+f.split('gen_nn_test_s0_')[1],*a,**k) if 'gen_nn_test_s0_' in str(f) and not TEST else _np(f,*a,**k)
def table(t,sd):
    if TEST: T=Tab(t); k=np.isin(T.ids,_load(t)[1].row_id.astype(str)); T.X=T.X[k]; T.ids=T.ids[k]; prep(T); return T
    C.load=_load; S0[0]=sd; P=pd.read_parquet(f'cache/icl_parts_cv_icl_heap_s{sd}.parquet',columns=['table','row_id','label']); P=P[P.table==t]; hold=set(P[P.label=='real'].row_id.astype(str)); tr,te,num,cat=_load(t); h=((tr.label=='real')&tr.row_id.astype(str).isin(hold)).to_numpy(); assert h.sum()==len(hold)>0
    C.load=lambda u: (tr[~h].reset_index(drop=True),te,num,cat) if u==t else _load(u); scott=((tr.label=='real').sum()+.8*len(te))/3; T=Tab(t); NH[0]=scott; q=pd.concat([tr[tr.label!='real'],tr[h]],ignore_index=True); T.X=T.num_(q[T.cs]); T.ids=q.row_id.astype(str).to_numpy(); assert len(T.M)<=(~h&(tr.label=='real')).sum(); prep(T); return T
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True); lab=[t for t in C.TABLES if TEST or (_load(t)[0].label!='real').any()]; lab=kw['tables'].split(',') if 'tables' in kw else sorted(lab,key=lambda t:-len(_load(t)[2])-len(_load(t)[3])); J=[(t,int(s)) for t in lab for s in kw['seeds'].split(',')]
    for t,sd in J[i_::n_]:
        f=f'{OUT}/ten{sd}_{t}.parquet'; t0=time.time()
        if os.path.exists(f): continue
        T=table(t,sd); X,y,Q=[],[],[]
        for K in range(int(kw['nruns'])):
            for r,(A,B) in enumerate(rotations(len(T.M),t,10*sd+K)):
                rng=np.random.default_rng([r,C.tnum(t),sd,K,273]); G=T.copies(A,rng,1000,2,(sd,) if TEST else (0,))+[T.M[A],T.X]; F,na=T.feats(B,G,r+100*K); O=old(T,B,np.concatenate(G),r+100*K); Z=np.column_stack([np.concatenate(F)]+[O[g] for g in GR]); n=len(Z)-len(T.X); X.append(Z[:n]); Q.append(Z[n:]); y.append(np.concatenate([np.full(len(x),(j+1)%10) for j,x in enumerate(F[:10])]))
        X=np.concatenate(X); y=np.concatenate(y); t1=time.time(); w=np.where(y==0,(y>0).sum()/max((y==0).sum(),1),1.); o=[]
        for nm,c in (('ten',len(na)),('tenall',X.shape[1])):
            if nm not in kw.get('forms','ten,tenall').split(','): continue
            m=lgb.LGBMClassifier(n_estimators=int(kw['trees']),learning_rate=.07,num_leaves=15,min_child_samples=40,colsample_bytree=.4,subsample=.7,subsample_freq=1,reg_lambda=5.,n_jobs=2,verbose=-1,random_state=7).fit(X[:,:c],y,sample_weight=w); L=0
            for q in Q: P=np.full((len(q),10),1e-9); P[:,m.classes_.astype(int)]=m.predict_proba(q[:,:c]); L=L+np.log(np.clip(P,1e-6,1))/len(Q)
            o.append(pd.DataFrame(L,columns=['real']+GN).assign(table=t,row_id=T.ids,form=nm))
        pd.concat(o,ignore_index=True).to_parquet(f+'.part'); os.replace(f+'.part',f); print(t,sd,X.shape,'real',int((y==0).sum()),f'features {t1-t0:.0f}s all {time.time()-t0:.0f}s',flush=True)
