"""IDEAS A272: the per-row features that failed in the labeled stack or in the small reader, as inputs of the pooled `contrast` model (extra_c17/pool.py: same copies). Seven groups in the old formulas; the reference is the half of the real rows that is not the source of the copies.
Forms: base (control), all (base + seven groups), and base + one group each. Read: competition files, neural copies of G3 and G6; only labeled synthetic rows are scored.
Command for c19: README.md of this folder. q=all scores the test rows of all 38 tables too, forms=all fits only this form."""
import os,sys,time; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H]; from contrast import *; import feats_more as FM,feats_heap as FH,famlib as FA
GR=('sib','fp','heap','edge','rel','g2','cell'); i_,n_=map(int,kw.get('part','0/1').split('/')); RU=[int(k) for k in kw.get('runs','6,7,8,9').split(',')]
def frame(s,M): return pd.DataFrame({c:(pd.Categorical.from_codes(np.clip(np.nan_to_num(M[:,j]),0,len(s.lev[c])).astype(int),range(len(s.lev[c])+1)) if s.isc[j] else M[:,j]) for j,c in enumerate(s.cs)})
def prep(s):
    """once a table, from the real rows alone: digit periods, exact relations, G2's block scores"""
    s.per={c:FH.period(s.M[:,j],0) for j,c in enumerate(s.cs) if not s.isc[j]}; ni=np.flatnonzero(~s.isc); s.rel=FA.mine(s.M[:,ni],np.random.default_rng(C.tnum(s.t))) if len(ni)>1 else []
    tr,te,num,cat=C.load(s.t); s.z=None if s.split is None else FS.table_split(s.t,tr[tr.label=='real'].reset_index(drop=True),num,cat,te,0)
    if s.z is not None: s.z=dict(s.z,s=np.asarray(s.split))
def old(s,B,X,seed):
    """dict group -> columns for the rows X against the real rows B (indices)"""
    W=s.M[B]; isc=s.isc; ni,ci=np.flatnonzero(~isc),np.flatnonzero(isc); X=np.where(np.isfinite(X),X,np.nanmedian(W,0)); FW,FX=frame(s,W),frame(s,X); n=len(W); o={}
    m=FM.more(FW,FX,s.num,s.cat,seed); sb,rn=m[:,:3],m[:,-5:]; o['fp']=m[:,3:-5]
    q=np.zeros((len(X),4))  # equal cells with the nearest real row, second row, rows at the maximum; distance in quantiles
    RW,RX=(np.column_stack([LL.ranks(W[:,j],a[:,j]) for j in range(len(s.cs))]).astype(np.float32) for a in (W,X))
    for a in range(0,len(X),256):
        e=np.zeros((len(X[a:a+256]),n),np.int16); d=np.zeros(e.shape,np.float32)
        for j in range(len(s.cs)): k=X[a:a+256,j,None]==W[None,:,j]; e+=k; d+=~k if isc[j] else np.abs(RX[a:a+256,j,None]-RW[None,:,j])
        p=np.partition(e,n-2,1)[:,-2:]; q[a:a+256]=np.c_[p[:,1],p[:,0],np.log1p((e==p[:,1:]).sum(1)),d.min(1)]
    o['sib']=np.column_stack([sb,rn,q])
    S,N=FH.cell_scores(FW,FX,s.num,s.per); at=[]
    for j in ni: v,c=np.unique(W[:,j],return_counts=True); k=np.clip(np.searchsorted(v,X[:,j]),0,len(v)-1); at.append(np.where(v[k]==X[:,j],c[k],0)/n)
    at=np.column_stack(at) if at else np.zeros((len(X),1)); o['heap']=np.column_stack([FH.summary(S,N),S,(at>=.02).mean(1),np.log(at+.5/n).mean(1)])
    lo,hi=W[:,ni].min(0),W[:,ni].max(0); Z,V=X[:,ni],W[:,ni]; E=[]
    if len(ni):
        h=np.array([1-(np.unique(V[:,j],return_counts=True)[1]==1).sum()/n for j in range(len(ni))]).clip(.01,.99); hit=at>0; g=np.where(hit,np.log(h),np.log(1-h)); r=RX[:,ni]; E+=[(Z==lo).mean(1),(Z==hi).mean(1),(Z<lo).mean(1),(Z>hi).mean(1),np.clip(1-2*r,0,1).mean(1),np.clip(2*r-1,0,1).mean(1),g.mean(1),g.min(1),(~hit)[:,h>.9].mean(1) if (h>.9).any() else np.zeros(len(X)),(~hit).sum(1)]
    if len(ci): cw,cx=W[:,ci].astype(int),X[:,ci].astype(int); u={}; [u.__setitem__(tuple(v),u.get(tuple(v),0)+1) for v in cw]; E.append(np.log1p([u.get(tuple(v),0) for v in cx]))
    b=[np.clip((R*4).astype(int),0,3) for R in (RW,RX)]
    for j in ci: b[0][:,j],b[1][:,j]=W[:,j],X[:,j]
    K=[int(max(b[0][:,j].max(),b[1][:,j].max()))+1 for j in range(len(s.cs))]; z0=np.zeros(len(X)); z1=np.zeros(len(X))
    for i in range(len(K)):
        for j in range(i+1,len(K)): c=np.zeros((K[i],K[j])); np.add.at(c,(b[0][:,i],b[0][:,j]),1); x=np.outer(c.sum(1),c.sum(0))/n; v=np.where((c==0)&(x>=2),x,0)[b[1][:,i],b[1][:,j]]; z0+=v>0; z1+=v
    o['edge']=np.column_stack(E+[z0,z1])
    o['rel']=FA.feats(X[:,ni],W[:,ni],s.rel,np.random.default_rng([seed,3])) if s.rel else np.zeros((len(X),1))
    o['g2']=np.zeros((len(X),1)) if s.z is None else FS._fold_scores(FW,FX,s.num,s.cat,s.z)
    c=np.zeros((len(X),len(s.cs))); P=dict(n_estimators=40,learning_rate=.1,num_leaves=15,min_child_samples=20,verbose=-1,n_jobs=2,random_state=seed)
    for j in range(len(s.cs)):
        k=np.arange(len(s.cs))!=j; y=W[:,j]
        if len(np.unique(y))<2: continue
        if isc[j]: top=np.unique(y,return_counts=True); top=top[0][np.argsort(-top[1])[:12]]; f=lambda v: np.where(np.isin(v,top),v,-1); m_=lgb.LGBMClassifier(**P).fit(W[:,k],f(y)); p=m_.predict_proba(X[:,k]); w=np.searchsorted(m_.classes_,f(X[:,j])); ok=(w<len(m_.classes_))&(m_.classes_[np.minimum(w,len(m_.classes_)-1)]==f(X[:,j])); c[:,j]=-np.log(np.clip(np.where(ok,p[np.arange(len(p)),np.minimum(w,p.shape[1]-1)],1e-4),1e-4,1))
        else: c[:,j]=RX[:,j]-lgb.LGBMRegressor(**P).fit(W[:,k],RW[:,j]).predict(X[:,k])
    A=np.abs(c); o['cell']=np.column_stack([c,A[:,ni].mean(1) if len(ni) else A[:,0],A[:,ni].max(1) if len(ni) else A[:,0],A[:,ci].mean(1) if len(ci) else np.zeros(len(X))]); return {g:np.asarray(o[g],np.float32) for g in GR}
def fit(X,y,s,n): return lgb.LGBMClassifier(n_estimators=n,learning_rate=.07,num_leaves=15,min_child_samples=40,colsample_bytree=.4,subsample=.7,subsample_freq=1,reg_lambda=5.,n_jobs=2,verbose=-1,random_state=s).fit(X,y)
def main():
    os.makedirs(OUT,exist_ok=True); ALL=kw.get('q')=='all'; lab=[t for t in C.TABLES if ALL or (C.load(t)[0].label!='real').any()]; lab=kw['tables'].split(',') if 'tables' in kw else sorted(lab,key=lambda t:-len(C.load(t)[2])-len(C.load(t)[3]))
    for t in lab[i_::n_]:
        f=f'{OUT}/more_{t}.parquet'; t0=time.time()
        if os.path.exists(f): continue
        T=Tab(t); k=np.isin(T.ids,C.load(t)[0].row_id.astype(str))|ALL; T.X=T.X[k]; T.ids=T.ids[k]; prep(T); t1=time.time(); D,Y,Q,ta=[],[],[],0.
        for K in RU:
            for r,(A,B) in enumerate(rotations(len(T.M),t,K)):
                rng=np.random.default_rng([r,C.tnum(t),K]); G=T.copies(A,rng,1000,2,tuple((K+j)%4 for j in range(3)))+[T.X]; F,na=T.feats(B,G,r+100*K); a=time.time(); O=old(T,B,np.concatenate(G),r+100*K); ta+=time.time()-a; n=sum(map(len,F[:9])); Z=np.column_stack([np.concatenate(F)]+[O[g] for g in GR]); wd=[len(na)]+[O[g].shape[1] for g in GR]; D.append(Z[:n]); Q.append(Z[n:]); Y.append(np.concatenate([np.full(len(x),i) for i,x in enumerate(F[:9])]))
        X=np.concatenate(D); y=np.concatenate(Y); del D; e=np.cumsum([0]+wd); base=list(range(e[1])); blk={g:list(range(e[j+1],e[j+2])) for j,g in enumerate(GR)}; t2=time.time(); o={}; imp=''
        for nm,c in [('base',base),('all',base+sum(blk.values(),[]))]+[(g,base+blk[g]) for g in GR]:
            if 'forms' in kw and nm not in kw['forms'].split(','): continue
            m=fit(X[:,c],y,7,int(kw['trees'])); o[nm]=np.mean([lp(m,x[:,c]) for x in Q],0)
            if nm=='all': v=m.booster_.feature_importance('gain'); v=v/v.sum(); imp=' '.join(f'{g} {v[np.isin(c,blk[g])].sum():.2f}' for g in GR)
            del m
        pd.concat([pd.DataFrame(v,columns=GN).assign(table=t,row_id=T.ids.astype(str),form=k) for k,v in o.items()],ignore_index=True).to_parquet(f+'.part'); os.replace(f+'.part',f); print(t,X.shape,'widths',wd,f'relations {len(T.rel)} | prep {t1-t0:.0f}s features {t2-t1:.0f}s (old {ta:.0f}s) all {time.time()-t0:.0f}s | gain share {imp}',flush=True)
if __name__=='__main__': main()
