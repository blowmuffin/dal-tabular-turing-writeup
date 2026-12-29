"""IDEAS A259: the contrast namer, a second model for the G columns only. For every table: fresh copies of all nine generators from many fits (4 rotations x 1,000 rows x 9 kinds), features made for telling two generators apart (lift of every cell given the cells before and after it, lifts of the 25 strongest column pairs, six log densities), LightGBM over nine classes, log p averaged over rotations; g_k = log p_k - log sum of the rivals.
Copies come from one half of the real rows, every row is described against the other half. Read: the competition files and the neural copies of G3 and G6 (output of src/gen_nn.py, folder nn=). Labels of synthetic rows are read only through repair.block for T06 and T22 (G2's column block), as in the rest of the chain. The rows that are scored are the test rows and the labeled synthetic rows; nothing is fitted on them.
run=k: independent run k (other halves, fits, rows, tree seeds). The file c16 uses the mean of log p over the runs 0 and 1.
python -P extra_c16/contrast.py step=run run=0 part=0/3 nn=<folder with gen_nn_test_s0..3_Txx.npz> out=<folder> [tables=T22]      python -P extra_c16/contrast.py step=join runs=0,1 out=<folder> file=<parquet>"""
import os,sys,time,warnings; warnings.filterwarnings('ignore'); os.environ.setdefault('OMP_NUM_THREADS','2'); sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]; sys.path.insert(0,os.environ.get('TT_SRC',os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'src'))); import numpy as np,pandas as pd,common as C,zoo,feats_split as FS,gen2_ll as LL,repair,lightgbm as lgb
from sklearn.tree import DecisionTreeClassifier as DC,DecisionTreeRegressor as DR
kw=dict(a.split('=',1) for a in sys.argv[1:]); NN,OUT=kw.get('nn',''),kw['out']; GN=C.GENS; _old=zoo.sample; NH=[None]
KINDS={'G1':['rs:.05,.15,u,m'],'G4':['seq:20,n,1','seq:5,n,1'],'G5':['sm:5,r,c,a'],'G7':['lc:15,1,g'],'G8':['pb:40,0,0,w','scott'],'G9':['dt:20,0.8,1,2,1,a','dt:100,7,1,3,1,a']}
def kinds(g,t): return ['dt:100,7,1,3,12,a'] if (g,t)==('G9','T38') else KINDS[g]  # T38: the kind of src/repair.py
# G8 with Scott's bin width (IDEAS A214)
def bins(x, n, f): w = f * 3.49 * x.std() * n ** (-1 / 3); return int(np.clip(np.ceil((x.max() - x.min()) / w), 1, 5000)) if w > 0 else 1
def scott_sample(kind, A, num, cat, rng, n, lat=None):
    if not kind.startswith('scott'): return _old(kind, A, num, cat, rng, n, lat)
    M, dec = zoo.enc(A, cat); isc = np.array([c in cat for c in A.columns]); B = np.zeros((n, M.shape[1])); f = float(kind.split(':')[1]) if ':' in kind else 1.
    for j in range(M.shape[1]):
        x = M[:, j]
        if isc[j]: B[:, j] = x[rng.integers(0, len(x), n)]; continue
        k = bins(x, NH[0], f); h, e = np.histogram(x, k); i = rng.choice(k, n, p=h / h.sum()); B[:, j] = e[i] + rng.random(n) * (e[i + 1] - e[i])
    return zoo.to_frame(zoo.snap(B, M, isc, lat), A, cat, dec)

def scott_size(t): tr,te=C.load(t)[:2]; NH[0]=((tr.label=='real').sum()+.8*len(te))/3; zoo.sample=scott_sample
class Tab:
    def __init__(s,t,cap=3000):
        tr,te,num,cat=C.load(t); s.t,s.num,s.cat=t,list(num),list(cat); s.cs=s.num+s.cat; s.isc=np.array([c in cat for c in s.cs]); r=tr[tr.label=='real'].reset_index(drop=True); s.lat={j:zoo.lattices(r[c].to_numpy(float),te[c].to_numpy(float)) for j,c in enumerate(s.cs) if c in num}
        X=pd.concat([tr[tr.label!='real'],te],ignore_index=True); s.ids=X.row_id.astype(str).to_numpy(); scott_size(t); s.split=None
        if t in repair.SPLIT: s.split=repair.block(t)
        else:
            z=FS.table_split(t,r,num,cat,te,0); s.split=None if z is None else np.asarray(z['s'])
        r=r.iloc[np.random.default_rng([77,C.tnum(t)]).permutation(len(r))[:cap]].reset_index(drop=True); s.R=r[s.cs]; _,s.dec=zoo.enc(r[s.cs],cat); s.lev={c:{v:i for i,v in enumerate(s.dec[c])} for c in s.cat}; s.M=s.num_(s.R); s.X=s.num_(X[s.cs])
    def num_(s,F): return np.column_stack([F[c].astype(str).map(s.lev[c]).fillna(len(s.lev[c])).to_numpy(float) if c in s.cat else F[c].to_numpy(float) for c in s.cs])
    def copies(s,A,rng,n,refit,fits):
        """n rows a method from `refit` fits on random 85 % of the source rows A; fits = stored fits of G3 G6"""
        out=[]
        for g in GN:
            if g in ('G3','G6'):
                Z=np.concatenate([np.load(os.path.join(NN,f'gen_nn_test_s{q}_{s.t}.npz'))[f'{g}_{k}'] for q in fits for k in (0,1)]); Z=Z[rng.permutation(len(Z))[:n]]; full=C.load(s.t)[0]; full=full[full.label=='real'][s.cs].reset_index(drop=True); Mf,df=zoo.enc(full,s.cat); V=s.num_(zoo.to_frame(zoo.snap(Z.copy(),Mf,s.isc,s.lat),full,s.cat,df)); 
                if g=='G6' and s.num: w=int(.2*len(V)); q=rng.random((w,len(s.num))); lo,hi=s.M[:,~s.isc].min(0),s.M[:,~s.isc].max(0); p=rng.random((w,1))*.8+.1; V[:w,~s.isc]=np.where(q<.04,V[:w,~s.isc],np.where(rng.random(q.shape)<p,lo,hi)); V[:w,s.isc]=np.column_stack([rng.integers(0,len(s.dec[c]),w) for c in s.cat]) if s.cat else V[:w,s.isc]
                out.append(V); continue
            if g=='G2':
                if s.split is None: out.append(np.zeros((0,len(s.cs)))); continue
                i,j=rng.integers(0,len(A),(2,n)); out.append(np.where(s.split[None]==1,s.M[A][j],s.M[A][i])); continue
            ks=kinds(g,s.t); o=[]
            for q in range(refit*len(ks)): a=np.sort(rng.choice(A,int(.85*len(A)),replace=False)); o.append(s.num_(zoo.sample(ks[q%len(ks)],s.R.iloc[a].reset_index(drop=True),s.num,s.cat,rng,-(-n//(refit*len(ks))),s.lat)))
            out.append(np.concatenate(o)[:n])
        return out
    def pairs(s,most):
        if not hasattr(s,'_p'): E=FS.edges(s.R,s.R.iloc[:5],s.num,s.cat,mi_min=-9,most=most); s._p=[] if E is None else list(zip(E['i'],E['j']))
        return s._p
    def feats(s,B,Xs,seed=0,npair=25):
        """features of the row blocks Xs against the real rows B (indices)"""
        W=s.M[B]; X=np.concatenate(Xs); isc=s.isc; d=len(s.cs); X=np.where(np.isfinite(X),X,np.nanmedian(W,0)); RW,RX=(np.column_stack([LL.ranks(W[:,j],a[:,j]) for j in range(d)]) for a in (W,X)); rng=np.random.default_rng([seed,5])
        def seq(order,leaf=20,h=.08,al=2.):
            o=np.zeros((len(X),d)); N=len(W)
            for q in range(1,d):
                j,pr=order[q],order[:q]; y=W[:,j].astype(int) if isc[j] else RW[:,j]; T=(DC if isc[j] else DR)(min_samples_leaf=leaf,random_state=0).fit(W[:,pr],y); a=T.apply(W[:,pr]); u,lw=np.unique(a,return_inverse=True); lx=np.searchsorted(u,T.apply(X[:,pr])); n=np.bincount(lw)[lx]
                if isc[j]: K=int(max(W[:,j].max(),X[:,j].max()))+1; f=(np.bincount(W[:,j].astype(int),minlength=K)+.5)/(N+.5*K); c=np.zeros((len(u),K)); np.add.at(c,(lw,y),1); v=X[:,j].astype(int); o[:,j]=np.log((c[lx,v]+al*f[v])/(n+al)/f[v]); continue
                z=np.sort(lw+.999*np.clip(RW[:,j],0,1)); r=RX[:,j]; a,b=np.maximum(r-h,0),np.minimum(r+h,1); k=np.searchsorted(z,lx+.999*b,'right')-np.searchsorted(z,lx+.999*a,'left'); g=np.sort(RW[:,j]); e=np.maximum((np.searchsorted(g,b,'right')-np.searchsorted(g,a,'left'))/N,1/N); o[:,j]=np.log((k+al*e)/(n+al)/e)
            return o
        F=[X]; na=[f'raw_{c}' for c in s.cs]
        if d>1:
            f,b=seq(np.arange(d)),seq(np.arange(d)[::-1]); F+=[f,b,f.sum(1)[:,None],b.sum(1)[:,None],(f.sum(1)-b.sum(1))[:,None],(f<-1).sum(1)[:,None],(b<-1).sum(1)[:,None],f.min(1)[:,None],b.min(1)[:,None],np.cumsum(f,1)[:,[d//3,2*d//3]]]; na+=[f'nat_{c}' for c in s.cs]+[f'rev_{c}' for c in s.cs]+['nat','rev','nat-rev','nlow','rlow','nmin','rmin','nat13','nat23']
            FW,FX=(pd.DataFrame({c:(pd.Categorical.from_codes(a[:,j].astype(int),range(int(max(W[:,j].max(),X[:,j].max()))+1)) if isc[j] else a[:,j]) for j,c in enumerate(s.cs)}) for a in (W,X)); ca,cb,K=FS.codes(FW,FX,s.num,s.cat); N=len(W); P=[]
            for i,j in s.pairs(npair):  # the same pairs in every rotation, lifts from B alone (formula of feats_split.edges)
                m=np.zeros((K[i],K[j])); np.add.at(m,(ca[i],ca[j]),1); ind=np.outer((m.sum(1)+.5)/(N+.5*K[i]),(m.sum(0)+.5)/(N+.5*K[j])); P.append(np.log((m+20*ind)/(N+20)/ind)[cb[i],cb[j]]); na.append(f'p_{s.cs[i]}_{s.cs[j]}')
            P=np.column_stack(P); F+=[P,P.sum(1)[:,None],(P<-.7).sum(1)[:,None]]; na+=['psum','plow']
        ni=np.flatnonzero(~isc); hit=np.column_stack([np.isin(X[:,j],W[:,j]) for j in ni]).mean(1) if len(ni) else np.zeros(len(X)); F+=[LL.score(W,X,isc,rng),hit[:,None]]; na+=['l_'+k for k in LL.NAMES]+['hit']
        F=np.column_stack(F).astype(np.float32); return np.split(F,np.cumsum([len(x) for x in Xs])[:-1]),na

def rotations(n,t,k):
    for q in (2*k,2*k+1):
        p=np.random.default_rng([q,C.tnum(t),31]).permutation(n)
        for a,b in ((p[:n//2],p[n//2:]),(p[n//2:],p[:n//2])): yield a,b
def lp(m,Z): P=np.full((len(Z),9),1e-9); P[:,m.classes_.astype(int)]=m.predict_proba(Z); return np.log(np.clip(P,1e-6,1))
def one(t,K):
    f=os.path.join(OUT,f'run{K}_{t}.parquet'); t0=time.time()
    if os.path.exists(f): return
    T=Tab(t); D,Q=[],[]
    for r,(A,B) in enumerate(rotations(len(T.M),t,K)): rng=np.random.default_rng([r,C.tnum(t)] if K==0 else [r,C.tnum(t),K]); F,_=T.feats(B,T.copies(A,rng,1000,2,tuple((K+j)%4 for j in range(3)))+[T.X],r+100*K); D.append(F[:9]); Q.append(F[9])
    X=np.concatenate([x for d in D for x in d]); y=np.concatenate([np.full(len(x),i) for d in D for i,x in enumerate(d)]); L=0
    for s in (0,1): m=lgb.LGBMClassifier(n_estimators=200,learning_rate=.07,num_leaves=15,min_child_samples=40,colsample_bytree=.4,subsample=.7,subsample_freq=1,reg_lambda=5.,n_jobs=2,verbose=-1,random_state=s+10*K).fit(X,y); L=L+sum(lp(m,q) for q in Q)/len(Q)/2
    pd.DataFrame(L,columns=GN).assign(table=t,row_id=T.ids.astype(str)).to_parquet(f+'.part'); os.replace(f+'.part',f); print(t,X.shape,f'{time.time()-t0:.0f}s',flush=True)
if __name__=='__main__':
    if kw['step']=='run': os.makedirs(OUT,exist_ok=True); i,n=map(int,kw.get('part','0/1').split('/')); T=kw['tables'].split(',') if 'tables' in kw else sorted(C.TABLES,key=lambda t:-len(C.load(t)[2])-len(C.load(t)[3])); [one(t,int(kw['run'])) for t in T[i::n]]
    else:
        o=[]
        for t in C.TABLES: d=[pd.read_parquet(os.path.join(OUT,f'run{k}_{t}.parquet')) for k in kw['runs'].split(',')]; assert all((x.row_id==d[0].row_id).all() for x in d); L=np.mean([x[GN].to_numpy() for x in d],0); o.append(pd.DataFrame(np.stack([L[:,g]-np.logaddexp.reduce(np.delete(L,g,1),1) for g in range(9)],1),columns=[f'g{i}' for i in range(1,10)]).assign(table=t,row_id=d[0].row_id.to_numpy()))
        F=pd.concat(o,ignore_index=True); F.to_parquet(kw['file']); print(len(F),'rows',F.table.nunique(),'tables')
