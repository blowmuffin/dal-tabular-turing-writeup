"""IDEAS A273: last step of a file with the tenth class: `synthetic` of a finished file + w x L(rank of H inside the table), H = log odds of synthetic under the soft prior from the ten-class model (detection.py mode=test, mean log p over its model seeds). The G columns stay character for character.
`synthetic` of src/gen2_post.py is v = L(pos det) + .04 rel + 3 L(pos hp), scaled to 0..1 per table. The scale is recovered from the file itself: det and rel are stored (icl_parts_test_icl_heap_s<seed>), and the ranks of hp are 1..n, so sum and sum of squares give the two unknowns; the sorted rest must then equal the known values, which is the check.
python -P extra_c19/add_detection.py base=c17_vnww_con check=1      (scale only)
python -P extra_c19/add_detection.py base=c17_vnww_con sig=<folder> name=<out> [w=1] [seeds=0,1,2,3] [parts=<folder>] [form=tenall] [tol=.02]
For our rebuilt files the rebuilt parts were not kept (their step takes 10 h on Kaggle): with our stored parts the scale is off by -4.4 to +2.6 percent, which moves no rank worth naming (correlation .9999 at 5 percent), allowed with tol=.5. Whoever runs the whole chain has the right parts in TT_CACHE."""
import hashlib,os,sys; os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0,'src'); kw=dict(a.split('=',1) for a in sys.argv[1:]); sys.argv=sys.argv[:1]; import numpy as np,pandas as pd,common as C; from gen2_post import L,pos,soft
B=pd.read_csv(kw['base'] if kw['base'].endswith('.csv') else f"{C.SUBS}/{kw['base']}.csv",dtype=str); ids=C.test_ids().reset_index(drop=True); ids['row_id']=ids.row_id.astype(str); assert (B.row_id==ids.row_id).all(); s=B.synthetic.astype(float).to_numpy(); A=0; PA=kw.get('parts',C.CACHE)
for k in range(4): x=pd.read_parquet(os.path.join(PA,f'icl_parts_test_icl_heap_s{k}.parquet')); x=x.set_index(x.row_id.astype(str)); A=A+x[~x.index.duplicated()].loc[ids.row_id,['det','rel']]/4
a=L(pos(A.det,ids.table))+.04*A.rel.to_numpy(); v=np.zeros(len(s)); worst=0.
for t,ix in ids.groupby('table').indices.items():
    n=len(ix); K=np.sort(3*L((np.arange(n)+.5)/n)); x,y=s[ix],a[ix]; X=x-x.mean(); Y=y-y.mean(); c=[(X*X).sum(),-2*(X*Y).sum(),(Y*Y).sum()-((K-K.mean())**2).sum()]; r=max(np.roots(c).real); m=(y.sum()+K.sum()-r*x.sum())/n; v[ix]=x*r+m; e=np.abs(np.sort(v[ix]-y)-K).max(); worst=max(worst,e)
print('scale recovered in',ids.table.nunique(),'tables, largest error of a value %.1e'%worst,'(spread of v %.1f)'%(v.max()-v.min())); assert worst<float(kw.get('tol',.02)),worst
if kw.get('check')!='1':
    H=np.full(len(s),np.nan); S=kw.get('seeds','0,1,2,3').split(',')
    for t,ix in ids.groupby('table').indices.items():
        q=0
        for k in S: d=pd.read_parquet(f"{kw['sig']}/ten{k}_{t}.parquet"); d=d[d.form==kw.get('form','tenall')].set_index('row_id'); assert d.index.is_unique; q=q+d.loc[ids.row_id.iloc[ix],['real']+C.GENS].to_numpy()/len(S)
        assert np.isfinite(q).all(); p=np.exp(q); H[ix]=soft(p/p.sum(1,keepdims=True),np.ones(len(ix),bool),True)[0]
    u=pd.Series(v+float(kw.get('w',1))*L(pos(H,ids.table))); g=u.groupby(ids.table); O=B.copy(); O['synthetic']=[f'{z:.9f}' for z in (u-g.transform('min'))/(g.transform('max')-g.transform('min'))]; out=f"{C.SUBS}/{kw['name']}.csv"; assert not os.path.exists(out) or kw.get('again')=='1',out; O.to_csv(out,index=False,lineterminator='\n')
    R=pd.read_csv(out,dtype={'row_id':str}); C.check_submission(R); assert (pd.read_csv(out,dtype=str)[C.GENS]==B[C.GENS]).all().all(); z=pd.DataFrame(dict(t=ids.table,a=s,b=R.synthetic)).groupby('t').apply(lambda d:d.a.rank().corr(d.b.rank()),include_groups=False); print(out,hashlib.sha256(open(out,'rb').read()).hexdigest()); print('rank correlation with the base inside a table: mean %.4f, lowest'%z.mean(),z.nsmallest(5).round(3).to_dict())
