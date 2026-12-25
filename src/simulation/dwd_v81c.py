"""Read-only V81b rate/accuracy audit. Python 3.10+, numpy pandas matplotlib."""
import argparse, hashlib, json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

BUDGETS=(128,256,512,768,1024)
KEY=['layout','episode','anchor','target']
EK=['layout','episode','pose','region','target_kind']
METRICS=['F1.25','F2.5','F5','F10','pred_to_ref_cm20','ref_to_pred_cm20']
PAIRS=[('fourier_refit_fixed','point_coverage_fixed'),('fourier_refit_learned','point_coverage_learned'),('coarse','point_coverage'),('detail','point_coverage')]
FILES=['protocol.json','packet_bytes.csv','prediction_episodes.csv','prediction_windows.csv','paired.csv','storage_summary.csv','episode_coverage.csv','point_fits.json']
def check(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def keys(d,k):
    check(not d.duplicated(k).any(),'Duplicate keys: '+str(k))
    return d[k].sort_values(k).reset_index(drop=True)
def boot(d,groups,rng,n):
    # Fixed layout composition; resample whole episodes within each layout.
    v=np.zeros(n)
    for g in np.unique(groups):
        x=d[groups==g]; v+=x[rng.integers(len(x),size=(n,len(x)))].sum(axis=1)/len(d)
    return np.quantile(v,[.025,.975])
def audit(runs,out,n=10000,seed=81):
    rng=np.random.default_rng(seed); hashes={}; base=None; base_ep=None; base_w=None; reference=None; protected=None
    storage=[]; accuracy=[]; paired=[]; deltas=[]; pose=[]; originals=[]; comparisons=[]
    for b,p in sorted(runs.items()):
        for f in FILES: hashes[str(p/f)]=sha(p/f)
        pr=json.loads((p/'protocol.json').read_text())
        check(pr['status']=='complete' and not pr['smoke'] and pr['packet_limit_bytes']==b,f'Invalid run {p}')
        if reference is None: reference=pr['reference']; protected=pr['protected_hashes']
        check(pr['reference']==reference and pr['protected_hashes']==protected,'Reference or protected input lineage differs')
        s=pd.read_csv(p/'packet_bytes.csv'); e=pd.read_csv(p/'prediction_episodes.csv'); w=pd.read_csv(p/'prediction_windows.csv')
        k=keys(s,KEY); ek=keys(e,EK+['arm']); wk=keys(w,KEY+['pose','region','target_kind','arm'])
        check(len(s)==pr['windows'],'Window count mismatch')
        check(w[KEY].drop_duplicates().sort_values(KEY).reset_index(drop=True).equals(k),'Prediction window mismatch')
        if base is None: base=k; base_ep=ek; base_w=wk
        check(k.equals(base) and ek.equals(base_ep) and wk.equals(base_w),'Cross-budget key drift')
        # Verify reference counts invariant across arms, poses and budgets.
        truth=w[KEY+['region','target_kind','ny']].drop_duplicates()
        tk=KEY+['region','target_kind']; keys(truth,tk)
        truth=truth.sort_values(tk).reset_index(drop=True)
        if b==min(runs): truth0=truth
        check(truth.equals(truth0),'Reference sample count drift')
        for col in ['fourier_bytes','coverage_bytes','recent_bytes']:
            x=s[col].to_numpy(float); check(np.isfinite(x).all() and (x>=0).all() and (x<=b).all() and (x==np.floor(x)).all(),'Invalid packet size')
            for layout,g in [('ALL',s),*s.groupby('layout')]:
                a=g[col]; storage.append(dict(budget=b,layout=layout,representation=col,windows=len(a),mean_bytes=a.mean(),median_bytes=a.median(),min_bytes=a.min(),max_bytes=a.max(),p95_bytes=a.quantile(.95)))
        for layout,g in [('ALL',e),*e.groupby('layout')]:
            for (ps,r,t,arm),z in g.groupby(['pose','region','target_kind','arm']):
                for m in METRICS:
                    a=z[m].dropna(); accuracy.append(dict(budget=b,layout=layout,pose=ps,region=r,target_kind=t,arm=arm,metric=m,mean=a.mean(),n=len(a)))
            for (ps,r,t),z in g.groupby(['pose','region','target_kind']):
                for arm,ref in PAIRS:
                    for m in METRICS:
                        a=z.pivot(index=['layout','episode'],columns='arm',values=m)[[arm,ref]].dropna()
                        if a.empty: continue
                        d=(a[arm]-a[ref]).to_numpy()*(100 if m.startswith('F') else -1)
                        lo,hi=boot(d,a.index.get_level_values('layout').to_numpy(),rng,n)
                        paired.append(dict(budget=b,layout=layout,pose=ps,region=r,target_kind=t,arm=arm,reference=ref,metric=m,n=len(d),gain=d.mean(),wins=int((d>1e-10).sum()),losses=int((d< -1e-10).sum()),ties=int((abs(d)<=1e-10).sum()),ci_low=lo,ci_high=hi))
                        if layout=='ALL':
                            for (lay,ep),v in zip(a.index,d): deltas.append(dict(budget=b,layout=lay,episode=ep,pose=ps,region=r,target_kind=t,arm=arm,reference=ref,metric=m,gain=v))
        old=pd.read_csv(p/'paired.csv'); old['budget']=b; originals.append(old)
        for (lay,r,t,arm),z in e.groupby(['layout','region','target_kind','arm']):
            for m in METRICS[:4]:
                a=z.pivot(index='episode',columns='pose',values=m)[['oracle','learned']].dropna()
                if len(a): pose.append(dict(budget=b,layout=lay,region=r,target_kind=t,arm=arm,metric=m,n=len(a),oracle_minus_predicted_pp=100*(a.oracle-a.learned).mean()))
    A=pd.DataFrame(accuracy); S=pd.DataFrame(storage); P=pd.DataFrame(paired)
    # Cross-check saved V81b paired means/counts against recomputation (CI RNG differs).
    O=pd.concat(originals,ignore_index=True); pk=['budget','layout','pose','region','target_kind','arm','reference','metric']
    J=P[P.layout!='ALL'].merge(O,on=pk,suffixes=('_new','_old'),validate='one_to_one')
    check(len(J)==len(P[P.layout!='ALL']) and np.allclose(J.gain_new,J.gain_old,atol=1e-8) and (J.n_new==J.n_old).all(),'Saved paired statistics mismatch')
    for name,d in [('accuracy',A),('storage',S),('paired',P),('episode_deltas',pd.DataFrame(deltas)),('pose_gap',pd.DataFrame(pose)),('saved_paired',O)]: d.to_csv(out/(name+'.csv'),index=False)
    q=A[(A.layout=='ALL')&(A.pose=='learned')&(A.region=='historical_only')&(A.target_kind=='perimeter')&(A.metric=='F2.5')]
    q=q.pivot(index='budget',columns='arm',values='mean')[['fourier_refit_fixed','point_coverage_fixed']]*100
    q.columns=['fourier_F2.5_pct','point_F2.5_pct']; q['gain_pp']=q.iloc[:,0]-q.iloc[:,1]
    ss=S[S.layout=='ALL'].pivot(index='budget',columns='representation',values='mean_bytes'); q=q.join(ss); q['fourier_saving_pct']=100*(1-q.fourier_bytes/q.coverage_bytes)
    q.to_csv(out/'primary_curve.csv'); print(q.to_string())
    for b1,b2 in zip(q.index[:-1],q.index[1:]):
        if q.loc[b1,'gain_pp']*q.loc[b2,'gain_pp']<0: comparisons.append(dict(lower_budget=int(b1),upper_budget=int(b2)))
    # All cross-budget comparisons, descriptive; no interpolation or equivalence claim.
    for bf,f in q.iterrows():
        for bp,p in q.iterrows():
            pass
    pd.DataFrame([dict(fourier_budget=bf,point_budget=bp,gain_pp=f['fourier_F2.5_pct']-p['point_F2.5_pct'],fourier_mean_bytes=f.fourier_bytes,point_mean_bytes=p.coverage_bytes) for bf,f in q.iterrows() for bp,p in q.iterrows()]).to_csv(out/'cross_budget.csv',index=False)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    for ps in ['learned','oracle']:
        for m in METRICS[:4]:
            z=A[(A.layout=='ALL')&(A.pose==ps)&(A.region=='historical_only')&(A.target_kind=='perimeter')&(A.metric==m)]
            for actual in [False,True]:
                fig,ax=plt.subplots(figsize=(7,4.5))
                for arm,col,label in [('fourier_refit_fixed','fourier_bytes','Fourier'),('point_coverage_fixed','coverage_bytes','Points')]:
                    a=z[z.arm==arm].sort_values('budget'); x=a.budget if not actual else a.budget.map(ss[col]); ax.plot(x,a['mean']*100,'o-',label=label)
                ax.set(xlabel='Mean serialized bytes (window weighted)' if actual else 'Maximum packet budget (bytes)',ylabel=m+' (%)',title='Historical geometry — '+ps+' pose'); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{ps}_{m}_{"actual" if actual else "budget"}.png',dpi=300); plt.close(fig)
    check(all(sha(Path(f))==h for f,h in hashes.items()),'Input changed during audit')
    (out/'audit.json').write_text(json.dumps(dict(status='complete',budgets=list(sorted(runs)),runs={str(b):str(p) for b,p in runs.items()},hashes=hashes,bootstrap_draws=n,seed=seed,crossover_brackets=comparisons,limitations='Exploratory; fixed-layout stratified episode bootstrap, not unseen-layout uncertainty. Actual bytes window weighted, accuracy episode weighted. Packet only, not total RAM. No training or final-test certification.'),indent=2))

def self_test():
    d=np.array([2.,2.,2.,2.]); lo,hi=boot(d,np.array(['a','a','b','b']),np.random.default_rng(1),100); check(lo==hi==2,'Bootstrap failed'); print('Bootstrap self-test passed')
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path('.')); p.add_argument('--run',action='append',default=[],help='BUDGET=directory; repeat for explicit selection'); p.add_argument('--allow-partial',action='store_true'); p.add_argument('--self-test',action='store_true'); p.add_argument('--draws',type=int,default=10000); a=p.parse_args()
    if a.self_test: self_test(); return
    check(a.draws>=1000,'At least 1000 draws required'); runs={}
    for item in a.run:
        b,path=item.split('=',1); b=int(b); check(b in BUDGETS and b not in runs,'Invalid/duplicate budget'); runs[b]=Path(path).resolve()
    for b in BUDGETS:
        if b in runs: continue
        candidates=[]
        for d in a.root.glob(f'v81b_b{b}_*'):
            if (d/'protocol.json').exists():
                pr=json.loads((d/'protocol.json').read_text())
                if pr.get('status')=='complete' and not pr.get('smoke'): candidates.append(d.resolve())
        check(len(candidates)<=1,f'Multiple complete runs for {b}; specify --run {b}=directory')
        if candidates:runs[b]=candidates[0]
    check(bool(runs) and (a.allow_partial or set(runs)==set(BUDGETS)),'Missing budgets; finish runs or use --allow-partial')
    out=a.root/('v81c_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); out.mkdir(); audit(runs,out,a.draws); print('Saved',out.resolve())
if __name__=='__main__': main()
