"""Frozen V96b ablations. Run beside dwd_v96b.py and its dependencies."""
import argparse, hashlib, json, runpy, time
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

PAIRS=[('order_cap','fourier_two','fourier_one'),('screening','fourier_adaptive','no_screen'),('subdivision','fourier_cost','fourier_adaptive'),('recurrence','fourier_cost','current_only'),('group_weighting','fourier_cost','uniform'),('byte_priority','fourier_cost','coverage_only')]
ARMS=list(dict.fromkeys(x for _,a,b in PAIRS for x in (a,b)))
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__); g=p.add_mutually_exclusive_group(required=True)
    for k in ('self-test','smoke','full'): g.add_argument('--'+k,action='store_true')
    p.add_argument('--frames',type=int,default=20); p.add_argument('--budget',type=int,nargs='+',default=[120,256,512]); p.add_argument('--reference',type=Path,default=Path('v96b_full_20261223_183536_472614')); p.add_argument('--manifest',type=Path,default=Path('v92a_exploratory_frozen/manifest.json')); p.add_argument('--repeats',type=int,default=1)
    a=p.parse_args(); require(a.frames>0 and a.repeats>0 and len(set(a.budget))==len(a.budget) and all(b>=32 and b<=1024 for b in a.budget),'Invalid arguments')
    src=Path(__file__).resolve().with_name('dwd_v96b.py'); source=src.read_text(encoding='utf-8-sig'); d=runpy.run_path(str(src),run_name='v98_parent'); d=d['update'].__globals__; d['self_test']()
    original=d['select']; floor=d['GAIN_RMS_M']; variants={}
    selector=source[source.index('def select('):source.index('\ndef update(')]
    for name,old,new in [('uniform','1/len(g)/len(groups)','1/len(support)'),('coverage_only','gain/size, gain','gain, gain')]:
        require(selector.count(old)==1,'Selector source mismatch'); ns=dict(d); exec(compile(selector.replace(old,new),str(src),'exec'),ns); variants[name]=ns['select']
    def update(name,parent,q,b):
        d['select']=variants.get(name,original); d['GAIN_RMS_M']=0. if name=='no_screen' else floor
        try:
            mode={'no_screen':'adaptive','current_only':'cost','uniform':'cost','coverage_only':'cost'}.get(name,name.split('_')[-1]); return d['update'](d['EMPTY'] if name=='current_only' else parent,q,'fourier',b,mode)
        finally: d['select']=original; d['GAIN_RMS_M']=floor
    q=np.linspace(0,.3,31)+.03j*np.sin(np.linspace(0,np.pi,31))
    for name in ARMS:
        packet=update(name,d['EMPTY'],q,120); require(len(packet)<=120 and packet==update(name,d['EMPTY'],q,120),'Synthetic determinism/cap'); require(np.isfinite(d['decode'](packet,'fourier',None)).all(),'Decode failed')
    require(update('current_only',update('fourier_cost',d['EMPTY'],q,120),q+.5,120)==update('current_only',d['EMPTY'],q+.5,120),'Reset failed')
    print('Synthetic ablation checks passed',flush=True)
    if a.self_test:return
    ctx=runpy.run_path(str(src.with_name('dwd_v93a.py')),run_name='v94_context'); ctx['configure'](); v,c,frozen,seal=ctx['_context'](a.manifest); a.episodes=None; rows=d['select_rows'](frozen['episodes'],a)
    proto=json.loads((a.reference/'protocol.json').read_text(encoding='utf-8-sig')); require(proto['status']=='complete' and proto['manifest_sha256']==seal,'Reference mismatch')
    keys=['episode','budget','frame','method']; prior=pd.read_csv(a.reference/'frames.csv').set_index(keys); require(prior.index.is_unique,'Duplicate reference keys')
    hashes={str(x):sha(x) for x in [src,Path(__file__),a.reference/'frames.csv',a.reference/'protocol.json']}; out=Path('v98_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve(); require(Path(frozen['root']).resolve() not in out.parents,'Output inside dataset'); out.mkdir(); protocol=dict(status='running',scope='exploratory observed-history only',manifest_sha256=seal,arms=ARMS,budgets=a.budget,pairs=PAIRS,source_hashes=hashes,reference=str(a.reference),repeats=a.repeats); (out/'protocol.json').write_text(json.dumps(protocol,indent=2)); records=[]; checked=0
    try:
        for row in rows:
            require(v.hash_tree(row['path'])==row['files'],'Dataset changed'); e=v.load_episode(row,c); require(e.keys==row['windows'] and e.keys,'Window mismatch'); stop=max(k[0] for k in e.keys); stop=stop if a.full else min(stop,a.frames)
            for b in a.budget:
                states=dict.fromkeys(ARMS,d['EMPTY']); old=d['ZERO']
                for i in range(stop):
                    q=np.asarray(e.clouds[i],complex).reshape(-1); require(np.isfinite(q).all(),'Invalid observation'); scores=d['FrameScores'](old,q); order=ARMS[i%len(ARMS):]+ARMS[:i%len(ARMS)]
                    for name in order:
                        times=[]; parent=states[name]; packet=None
                        for _ in range(a.repeats):
                            t=time.perf_counter_ns(); result=update(name,parent,q,b); times.append((time.perf_counter_ns()-t)/1e6); require(packet is None or packet==result,'Nondeterministic'); packet=result
                        require(len(packet)<=b,'Budget violation'); states[name]=packet; f,h=scores.score(packet,'fourier',c.m); digest=hashlib.sha256(packet).hexdigest(); key=(row['episode'],b,i,name)
                        if name.startswith('fourier_') and b in proto['budgets']:
                            r=prior.loc[key]; require(digest==r.packet_sha256 and len(packet)==r['bytes'] and np.allclose([f,h],[r.F1,r.history_recall],atol=1e-8,rtol=0,equal_nan=True),'Frozen replay drift '+str(key)); checked+=1
                        records.append(dict(episode=row['episode'],layout=row['layout'],budget=b,frame=i,method=name,F1=f,history_recall=h,bytes=len(packet),ms=np.median(times),packet_sha256=digest))
                    old=scores.raw
                print(row['episode'],b,stop,'frames complete',flush=True)
            require(v.hash_tree(row['path'])==row['files'],'Dataset changed during run')
        df=pd.DataFrame(records); df.to_csv(out/'frames.csv',index=False); ep=df.groupby(['episode','layout','budget','method']).agg(F1=('F1','mean'),history_recall=('history_recall','mean'),bytes=('bytes','mean'),ms=('ms','median')).reset_index(); ep.to_csv(out/'episodes.csv',index=False); metrics=['F1','history_recall','bytes','ms']; summary=ep.groupby(['budget','method'])[metrics].mean(); summary.to_csv(out/'summary.csv'); comparisons=[]; rng=np.random.default_rng(9801)
        for b in a.budget:
            for label,x,y in PAIRS:
                sub=ep[ep.budget==b].set_index(['episode','method']); X=sub.xs(x,level='method'); Y=sub.xs(y,level='method')
                for m in metrics:
                    z=((X[m]-Y[m])*(1 if m in metrics[:2] else -1)).dropna().to_numpy(); ci=np.quantile(rng.choice(z,(10000,len(z)),replace=True).mean(1),[.025,.975]) if len(z)>=3 else [np.nan,np.nan]; comparisons.append(dict(budget=b,experiment=label,variant=x,control=y,metric=m,n=len(z),delta=z.mean() if len(z) else np.nan,ci_low=ci[0],ci_high=ci[1],wins=int((z>0).sum()),ties=int((z==0).sum()),losses=int((z<0).sum())))
        pd.DataFrame(comparisons).to_csv(out/'ablation_paired.csv',index=False); v.verify_files(frozen['protected_hashes']); require(all(sha(k)==h for k,h in hashes.items()),'Source/reference changed'); require(v.sha(a.manifest)==seal,'Manifest changed'); protocol.update(status='complete',rows=len(df),reference_rows_verified=checked,budget_violations=0); print(summary.to_string()); print('Saved',out)
    except BaseException as exc:
        protocol.update(status='failed',error=repr(exc)); raise
    finally:(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
if __name__=='__main__':main()
