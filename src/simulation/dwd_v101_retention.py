"""Causal observed-history retention audit. Age in updates; distance in metres.
Reference is evaluation-only, not independent ground truth or verified visibility.
"""
import argparse, hashlib, json, runpy, sys, csv
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

def xy(z): return np.column_stack((z.real,z.imag))
def hits(z,q,eps):
    return cKDTree(xy(q)).query(xy(z))[0]<=eps if len(q) and len(z) else np.zeros(len(z),bool)
def require(x,msg):
    if not x: raise RuntimeError(msg)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class History:
    def __init__(self,eps):
        self.eps=eps; self.z=np.empty(0,complex); self.last=np.empty(0,int); self.travel=np.empty(0); self.time=np.empty(0)
    def step(self,q,i,travel,t):
        old=self.z; seen=hits(old,q,self.eps); revisit=seen & (self.last<i-1)
        z,ix=np.unique(np.concatenate([old,q]),return_index=True)
        last=np.concatenate([np.where(seen,i,self.last),np.full(len(q),i)])[ix]
        dist=np.concatenate([np.where(seen,travel,self.travel),np.full(len(q),travel)])[ix]
        times=np.concatenate([np.where(seen,t,self.time),np.full(len(q),t)])[ix]
        rv=np.concatenate([revisit,np.zeros(len(q),bool)])[ix]
        self.z,self.last,self.travel,self.time=z,last,dist,times
        return i-last,travel-dist,t-times,rv

def test():
    h=History(.025); q=np.array([0j,1+0j]); a,_,_,r=h.step(q,0,0,0); assert not a.any() and not r.any()
    a,d,t,r=h.step(np.array([2+0j]),1,1,2); assert list(a)==[1,1,0] and list(d)==[1,1,0]
    a,d,t,r=h.step(np.array([.01+0j]),2,2,4); assert r.sum()==1 and a[0]==0 and a[-1]==1
    a,d,t,r=h.step(np.empty(0,complex),3,3,6); assert a.min()>=1
    assert not hits(q,np.empty(0,complex),.025).any()
    print('Retention reference self-tests passed')

def main():
    p=argparse.ArgumentParser(description=__doc__); g=p.add_mutually_exclusive_group(required=True)
    for k in ('self-test','smoke','full'):g.add_argument('--'+k,action='store_true')
    p.add_argument('--physical',type=Path); p.add_argument('--frames',type=int,default=20); p.add_argument('--budget',nargs='+',type=int,default=[16,32,48,64,120,256]); p.add_argument('--manifest',type=Path,default=Path('v92a_exploratory_frozen/manifest.json')); p.add_argument('--v96b',type=Path,default=Path(__file__).with_name('dwd_v96b.py')); p.add_argument('--out',type=Path); a=p.parse_args(); a.episodes=None
    test();
    if a.self_test:return
    require(a.frames>0 and len(set(a.budget))==len(a.budget) and all(16<=b<=1024 for b in a.budget),'Invalid arguments')
    src=a.v96b.resolve();sys.path.insert(0,str(src.parent));source=src.read_text(encoding='utf-8-sig');d=runpy.run_path(str(src),run_name='v101_parent')['update'].__globals__;d['self_test']();original=d['select'];eps=d['EPS']; selector=source[source.index('def select('):source.index('\ndef update(')];token='1/len(g)/len(groups)';require(selector.count(token)==1,'Selector mismatch');ns=dict(d);exec(compile(selector.replace(token,'1/len(support)'),str(src),'exec'),ns)
    families={'fourier':('fourier','fast'),'quadratic':('quadratic','one'),'cubic':('cubic','fast'),'bspline':('bspline','fast'),'fourier_adaptive':('fourier','adaptive'),'fourier_cost':('fourier','cost')};arms=[(f+'_'+w,f,w) for f in families for w in ('group','uniform')]+[('current_only','fourier_cost','group')]
    def update(name,f,w,parent,q,b):
        kind,mode=families[f];d['select']=ns['select'] if w=='uniform' else original
        try:return d['update'](d['EMPTY'] if name=='current_only' else parent,q,kind,b,mode)
        finally:d['select']=original
    hashes={str(x):sha(x) for x in (src,Path(__file__),d['REF_FILE'])}
    if a.physical:
        hashes[str(a.physical)]=sha(a.physical); rr=[json.loads(s) for s in a.physical.read_text(encoding='utf-8-sig').splitlines() if s.strip()];require(rr and all(y['timestamp_ns']>x['timestamp_ns'] for x,y in zip(rr,rr[1:])),'Invalid timestamps');rr=rr if a.full else rr[:a.frames];obs=[]
        for r in rr:
            x=np.asarray([pt for curve in r['curves_world_m'] for pt in curve],float).reshape(-1,2);obs.append((x[:,0]+1j*x[:,1],complex(*r['position_m']),(r['timestamp_ns']-rr[0]['timestamp_ns'])/1e9))
        def episodes():yield 'trial05','physical',obs
    else:
        ctx=runpy.run_path(str(src.with_name('dwd_v93a.py')),run_name='v94_context');ctx['configure']();v,c,frozen,seal=ctx['_context'](a.manifest);rows=d['select_rows'](frozen['episodes'],a);hashes[str(a.manifest)]=sha(a.manifest)
        def episodes():
            for row in rows:
                require(v.hash_tree(row['path'])==row['files'],'Dataset changed');e=v.load_episode(row,c);require(e.keys==row['windows'] and e.keys,'Window mismatch');stop=max(k[0] for k in e.keys);stop=stop if a.full else min(stop,a.frames);require(0<stop<=len(e.clouds),'Invalid prefix');yield row['episode'],row['layout'],[(np.asarray(e.clouds[i],complex).reshape(-1),complex(e.pos[i]),float('nan')) for i in range(stop)];require(v.hash_tree(row['path'])==row['files'],'Dataset changed')
    out=a.out or Path('v101_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out=out.resolve()
    if not a.physical:require(Path(frozen['root']).resolve() not in (out,*out.parents),'Output inside dataset')
    out.mkdir(parents=True,exist_ok=False);protocol=dict(status='running',reference='causal union of exact observed points; last refresh within EPS; not independent ground truth',visibility='not currently observed is not verified occlusion',distance='cumulative robot path length since last refresh',simulation_time='update age only; seconds unavailable',epsilon_m=float(eps),budgets=a.budget,source_hashes=hashes,storage='serialized packet only');(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    fields=['episode','layout','budget','frame','method','bytes','axis','bin','matched','support']; count=0
    try:
        with (out/'retention_frames.csv').open('x',newline='') as f:
            wr=csv.writer(f);wr.writerow(fields)
            for ep,layout,obs in episodes():
                for b in a.budget:
                    h=History(eps);states={n:d['EMPTY'] for n,_,_ in arms};travel=0.;prev=None
                    for i,(q,pos,t) in enumerate(obs):
                        require(np.isfinite(q).all() and np.isfinite(pos),'Invalid input');travel+=abs(pos-prev) if prev is not None else 0.;prev=pos
                        age,dist,seconds,revisit=h.step(q,i,travel,t);hist=age>0
                        bins=[('all','historical',hist),('all','current_or_refreshed',~hist),('all','revisit',revisit),('all','observed_union',np.ones(len(age),bool))]
                        for axis,values,edges in [('age_updates',age,[1,5,10,20,40,80,np.inf]),('path_m',dist,[0,.1,.25,.5,1,2,np.inf]),('age_seconds',seconds,[0,1,2,5,10,20,np.inf])]:
                            if axis=='age_seconds' and not a.physical:continue
                            for lo,hi in zip(edges,edges[1:]):bins.append((axis,f'{lo:g}-{hi:g}',hist&(values>=lo)&(values<hi)))
                        for name,fam,w in arms:
                            packet=update(name,fam,w,states[name],q,b);require(len(packet)<=b,'Budget violation');states[name]=packet;z=d['decode'](packet,families[fam][0],None);matched=hits(h.z,z,eps)
                            for axis,label,mask in bins:wr.writerow([ep,layout,b,i,name,len(packet),axis,label,int((matched&mask).sum()),int(mask.sum())]);count+=1
                    f.flush();print(ep,b,'B',len(obs),'frames complete',flush=True)
        df=pd.read_csv(out/'retention_frames.csv');require(len(df)==count,'Row mismatch');df['recall']=100*df.matched/df.support.replace(0,np.nan);keys=['episode','layout','budget','method','axis','bin'];ep=df.groupby(keys).agg(recall=('recall','mean'),support=('support','sum'),valid_frames=('recall','count'),bytes=('bytes','mean')).reset_index();ep.to_csv(out/'retention_episodes.csv',index=False);summary=ep.groupby(keys[2:]).agg(recall=('recall','mean'),episodes=('recall','count'),support=('support','sum'),bytes=('bytes','mean')).reset_index();summary.to_csv(out/'retention_summary.csv',index=False)
        require(all(sha(k)==v0 for k,v0 in hashes.items()),'Source changed');
        if not a.physical:v.verify_files(frozen['protected_hashes'])
        protocol.update(status='complete',rows=count,budget_violations=0);print(summary[(summary.axis=='all')&(summary.bin=='historical')].to_string(index=False));print('Saved',out)
    except BaseException as exc:protocol.update(status='failed',error=repr(exc));raise
    finally:(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
if __name__=='__main__':main()
