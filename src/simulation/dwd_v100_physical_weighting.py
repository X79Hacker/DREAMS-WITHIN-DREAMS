"""Matched weighting audit using V96b fast candidate generation for each curve family.
Run beside unmodified V96b/V94a/V93a. Observed history only.
"""
import argparse, hashlib, json, runpy, time, csv
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description='Physical matched weighting audit; observed history only')
    p.add_argument('--v96b',type=Path,required=True)
    p.add_argument('--observations',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',type=int)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--budget',nargs='+',type=int,default=[16,24,32,48,64,80,96,120])
    a=p.parse_args()
    require(a.repeats>0 and (a.frames is None or a.frames>0) and len(set(a.budget))==len(a.budget) and all(16<=b<=1024 for b in a.budget),'Invalid arguments')
    import sys
    sys.path.insert(0,str(a.v96b.resolve().parent))
    src=a.v96b.resolve(); source=src.read_text(encoding='utf-8-sig')
    d=runpy.run_path(str(src),run_name='v99_parent')['update'].__globals__
    d['self_test'](); original=d['select']; ref=d['ref']
    selector=source[source.index('def select('):source.index('\ndef update(')]
    token='1/len(g)/len(groups)'; require(selector.count(token)==1,'Selector mismatch')
    ns=dict(d); exec(compile(selector.replace(token,'1/len(support)'),str(src),'exec'),ns); uniform=ns['select']
    families={'fourier':('fourier','fast'),'quadratic':('quadratic','one'),'cubic':('cubic','fast'),'bspline':('bspline','fast'),'fourier_adaptive':('fourier','adaptive'),'fourier_cost':('fourier','cost')}
    arms=[(name+'_'+w,name,w) for name in families for w in ('group','uniform')]
    def update(f,w,parent,q,b):
        kind,mode=families[f]; d['select']=uniform if w=='uniform' else original
        try:return d['update'](parent,q,kind,b,mode)
        finally:d['select']=original
    t=np.linspace(0,1,51); qs=[t+.1j*np.sin(np.pi*t),t+.2j,t[:0],np.array([.1+.2j])]
    for b in a.budget:
        for name,f,w in arms:
            parent=d['EMPTY']; kind,_=families[f]
            for q in qs:
                packet=update(f,w,parent,q,b)
                require(len(packet)<=b and packet==update(f,w,parent,q,b),'Cap/determinism failure '+name)
                require(np.isfinite(d['decode'](packet,kind,None)).all(),'Decode failure')
                if not len(q):require(packet==parent,'Empty update changed packet')
                if w=='group' and f in ('fourier','quadratic','cubic','bspline'):
                    require(packet==ref.update(parent,q,kind,b),'Original codec parity failure '+name)
                parent=packet
    print('Synthetic checks passed at every requested budget',flush=True)
    import dwd_v89a as m
    rows=[json.loads(l) for l in a.observations.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
    require(rows and all(b['timestamp_ns']>r['timestamp_ns'] for r,b in zip(rows,rows[1:])),'Invalid timestamps')
    rows=rows[:a.frames]; obs=[]
    for r in rows:
        xy=np.asarray([pt for curve in r['curves_world_m'] for pt in curve],float).reshape(-1,2)
        require(np.isfinite(xy).all(),'Nonfinite observation')
        obs.append((r['frame'],xy[:,0]+1j*xy[:,1]))
    require(len(set(f for f,q in obs))==len(obs),'Duplicate frames')
    hashes={str(x):sha(x) for x in (src,a.observations,Path(__file__),d['REF_FILE'],Path(m.__file__))}
    a.out.mkdir(parents=True,exist_ok=False)
    protocol=dict(status='running',scope='Single physical sequence; observed history only, not independent ground truth',budgets=a.budget,frames=len(obs),arms=arms,repeats=a.repeats,source_hashes=hashes,storage='serialized packet only',epsilon_m=float(d['EPS']))
    def save(): (a.out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    save(); count=0
    try:
        fields=['budget','frame','method','family','weighting','F1','history_recall','bytes','ms','packet_sha256']
        with (a.out/'frames.csv').open('x',newline='',encoding='utf8') as file:
            writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader()
            for b in a.budget:
                states={n:d['EMPTY'] for n,f,w in arms};old=d['ZERO']
                for i,(frame,q) in enumerate(obs):
                    scores=d['FrameScores'](old,q);times={n:[] for n,f,w in arms};packets={}
                    for rep in range(a.repeats):
                        shift=(i+rep)%len(arms)
                        for name,f,w in arms[shift:]+arms[:shift]:
                            start=time.perf_counter_ns();packet=update(f,w,states[name],q,b);times[name].append((time.perf_counter_ns()-start)/1e6)
                            require(len(packet)<=b,'Byte cap violation')
                            require(name not in packets or packets[name]==packet,'Nondeterministic packet');packets[name]=packet
                    for name,f,w in arms:
                        packet=packets[name];kind,_=families[f]
                        if w=='group' and f in ('fourier','quadratic','cubic','bspline'):require(packet==ref.update(states[name],q,kind,b),'Original codec parity drift '+name)
                        states[name]=packet;F,H=scores.score(packet,kind,m)
                        writer.writerow(dict(budget=b,frame=frame,method=name,family=f,weighting=w,F1=F,history_recall=H,bytes=len(packet),ms=np.median(times[name]),packet_sha256=hashlib.sha256(packet).hexdigest()));count+=1
                    old=scores.raw
                file.flush();print(b,'B complete:',len(obs),'frames',flush=True)
        df=pd.read_csv(a.out/'frames.csv');require(len(df)==count==len(obs)*len(arms)*len(a.budget) and not df.duplicated(['budget','frame','method']).any(),'Record mismatch')
        summary=df.groupby(['budget','family','weighting']).agg(F1=('F1','mean'),history_recall=('history_recall','mean'),bytes=('bytes','mean'),ms=('ms','mean'),HR_samples=('history_recall','count'))
        summary.to_csv(a.out/'summary.csv');wide=summary.unstack('weighting');delta=wide.xs('uniform',axis=1,level=1)-wide.xs('group',axis=1,level=1);delta.to_csv(a.out/'weighting_gains.csv')
        require(all(sha(k)==h for k,h in hashes.items()),'Source changed');protocol.update(status='complete',records=count,budget_violations=0);print(summary.to_string());print('Saved',a.out)
    except BaseException as exc:protocol.update(status='failed',error=repr(exc));raise
    finally:save()
if __name__=='__main__':main()
