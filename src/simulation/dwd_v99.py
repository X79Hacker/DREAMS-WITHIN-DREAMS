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
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    for x in ('self-test','smoke','full'): g.add_argument('--'+x,action='store_true')
    p.add_argument('--frames',type=int,default=20)
    p.add_argument('--budget',nargs='+',type=int,default=[32,48,64,80,96,120])
    p.add_argument('--manifest',type=Path,default=Path('v92a_exploratory_frozen/manifest.json'))
    p.add_argument('--repeats',type=int,default=1)
    a=p.parse_args(); a.episodes=None
    require(a.frames>0 and a.repeats>0 and len(set(a.budget))==len(a.budget) and all(16<=b<=1024 for b in a.budget),'Invalid arguments')
    src=Path(__file__).resolve().with_name('dwd_v96b.py'); source=src.read_text(encoding='utf-8-sig')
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
    if a.self_test:return
    ctx=runpy.run_path(str(src.with_name('dwd_v93a.py')),run_name='v94_context');ctx['configure']();v,c,frozen,seal=ctx['_context'](a.manifest)
    rows=d['select_rows'](frozen['episodes'],a)
    hashes={str(x):sha(x) for x in (src,Path(__file__),d['REF_FILE'],src.with_name('dwd_v93a.py'))}
    out=Path('v99_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve();require(Path(frozen['root']).resolve() not in out.parents,'Output inside dataset');out.mkdir()
    protocol=dict(status='running',scope='exploratory observed-history only',manifest_sha256=seal,budgets=a.budget,arms=arms,source_hashes=hashes,repeats=a.repeats,mode='full' if a.full else 'smoke',storage='serialized packet only',weighting='equal group vs equal support sample; duplicate support across groups retained',baseline='V96b fast generation; exact original packet parity checked per group baseline update')
    def save(): (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    save();count=0
    try:
        fields=['episode','layout','budget','frame','method','family','weighting','F1','history_recall','bytes','ms','packet_sha256']
        with (out/'frames.csv').open('x',newline='',encoding='utf8') as file:
            writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader()
            for idx,row in enumerate(rows):
                require(v.hash_tree(row['path'])==row['files'],'Dataset changed');e=v.load_episode(row,c);require(e.keys==row['windows'] and e.keys,'Window mismatch');stop=max(k[0] for k in e.keys);stop=stop if a.full else min(stop,a.frames);require(0<stop<=len(e.clouds),'Invalid prefix')
                for b in a.budget:
                    states={n:d['EMPTY'] for n,f,w in arms};old=d['ZERO']
                    for i in range(stop):
                        q=np.asarray(e.clouds[i],complex).reshape(-1);require(np.isfinite(q).all(),'Invalid observation');scores=d['FrameScores'](old,q);shift=(i+idx)%len(arms)
                        for name,f,w in arms[shift:]+arms[:shift]:
                            parent=states[name];times=[];packet=None
                            for _ in range(a.repeats):
                                start=time.perf_counter_ns();result=update(f,w,parent,q,b);times.append((time.perf_counter_ns()-start)/1e6);require(packet is None or result==packet,'Nondeterministic');packet=result
                            require(len(packet)<=b,'Byte cap violation');kind,_=families[f]
                            if w=='group' and f in ('fourier','quadratic','cubic','bspline'):require(packet==ref.update(parent,q,kind,b),'Original codec parity drift '+name)
                            states[name]=packet;F,H=scores.score(packet,kind,c.m)
                            writer.writerow(dict(episode=row['episode'],layout=row['layout'],budget=b,frame=i,method=name,family=f,weighting=w,F1=F,history_recall=H,bytes=len(packet),ms=np.median(times),packet_sha256=hashlib.sha256(packet).hexdigest()));count+=1
                        old=scores.raw
                    file.flush();print(row['episode'],b,stop,'frames complete',flush=True)
                require(v.hash_tree(row['path'])==row['files'],'Dataset changed during run')
        df=pd.read_csv(out/'frames.csv');require(len(df)==count and not df.duplicated(['episode','budget','frame','method']).any(),'Record mismatch');require(df.groupby(['episode','budget','frame']).method.nunique().eq(len(arms)).all(),'Missing arm')
        ep=df.groupby(['episode','layout','budget','family','weighting']).agg(F1=('F1','mean'),history_recall=('history_recall','mean'),bytes=('bytes','mean'),ms=('ms','median')).reset_index();ep.to_csv(out/'episodes.csv',index=False)
        metrics=['F1','history_recall','bytes','ms'];summary=ep.groupby(['budget','family','weighting'])[metrics].mean();summary.to_csv(out/'summary.csv');ep.groupby(['layout','budget','family','weighting'])[metrics].mean().to_csv(out/'layout_summary.csv')
        wide=ep.pivot(index=['episode','layout','budget','family'],columns='weighting',values=metrics);delta=wide.xs('uniform',axis=1,level=1)-wide.xs('group',axis=1,level=1);delta.to_csv(out/'paired_episode_deltas.csv');delta.groupby(['budget','family']).mean().to_csv(out/'weighting_gains.csv')
        v.verify_files(frozen['protected_hashes']);require(v.sha(a.manifest)==seal and all(sha(k)==h for k,h in hashes.items()),'Source or manifest changed');protocol.update(status='complete',rows=count,budget_violations=0);print(summary.to_string());print('Saved',out)
    except BaseException as exc:protocol.update(status='failed',error=repr(exc));raise
    finally:save()
if __name__=='__main__':main()
