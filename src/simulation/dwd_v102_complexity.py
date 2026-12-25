"""Controlled synthetic geometry replay; requires original V96b and its dependencies."""
import argparse, hashlib, json, runpy, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

FAMILIES={'fourier':('fourier','fast'),'quadratic':('quadratic','one'),'cubic':('cubic','fast'),'bspline':('bspline','fast'),'fourier_adaptive':('fourier','adaptive'),'fourier_cost':('fourier','cost')}
SHAPES=('straight','smooth','corner','irregular','disconnected')
DENSITIES=('uniform','nonuniform','clustered','sparse')
ARMS=[(f,w) for f in FAMILIES for w in ('group','uniform')]+[('current_only','group')]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def xy(z): return np.column_stack((z.real,z.imag))
def hits(a,b,eps):
    return cKDTree(xy(b)).query(xy(a))[0]<=eps if len(b) else np.zeros(len(a),bool)
def mean(a): return float(np.mean(a)*100) if len(a) else np.nan

def curve(shape,t):
    y={'straight':lambda:0*t,'smooth':lambda:.16*np.sin(2*np.pi*t),'corner':lambda:.5*np.abs(t-.5),'irregular':lambda:.09*np.sin(6*np.pi*t)+.035*np.sin(14*np.pi*t),'disconnected':lambda:.18*(t>.5)}[shape]()
    return 1.6*t+1j*y

def sequence(shape,density,seed,frames):
    rng=np.random.default_rng(seed)
    # Arc-length parameterization on each connected component.
    parts=[(0,.44),(.56,1)] if shape=='disconnected' else [(0,1)]
    dense=[]
    for lo,hi in parts:
        z=curve(shape,np.linspace(lo,hi,4001)); s=np.r_[0,np.cumsum(abs(np.diff(z)))]; u=np.linspace(0,s[-1],int(np.ceil(s[-1]/.002))+1)
        dense.append(np.interp(u,s,z.real)+1j*np.interp(u,s,z.imag))
    world=np.concatenate(dense)
    for i in range(frames):
        center=.15+1.3*i/max(1,frames-1)
        ref=world[abs(world.real-center)<=.22]
        n=32 if density!='sparse' else 12
        # Equal sample count for first three conditions; sparse changes count.
        # Sampling from common dense arc-length reference, endpoints retained.
        u=np.linspace(0,1,n)
        if density=='nonuniform': u=u**2
        if density=='clustered': u=np.sort(np.r_[0,1,np.clip(rng.normal(.5,.12,n-2),0,1)])
        q=ref[np.rint(u*(len(ref)-1)).astype(int)] if len(ref) else ref
        yield q,ref

def main():
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group();g.add_argument('--smoke',action='store_true');g.add_argument('--full',action='store_true');p.add_argument('--v96b',type=Path,default=Path(__file__).with_name('dwd_v96b.py'));p.add_argument('--out',type=Path);p.add_argument('--budget',nargs='+',type=int);p.add_argument('--frames',type=int);p.add_argument('--seeds',nargs='+',type=int);a=p.parse_args()
    budgets=a.budget or ([16,32,48,64,120,256] if a.full else [32,64]); frames=a.frames or (32 if a.full else 8); seeds=a.seeds or ([1,42,7777] if a.full else [42]); shapes=SHAPES if a.full else ('straight','irregular'); densities=DENSITIES if a.full else ('uniform','clustered')
    assert frames>=2 and all(16<=b<=1024 for b in budgets)
    src=a.v96b.resolve(); sys.path.insert(0,str(src.parent)); source=src.read_text(encoding='utf-8-sig'); d=runpy.run_path(str(src),run_name='v102_parent')['update'].__globals__;d['self_test'](); original=d['select']; eps=d['EPS']; selector=source[source.index('def select('):source.index('\ndef update(')]; token='1/len(g)/len(groups)'; assert selector.count(token)==1,'Selector mismatch'; ns=dict(d);exec(compile(selector.replace(token,'1/len(support)'),str(src),'exec'),ns)
    hashes={str(x):sha(x) for x in (src,Path(__file__),d['REF_FILE'])};out=a.out or Path('v102_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for shape in shapes:
      for seed in seeds:
        reference=[r for q,r in sequence(shape,'uniform',seed,frames)]
        for density in densities:
          seq=list(sequence(shape,density,seed,frames)); assert all(np.array_equal(r,s) for (_,r),s in zip(seq,reference)); assert all(np.isin(q,r).all() for q,r in seq)
          for b in budgets:
            packets={arm:d['EMPTY'] for arm in ARMS};old=np.array([],complex)
            for i,(q,r) in enumerate(seq):
              union=np.unique(np.r_[old,r]); hist=union[~hits(union,r,eps)]
              order=ARMS[i%len(ARMS):]+ARMS[:i%len(ARMS)]
              for f,w in order:
                kind,mode=FAMILIES['fourier_cost' if f=='current_only' else f];parent=d['EMPTY'] if f=='current_only' else packets[f,w];d['select']=ns['select'] if w=='uniform' else original
                try:
                    start=time.perf_counter_ns();packet=d['update'](parent,q,kind,b,mode);ms=(time.perf_counter_ns()-start)/1e6
                finally:d['select']=original
                assert len(packet)<=b;packets[f,w]=packet;z=d['decode'](packet,kind,None);precision=mean(hits(z,union,eps)) if len(z) else 0.;recall=mean(hits(union,z,eps));f1=2*precision*recall/(precision+recall) if precision+recall>0 else 0.
                rows.append(dict(shape=shape,density=density,seed=seed,budget=b,frame=i,method=f,weight=w,f1=f1,historical=mean(hits(hist,z,eps)),current=mean(hits(r,z,eps)),bytes=len(packet),ms=ms,samples=len(q),unique_samples=len(np.unique(q)),quantized_samples=len(np.unique(np.rint(xy(q)*100),axis=0)),records=len(d['parse'](packet,kind))))
              old=union
            print(shape,density,seed,b,'complete',flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'frames.csv',index=False);keys=['shape','density','budget','method','weight'];metrics=['f1','historical','current','bytes','ms','samples','unique_samples','quantized_samples','records'];ep=df.groupby(keys+['seed'])[metrics].mean().reset_index();ep.to_csv(out/'episodes.csv',index=False);summary=ep.groupby(keys)[metrics].mean().reset_index();summary.to_csv(out/'summary.csv',index=False)
    paired=ep[ep.method!='current_only'].pivot(index=['shape','density','budget','method','seed'],columns='weight',values=['historical','current','f1','bytes']);delta=paired.xs('uniform',axis=1,level=1)-paired.xs('group',axis=1,level=1);delta.reset_index().to_csv(out/'weighting_gains.csv',index=False)
    assert all(sha(x)==h for x,h in hashes.items());(out/'protocol.json').write_text(json.dumps(dict(hashes=hashes,budgets=budgets,frames=frames,seeds=seeds,shapes=shapes,densities=densities,epsilon_m=eps,reference='dense synthetic visible geometry union, evaluation only',timing='single update, rotated arm order',rows=len(df),limitations='Synthetic open-loop sweep, not physical validation; records are not subdivision counts; seeds only change clustered sampling.'),indent=2));print(summary.to_string(index=False));print('Saved',out.resolve())
if __name__=='__main__':main()
