"""V94a exploratory observed-history smoke: matched curve codecs, no training.
Run beside V93a and its frozen dependencies. Not a future-view benchmark.
"""
import argparse, csv, json, struct, time, runpy
from pathlib import Path
from datetime import datetime
import numpy as np
from scipy.interpolate import BSpline
from scipy.special import comb
from scipy.spatial import cKDTree

EPS=.025
STEP=.0125
EMPTY=bytes(6)
KINDS=('fourier','quadratic','cubic','bspline')
def xy(z):
    return np.column_stack((z.real,z.imag))
def dist(a,b):
    return cKDTree(xy(b)).query(xy(a))[0] if len(b) else np.full(len(a),np.inf)
def basis(kind,k,t):
    if not k:return np.empty((len(t),0))
    if kind=='fourier':return np.sin(np.pi*t[:,None]*np.arange(1,k+1))
    n=k+2
    if kind in ('quadratic','cubic'):
        j=np.arange(1,n-1); d=n-1
        return comb(d,j)*t[:,None]**j*(1-t[:,None])**(d-j)
    d=min(3,n-1)
    knots=np.r_[np.zeros(d+1),np.arange(1,n-d)/(n-d),np.ones(d+1)]
    return BSpline(knots,np.eye(n),d)(t)[:,1:-1]
def decode_curve(kind,a,b,c):
    k=len(c)
    # derivative bound for endpoint residual basis
    if kind=='fourier': bound=abs(b-a)+np.pi*np.sum(np.arange(1,k+1)*abs(c))
    elif not k:bound=abs(b-a)
    elif kind=='bspline':bound=abs(b-a)+2*min(3,k+1)*max(1,k+2-min(3,k+1))*max(abs(c))
    else:bound=abs(b-a)+2*(k+1)*max(abs(c))
    t=np.linspace(0,1,max(1,int(np.ceil(bound/STEP)))+1) if bound else np.array([0.])
    return a+(b-a)*t+basis(kind,k,t)@c
def pack(q,k,origin,kind):
    a,b=q[0],q[-1]
    flag=15 if len(q)==1 else k
    av,bv=np.rint(xy(np.array([a,b]))*100).astype(int)
    chunks=[]
    def add(v,base,bit):
        nonlocal flag
        delta=v-base
        if np.all((delta>=-128)&(delta<=127)):chunks.append(delta.astype('i1').tobytes())
        else:flag|=bit;chunks.append(v.astype('<i2').tobytes())
    add(av,origin,16)
    if flag&15==15:return bytes([flag])+b''.join(chunks),np.array([complex(*av)*.01])
    add(bv,av,32)
    c=np.empty(0,complex)
    if k:
        t=np.r_[0,np.cumsum(abs(np.diff(q)))];t/=t[-1]
        c=np.linalg.lstsq(basis(kind,k,t),q-a-(b-a)*t,rcond=1e-6)[0]
        v=np.rint(xy(c)*100)
        if not np.isfinite(v).all() or np.any(abs(v)>32767):return None,None
        v=v.astype(int);add(v,0,64);c=(v[:,0]+1j*v[:,1])*.01
    # Shared derivative RMS guard, evaluated numerically for polynomial bases.
    if k:
        if kind=='fourier': rms=np.sqrt(abs(b-a)**2+.5*np.sum((np.pi*np.arange(1,k+1)*abs(c))**2))
        else:
            t=np.linspace(0,1,129); z=a+(b-a)*t+basis(kind,k,t)@c
            rms=np.sqrt(np.mean(abs(np.diff(z)*128)**2))
        if rms>1.5*abs(np.diff(q)).sum()+.015:return None,None
    return bytes([flag])+b''.join(chunks),decode_curve(kind,complex(*av)*.01,complex(*bv)*.01,c)
def records(p,kind):
    n,ox,oy=struct.unpack_from('<Hhh',p);off=6;out=[]
    def read(w,count):
        nonlocal off
        v=np.frombuffer(p,dtype='<i2' if w else 'i1',count=count,offset=off).astype(int)
        off+=count*(2 if w else 1);return v
    for _ in range(n):
        start=off;f=p[off];off+=1;k=f&15
        a=read(f&16,2)+(0 if f&16 else np.array([ox,oy]))
        if k==15:z=np.array([complex(*a)*.01])
        else:
            b=read(f&32,2)+(0 if f&32 else a)
            c=read(f&64,2*k).reshape(-1,2)
            z=decode_curve(kind,complex(*a)*.01,complex(*b)*.01,(c[:,0]+1j*c[:,1])*.01)
        out.append((p[start:off],z))
    assert off==len(p)
    return out
def decode(p,kind):
    rr=records(p,kind)
    return np.concatenate([z for _,z in rr]) if rr else np.empty(0,complex)
def chains(q):
    a=np.unique(np.rint(xy(q)*100).astype(int),axis=0)
    assert np.all((a>=-32768)&(a<=32767))
    z=(a[:,0]+1j*a[:,1])*.01
    adj=cKDTree(a).query_ball_point(a,7.5); unused=np.ones(len(z),bool);out=[]
    for i in range(len(z)):
        if not unused[i]:continue
        ids=[i];unused[i]=False
        while True:
            j=ids[-1];cand=[k for k in adj[j] if unused[k]]
            if not cand:break
            k=min(cand,key=lambda k:(abs(z[k]-z[j]),k));ids.append(k);unused[k]=False
        out.append(z[ids])
    return sorted(out,key=lambda q:(-abs(np.diff(q)).sum(),-len(q),q[0].real,q[0].imag))
def cells(z):
    return np.unique(np.rint(xy(z)*100).astype(int),axis=0)*.01
def update(p,q,kind,budget):
    if not len(q):return p
    old=records(p,kind); prior=decode(p,kind)
    origin=np.array(struct.unpack_from('<Hhh',p)[1:]) if old else np.rint(xy(q).mean(0)*100).astype(int)
    cand=[]
    def fit(c):
        cap={'quadratic':1,'cubic':2,'fourier':6,'bspline':6}[kind]
        for k in range(max(0,min(cap,len(c)-2))+1):
            raw,z=pack(c,k,origin,kind)
            if raw is not None and max(dist(z,c).max(),dist(c,z).max())<=EPS:
                cand.append((raw,z));return
        j=len(c)//2
        if len(c)>1:fit(c[:j+1] if len(c)>2 else c[:j]);fit(c[j:])
        else:raise RuntimeError('Singleton fit failed')
    for c in chains(q):fit(c)
    cand+=old
    groups=[cells(z) for z in (prior,q) if len(z)]
    ref=np.concatenate(groups);weights=np.concatenate([np.full(len(g),1/len(g)/len(groups)) for g in groups])
    tree=cKDTree(ref); masks=[]
    for raw,z in cand:
        masks.append(np.unique([i for h in tree.query_ball_point(xy(z),EPS) for i in h]).astype(int))
    covered=np.zeros(len(ref),bool);chosen=[];used=6;remaining=list(range(len(cand)))
    while remaining:
        best=None
        for i in remaining:
            raw,z=cand[i]
            if used+len(raw)>budget:continue
            ids=masks[i];gain=float(weights[ids[~covered[ids]]].sum())
            key=(gain/len(raw),gain,-len(raw),-i)
            if gain>1e-12 and (best is None or key>best[0]):best=(key,i)
        if best is None:break
        i=best[1];remaining.remove(i);raw=cand[i][0];chosen.append(raw);used+=len(raw);covered[masks[i]]=True
    result=struct.pack('<Hhh',len(chosen),*origin)+b''.join(chosen)
    assert len(result)<=budget
    records(result,kind)
    return result
def self_test():
    t=np.linspace(0,1,101)
    for kind in KINDS:
        for budget in (120,256,512):
            p=EMPTY
            for q in (t+.12j*np.sin(np.pi*t),t+1j,t+.02j):
                r=update(p,q,kind,budget)
                assert r==update(p,q,kind,budget) and len(r)<=budget
                assert np.isfinite(decode(r,kind)).all() and update(r,np.empty(0,complex),kind,budget)==r
                p=r
    print('PASS: synthetic codec, deterministic recurrence, byte caps, empty update')
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--frames',type=int,default=20)
    ap.add_argument('--episodes',nargs='+',default=['mi3wxp','qwy1wx','gwgeti','whban8'])
    ap.add_argument('--budget',type=int,nargs='+',default=[120,256,512],choices=[120,256,512])
    ap.add_argument('--manifest',type=Path,default=Path('v92a_exploratory_frozen/manifest.json'))
    a=ap.parse_args()
    if a.self_test:self_test();return
    assert a.frames>0
    # Use existing sealed context without importing this runner as a project module.
    r=runpy.run_path('dwd_v93a.py',run_name='v94_context')
    r['configure']()
    v,c,frozen,sha=r['_context'](a.manifest)
    m=r['m']
    selected=[row for row in frozen['episodes'] if any(row['episode'].endswith(k) for k in a.episodes)]
    assert selected,'No matching episodes'
    out=Path('v94a_smoke_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    rows=[]
    for row in selected:
        assert v.hash_tree(row['path'])==row['files']
        e=v.load_episode(row,c);assert e.keys==row['windows']
        for budget in a.budget:
            v.setup_budget(m,budget)
            methods=list(KINDS)+['distance','polyline']
            states={k:EMPTY if k in KINDS else bytes(2) for k in methods}
            hist=[]
            for i in range(min(a.frames,max(k[0] for k in e.keys))):
                q=np.asarray(e.clouds[i],complex).reshape(-1);assert np.isfinite(q).all()
                old=np.unique(np.concatenate(hist)) if hist else np.empty(0,complex)
                historical=old[dist(old,q)>EPS];raw=np.unique(np.r_[old,q])
                order=methods[i%len(methods):]+methods[:i%len(methods)]
                for k in order:
                    start=time.perf_counter_ns()
                    p=update(states[k],q,k,budget) if k in KINDS else v.packet_update(c,k,states[k],q,e.pos[i],e.yaw[i])
                    ms=(time.perf_counter_ns()-start)/1e6
                    assert len(p)<=budget;states[k]=p
                    z=decode(p,k) if k in KINDS else m.poly_decode(p)
                    prec=np.mean(dist(z,raw)<=EPS) if len(z) else 0.
                    rec=np.mean(dist(raw,z)<=EPS) if len(raw) else np.nan
                    f1=2*prec*rec/(prec+rec) if prec+rec>0 else (0. if len(raw) else np.nan)
                    hr=np.mean(dist(historical,z)<=EPS) if len(historical) else np.nan
                    rows.append(dict(episode=row['episode'],budget=budget,frame=i,method=k,bytes=len(p),ms=ms,F1=100*f1,history_recall=100*hr))
                hist.append(q.copy())
            print(row['episode'],budget,'complete',flush=True)
        assert v.hash_tree(row['path'])==row['files']
    v.verify_files(frozen['protected_hashes']);assert v.sha(a.manifest)==sha
    assert rows
    with (out/'frames.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    import pandas as pd
    df=pd.DataFrame(rows)
    ep=df.groupby(['budget','method','episode']).agg(F1=('F1','mean'),history_recall=('history_recall','mean'),bytes=('bytes','mean'),ms=('ms','median')).reset_index()
    ep.to_csv(out/'episodes.csv',index=False)
    summary=ep.groupby(['budget','method']).mean(numeric_only=True)
    summary.to_csv(out/'summary.csv');print(summary.round(3).to_string())
    (out/'protocol.json').write_text(json.dumps(dict(scope='exploratory observed-history only',manifest_sha256=sha,frames=a.frames,curve_selector='matched nominal greedy; not V93a robust refinement',budgets=a.budget),indent=2))
    print('Saved',out)
if __name__=='__main__':main()
