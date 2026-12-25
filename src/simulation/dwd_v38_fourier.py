"""V38A. Open-curve spatial memory, validation only, no neural training.
Run in the V31A project. Uses its flat ground, simulator history and command
projection assumptions. No future labels in the archive or pose prediction.
Payload bytes cover archived geometry only. Timing covers decoding only.
"""
import hashlib
import argparse,json,time
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.fft import dct,idct
from scipy.interpolate import make_interp_spline
from scipy.spatial import cKDTree
import dwd_v31a as v

METHODS=('fourier','dct','spline','linear')
def paths3d(paths,c,limit):
    # Preserve order in the VISOMETRA open paths. Never join separate runs.
    w,h,fx,fy,cx,cy,f,l,m,plane=c
    for path in paths:
        x,y=path.real,path.imag
        z=fy*(m-plane)/np.maximum(y-cy,1.e-8)
        good=(x>=0)&(x<w)&(y>cy)&(y<h)&(z>.05)&(z<=limit)
        ids=np.flatnonzero(good)
        for ix in np.split(ids,np.flatnonzero(np.diff(ids)>1)+1):
            if len(ix)<2: continue
            a=complex(f,l)+z[ix]*(1-1j*(x[ix]-cx)/fx)
            s=np.r_[0.,np.cumsum(np.abs(np.diff(a)))]
            if s[-1]<.005: continue
            n=int(np.clip(np.ceil(s[-1]/.005)+1,2,4096))
            yield np.interp(np.linspace(0,s[-1],n),s,a)

def encode(a,method,k):
    n=len(a)
    b=2*k+3
    if method=='raw' or n<=b:
        return n,'raw',a.astype('complex64')
    if method=='fourier':
        # Subtract endpoint trend so the residual is periodic at the seam.
        r=a-np.linspace(a[0],a[-1],n)
        f=np.fft.fft(r[:-1],norm='forward')
        data=np.r_[a[0],a[-1],f[:k+1],f[-k:]]
    elif method=='dct':
        data=dct(a,norm='ortho')[:b]
    elif method in ('spline','linear'):
        data=np.interp(np.linspace(0,n-1,b),np.arange(n),a)
    else: raise ValueError(method)
    return n,method,data.astype('complex64')

def decode(record):
    n,name,q=record
    if name=='raw': return q.astype(complex)
    if name=='fourier':
        k=(len(q)-3)//2
        f=np.zeros(n-1,complex)
        f[:k+1]=q[2:k+3]
        f[-k:]=q[-k:]
        a=np.fft.ifft(f,norm='forward')
        return np.linspace(complex(q[0]),complex(q[1]),n)+np.r_[a,a[0]]
    if name=='dct': return idct(q.astype(complex),n=n,norm='ortho')
    x=np.linspace(0,1,len(q))
    t=np.linspace(0,1,n)
    if name=='linear': return np.interp(t,x,q)
    return make_interp_spline(x,q,k=3)(t)

def xy(a): return np.c_[a.real,a.imag]

def archive(lines,methods):
    result={}
    for name,k in methods:
        coded=[encode(a,name,k) for a in lines]
        # 8-byte header per segment (sample count, coefficient count, codec).
        size=sum(8+r[2].nbytes for r in coded)
        start=time.perf_counter()
        a=[decode(r) for r in coded]
        ms=(time.perf_counter()-start)*1000
        result[name+str(k) if k else name]=(np.concatenate(a) if a else np.empty(0,complex),size,ms)
    return result

def episode(row,read,meta,source,args):
    d=audit.session(row.episode,read,row.telemetry_sha256)
    with np.load(source/row.telemetry_sha256/'data.npz',allow_pickle=False) as f:
        if not bool(f['enabled']): raise ValueError('Geometry disabled')
        past,future=f['past'],f['future']
    c=warp.camera(read)
    if tuple(c[:2])!=(1920,1080): raise ValueError('Expected HD camera')
    t=d.sim_time_s.to_numpy(float)
    if np.any(np.diff(t)<0): raise ValueError('Time order')
    names=d.image.astype(str).tolist()
    curves=audit.curves_for(read,set(names))
    pos,theta=warp.v16.v11.estimated_trajectory(d,meta['calibration_forward'],meta['calibration_turn'])
    yaw=np.deg2rad(d.gt_yaw_deg.to_numpy(float))
    eligible=[]
    for i,tail in enumerate(past):
        a=int(tail[-1])
        wanted=t[a]-np.array([3.8,2.8,1.8,1.2])
        if wanted[0]<t[0]-1e-6: continue
        ids=np.array([audit.V.nearest_index(t,q) for q in wanted])
        if np.max(np.abs(t[ids]-wanted))>.15 or np.any(np.diff(t[np.r_[ids,tail]])<=0): continue
        eligible.append((a,i))
    if not eligible: return []
    methods=[('raw',0)]+[(m,k) for k in args.k for m in METHODS]
    def points(n):
        return audit.points(np.asarray(audit.draw(curves.get(names[n],[]),1920))>0)
    frames={a for a,_ in eligible}
    keys=set()
    next_t=t[0]
    for n in range(max(frames)+1):
        if t[n]>=next_t:
            keys.add(n)
            next_t=t[n]+args.interval-1e-6
    local={n:v.lift(points(n),c,6.) for n in range(max(frames)+1)}
    segments={n:list(paths3d(curves.get(names[n],[]),c,6.)) for n in keys}
    refs={int(j):points(j) for _,i in eligible for j in future[i,1:]}
    rows=[]
    for level in args.noise:
        obs=perturb(d,row.telemetry_sha256,level,1)
        body=obs.gt_x_m.to_numpy(float)+1j*obs.gt_y_m.to_numpy(float)
        heading=np.deg2rad(obs.gt_yaw_deg.to_numpy(float))
        memory=v.Map(.005)
        history=[]
        n=0
        for anchor,i in sorted(eligible):
            while n<=anchor:
                latest=memory.add(body[n]+np.exp(1j*heading[n])*local[n],t[n])
                n+=1
            while len(history)<len(keys):
                j=sorted(keys)[len(history)]
                if j>=anchor: break
                lines=[body[j]+np.exp(1j*heading[j])*a for a in segments[j]]
                history.append((j,archive(lines,methods)))
            if not history: continue
            rot=np.exp(-1j*heading[anchor])
            cur=(latest-body[anchor])*rot
            cur=cur[np.abs(cur)<=6.]
            full=memory.read(body[anchor],heading[anchor],t[anchor],6.)[0]
            maps={'current':(cur,0,0.,np.nan),'persistent':(full,np.nan,np.nan,np.nan)}
            active=[a for j,a in history if t[anchor]-t[j]>=args.min_age]
            if not active: continue
            for name in active[0]:
                cloud=np.concatenate([a[name][0] for a in active])
                if name=='raw': raw=cloud
                error=np.mean(np.abs(cloud-raw))*1000 if len(cloud) else np.nan
                rel=(cloud-body[anchor])*rot
                maps[name]=(np.r_[cur,rel[np.abs(rel)<=6.]],sum(a[name][1] for a in active),
                            sum(a[name][2] for a in active),error)
            for k,j in enumerate(future[i]):
                if k==0: continue
                if j<=anchor: raise ValueError('Forecast index')
                ref=refs[j]
                if not len(ref): continue
                move=(pos[j]-pos[anchor])*np.exp(-1j*theta[anchor])
                angle=theta[j]-theta[anchor]
                turn='sharp' if abs(np.rad2deg(np.angle(np.exp(1j*(yaw[j]-yaw[anchor])))))>=15 else 'other'
                tree=cKDTree(ref)
                for name,(z,size,ms,err) in maps.items():
                    mask=v.render(z,c,move,angle)
                    rows.append(dict(episode=row.episode,window=i,noise=level,turn=turn,
                        horizon_s=round(float(warp.HORIZONS[k]),2),method=name,
                        archive_bytes=size,decode_ms=ms,reconstruction_mm=err,
                        **v.score(mask,ref,tree)))
    return rows

def perturb(d,sig,level,draw):
    # Integrate independent per-interval errors in forward speed and yaw rate.
    # Same underlying random draws across levels. Preserve lateral motion.
    if not level: return d
    dt=np.diff(d.sim_time_s.to_numpy(float))
    if (dt<0).any(): raise ValueError('Nonmonotone timestamps')
    z=d.gt_x_m.to_numpy(float)+1j*d.gt_y_m.to_numpy(float)
    angle=np.unwrap(np.deg2rad(d.gt_yaw_deg.to_numpy(float)))
    key=hashlib.sha256(f'{sig}/{draw}'.encode()).digest()
    rng=np.random.default_rng(int.from_bytes(key[:8],'little'))
    error=rng.normal(size=(len(dt),2))*[.02,np.deg2rad(1)]*level*dt[:,None]
    theta=angle+np.r_[0.,np.cumsum(error[:,1])]
    body=np.diff(z)*np.exp(-.5j*(angle[1:]+angle[:-1]))
    path=z[0]+np.r_[0j,np.cumsum((body+error[:,0])*np.exp(.5j*(theta[1:]+theta[:-1])))]
    result=d.copy()
    result['gt_x_m']=path.real
    result['gt_y_m']=path.imag
    result['gt_yaw_deg']=np.rad2deg(theta)
    return result
def config(path):
    return json.loads((path/'config.json').read_text())


def report(rows,out,args):
    df=pd.DataFrame(rows)
    df.to_csv(out/'windows.csv',index=False)
    keys=['noise','turn','horizon_s','method']
    ep=pd.concat([df,df.assign(turn='all')]).drop(columns='window').groupby(keys+['episode']).mean(numeric_only=True)
    ep.to_csv(out/'episodes.csv')
    means=ep.groupby(level=keys).mean()
    means.to_csv(out/'means.csv')
    pairs=[]
    rng=np.random.default_rng(38)
    for (noise,turn,h),group in ep.groupby(level=keys[:3]):
        def get(name): return group.xs(name,level='method')
        for k in args.k:
            name='fourier'+str(k)
            a=get(name)
            for ref in ['raw','current','persistent']+[m+str(k) for m in METHODS[1:]]:
                b=get(ref)
                if ref.startswith(('spline','linear','dct')) and not np.array_equal(a.archive_bytes,b.archive_bytes):
                    raise ValueError('Unequal payloads')
                d=a-b
                gain=d.f1_24.to_numpy()
                lo,hi=np.quantile(rng.choice(gain,(3000,len(gain))).mean(1),[.025,.975]) if len(gain)>1 else (np.nan,np.nan)
                pairs.append(dict(noise=noise,turn=turn,horizon=h,model=name,reference=ref,
                    episodes=len(gain),wins=int((gain>0).sum()),gain=gain.mean(),low=lo,high=hi,
                    strict_gain=d.f1_12.mean(),coverage_change=d.coverage_24.mean(),
                    chamfer_reduction=-d.chamfer.mean(),gap95_reduction=-d.gap95.mean(),
                    saving_vs_raw_pct=100*(1-a.archive_bytes.mean()/max(1,get('raw').archive_bytes.mean()))))
    pairs=pd.DataFrame(pairs)
    pairs.to_csv(out/'paired.csv',index=False)
    print('Geometry only | equal episode weighting | 1 s')
    print(means.xs(('all',1.),level=['turn','horizon_s'])[['f1_24','f1_12','coverage_24','chamfer','reconstruction_mm','archive_bytes','decode_ms']].round(5).to_string())
    print('Fourier vs raw | descriptive episode intervals')
    print(pairs.query("horizon==1 and turn=='all' and reference=='raw'").round(6).to_string(index=False))
    print('Output',out.resolve())

def test(args):
    from tempfile import TemporaryDirectory
    import types
    global audit,warp
    t=np.arange(65)/10
    df=pd.DataFrame(dict(sim_time_s=t,gt_x_m=t*.01,gt_y_m=t*0,gt_yaw_deg=t*0,image=t.astype(str)))
    path=np.linspace(100,1700,256)+1j*(800+50*np.sin(np.linspace(0,5,256)))
    cam=(1920,1080,900,900,960,540,0,0,.2,0)
    def draw(paths,w):
        im=np.zeros((1080,1920),bool)
        im[path.imag.astype(int),path.real.astype(int)]=1
        return im
    ns=types.SimpleNamespace
    audit=ns(session=lambda *a:df,curves_for=lambda r,n:{j:[path] for j in n},draw=draw,
             points=lambda m:np.argwhere(m)[:,::-1]+.5,V=ns(nearest_index=lambda t,q:np.argmin(abs(t-q))))
    warp=ns(camera=lambda r:cam,HORIZONS=[.2,.5,1.],v16=ns(v11=ns(estimated_trajectory=lambda *a:(t*.01+0j,t*0))))
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/'sig').mkdir()
        np.savez(root/'sig'/'data.npz',enabled=True,past=np.array([np.arange(41,51)]),future=[[52,55,60]])
        rows=episode(ns(episode='test',telemetry_sha256='sig'),None,dict(calibration_forward=0,calibration_turn=0),root,args)
        assert len(rows)==len(args.noise)*2*(3+4*len(args.k))
        assert all(np.isfinite(r['f1_24']) for r in rows)
        report(rows,root,args)
        for n in [2,19,20,256]:
            z=np.linspace(0,1,n)*(1+1j)
            for method in METHODS:
                assert np.max(abs(z-decode(encode(z,method,8))))<.05
    print('Synthetic checks passed')

def main():
    global audit,warp
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v19c-run',type=Path,default=Path('v19c_20261215_004034_473452'))
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--noise',type=int,nargs='+',default=[0])
    ap.add_argument('--k',type=int,nargs='+',default=[8,16,32,64])
    ap.add_argument('--interval',type=float,default=.5)
    ap.add_argument('--min-age',type=float,default=1.,help='Minimum history age in seconds')
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    if args.limit<0 or args.interval<=0 or args.min_age<0 or min(args.noise)<0 or min(args.k)<1: ap.error('Invalid options')
    args.noise=sorted(set(args.noise))
    args.k=sorted(set(args.k))
    if args.self_test: return test(args)
    import dwd_v19a as audit
    import dwd_v17_future_warp as warp
    v17=Path(config(args.v19c_run)['source_run'])
    c=config(Path(config(v17)['v16_run']))
    raw=(Path(c['v14'])/'run_metadata.json').read_bytes()
    meta=json.loads(raw)
    ctrl=(Path(c['v15_run'])/'control.pt').read_bytes()
    if warp.digest(ctrl)!=c['control_sha256']: raise ValueError('Changed control checkpoint')
    source=Path(c['cache'])/warp.digest(ctrl+raw+b'v16a')[:16]
    split=pd.read_csv(v17/'episode_split.csv')
    if split.telemetry_sha256.duplicated().any(): raise ValueError('Duplicate signatures')
    val=split[split.split=='validation']
    readers=dict(audit.V.discover([Path(r) for r in meta['training_roots']]))
    if args.limit: val=val.head(args.limit)
    out=Path('v38_fourier_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    print('Validation only | pose history noise',args.noise,'| output',out.resolve(),flush=True)
    rows=[]
    for i,r in enumerate(val.itertuples(index=False),1):
        print(i,'/',len(val),Path(r.episode).name,flush=True)
        rec=episode(r,readers[r.episode],meta,source,args)
        if rec: pd.DataFrame(rec).to_csv(out/f'episode_{i:02d}.csv',index=False)
        rows.extend(rec)
    if not rows: raise ValueError('No eligible windows with history. Check --min-age.')
    report(rows,out,args)

if __name__=='__main__': main()
