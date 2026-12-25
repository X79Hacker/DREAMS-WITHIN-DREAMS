"""V43B horizon-specific continuation selection. Cached V28-compatible anchors.
Logged commands and their intervals assumed known. Static flat road.
Recorded future pose is diagnostic only. Train-split fitting and development validation. No external data."""
from functools import lru_cache

H=(.5,1.,2.,3.,5.)
from pathlib import Path
import argparse,json
from datetime import datetime
import numpy as np
import pandas as pd

from scipy.spatial import cKDTree

def config(path):
    return json.loads((path/'config.json').read_text())

def lift(p,c,limit):
    w,h,fx,fy,cx,cy,f,l,m,plane=c
    x,y=p[p[:,1]>cy].T
    z=fy*(m-plane)/(y-cy)
    ok=(z>.05)&(z<=limit)
    return complex(f,l)+z[ok]*(1-1j*(x[ok]-cx)/fx)

def render(local,c,move,angle):
    w,h,fx,fy,cx,cy,f,l,m,plane=c
    v=(local-move)*np.exp(-1j*angle)-complex(f,l)
    v=v[v.real>.05]
    u=(cx-fx*v.imag/v.real)*320/w
    y=(cy+fy*(m-plane)/v.real)*180/h
    ok=(u>=0)&(y>=0)&(u<320)&(y<180)
    mask=np.zeros((180,320),bool)
    mask[y[ok].astype(int),u[ok].astype(int)]=1
    return mask

class Map:
    def __init__(self,cell):
        self.cell=cell
        self.cells={}

    def add(self,world,t):
        # One centroid vote per occupied cell per observation.
        if not len(world): return np.empty(0,complex)
        keys,index=np.unique(np.floor(np.c_[world.real,world.imag]/self.cell).astype(np.int64),
                             axis=0,return_inverse=True)
        index=index.ravel()
        centers=(np.bincount(index,world.real)+1j*np.bincount(index,world.imag))/np.bincount(index)
        for key,z in zip(map(tuple,keys),centers):
            _,n,_=self.cells.get(key,(0,0,0))
            self.cells[key]=(z,n+1,t)
        return centers

    def read(self,pos,yaw,t,radius):
        if not self.cells: return np.array([],complex),np.array([],int),np.array([],float)
        z,n,last=map(np.asarray,zip(*self.cells.values()))
        rel=(z-pos)*np.exp(-1j*yaw)
        ok=np.abs(rel)<=radius
        return rel[ok],n[ok],t-last[ok]

def score(mask,ref,tree):
    pts=(np.argwhere(mask)[:,::-1]+.5)*6
    a=tree.query(pts)[0] if len(pts) else np.array([np.hypot(1920,1080)])
    b=cKDTree(pts).query(ref)[0] if len(pts) else a
    r=dict(empty=int(not len(pts)),cells=len(pts),chamfer=(a.mean()+b.mean())/2,gap95=np.quantile(b,.95))
    for t in (12,24):
        pr=(a<=t).mean()
        rec=(b<=t).mean()
        r.update({f'f1_{t}':2*pr*rec/max(pr+rec,1e-12),f'coverage_{t}':rec,f'precision_{t}':pr})
    return r


from scipy.interpolate import UnivariateSpline

def extensions(z,length):
    # Approximate each side as lateral offset vs forward distance.
    # Fit only the final contiguous group. This assumes a simple forward road.
    out={k:[] for k in ('line','quadratic','spline')}
    for sign in (-1,1):
        q=z[(z.real>.05)&(sign*z.imag>0)]
        if len(q)<12: continue
        bins=np.floor(q.real/.05).astype(int)
        ids=np.unique(bins)
        blocks=np.split(ids,np.where(np.diff(ids)>3)[0]+1)
        block=next((b for b in reversed(blocks) if len(b)>=6),None)
        if block is None: continue
        seg=np.array([np.median(q.real[bins==b])+1j*np.median(q.imag[bins==b]) for b in block[-24:]])
        x,y=seg.real,seg.imag
        if np.ptp(x)<.25 or np.any(abs(np.diff(y))>.25): continue
        x=x-x[-1]
        t=np.arange(.005,length+.001,.005)
        line=np.polyfit(x,y,1)
        poly=np.polyfit(x,y,2)
        sp=UnivariateSpline(x,y,k=3,s=len(x)*.01**2)
        for k,slope,acc in [('line',line[0],0),('quadratic',poly[1],2*poly[0]),
                            ('spline',sp.derivative()(0),sp.derivative(2)(0))]:
            # Extend spline via endpoint derivatives to avoid cubic divergence.
            if not np.isfinite([slope,acc]).all(): continue
            dy=np.clip(np.clip(slope,-2,2)+np.clip(acc,-1,1)*t,-2,2)
            out[k].append(seg[-1]+t+1j*.005*np.cumsum(dy))
    return out

from sklearn.ensemble import ExtraTreesRegressor
import joblib
NAMES=['r6','r12']+[f'{kind}{m}' for kind in ('line','quadratic','spline') for m in (1,3,6)]

def candidates(clouds,extra,x,y,angle,CAM):
    base=render(clouds['r12'],CAM,complex(x,y),angle)
    masks=[render(clouds['r6'],CAM,complex(x,y),angle),base]
    for kind in ('line','quadratic','spline'):
        for length in (1,3,6):
            z=np.concatenate([a[:200*length] for a in extra[kind]]) if extra[kind] else np.empty(0,complex)
            masks.append(base|render(z,CAM,complex(x,y),angle))
    features=[x,y,np.sin(angle),np.cos(angle),np.hypot(x,y)]
    for m in masks:
        yy,xx=np.nonzero(m)
        features.extend([len(xx),np.count_nonzero(m&~base),*( [xx.mean(),yy.mean(),xx.std(),yy.std(),np.ptp(yy)] if len(xx) else [0.]*5)])
    for kind in ('line','quadratic','spline'):
        for idx in range(2):
            if idx<len(extra[kind]):
                z=extra[kind][idx]
                features.extend([z[0].real,z[0].imag,z[199].imag,z[599].imag,z[-1].imag])
            else: features.extend([0.]*5)
    return masks,np.asarray(features,float)

def fit(train,out):
    models={}
    for h in H[2:]:
        subset=[r for r in train if r[0]==h]
        if not subset: raise ValueError(f'No training windows at {h}s. Try without --limit')
        _,eps,X,Y=zip(*subset)
        _,inv,counts=np.unique(eps,return_inverse=True,return_counts=True)
        w=1/counts[inv.ravel()]
        y=np.asarray(Y)
        model=ExtraTreesRegressor(n_estimators=120,min_samples_leaf=12,max_features=.8,
                                  random_state=43,n_jobs=-1)
        model.fit(np.asarray(X),y-y[:,:1],sample_weight=w)
        model.n_jobs=1
        models[h]=model
        print('Trained',h,'s on',len(y),'pairs',flush=True)
    joblib.dump(dict(models=models,names=NAMES),out/'selector.joblib')
    return models

def decide(model,features):
    gains=model.predict(features[None])[0]
    k=int(gains.argmax())
    return (k if gains[k]>.002 else 0),float(gains[k])

def episode(row,read,meta,source,args,net,rows,log,models,picks):
    d=audit.session(row.episode,read,row.telemetry_sha256)
    root=source/row.telemetry_sha256
    with np.load(root/'data.npz',allow_pickle=False) as a:
        if not bool(a['enabled']): raise ValueError('Disabled geometry '+row.episode)
        past,future=a['past'],a['future']
    c=warp.camera(read)
    if tuple(c[:2])!=(1920,1080) or c[-2]<=c[-1]: raise ValueError('Invalid HD camera')
    times=d.sim_time_s.to_numpy(float)
    names=d.image.astype(str).tolist()
    curves=audit.curves_for(read,set(names))
    pos,theta=warp.v16.v11.estimated_trajectory(d,meta['calibration_forward'],meta['calibration_turn'])
    yaw=np.deg2rad(d.gt_yaw_deg.to_numpy(float))
    truth=d.gt_x_m.to_numpy(float)+1j*d.gt_y_m.to_numpy(float)
    if args.history=='sim':
        body=d.gt_x_m.to_numpy(float)+1j*d.gt_y_m.to_numpy(float)
        heading=yaw
    else:
        body,heading=pos,theta
    if not all(np.isfinite(x).all() for x in [times,body,heading,pos,theta,yaw]) or np.any(np.diff(times)<0):
        raise ValueError('Bad telemetry '+row.episode)
    eligible=[]
    for i,tail in enumerate(past):
        a=tail[-1]
        wanted=times[a]-np.array([3.8,2.8,1.8,1.2])
        if wanted[0]<times[0]-1e-6: continue
        ids=np.array([audit.V.nearest_index(times,q) for q in wanted])
        if np.max(np.abs(times[ids]-wanted))>.15 or np.any(np.diff(times[np.r_[ids,tail]])<=0): continue
        eligible.append((int(a),i))
    @lru_cache(maxsize=100)
    def points(j):
        return audit.points(np.asarray(audit.draw(curves.get(names[j],[]),1920))>0)
    counts={h:dict(episode=row.episode,split=row.split,horizon_s=h,cached=len(past),
             history_ok=len(eligible),too_short=0,timing=0,empty_ref=0,usable=0,common=0) for h in H}
    maps={r:Map(args.cell_mm/1000) for r in (6,12)}
    n=0
    for a,i in sorted(eligible):
        pairs=[]
        for h in H:
            stat=counts[h]
            target=times[a]+h
            if target>times[-1]+1e-6:
                stat['too_short']+=1
                continue
            j=int(audit.V.nearest_index(times,target))
            if j<=a or abs(times[j]-target)>args.tolerance+1e-8:
                stat['timing']+=1
                continue
            if not len(points(j)):
                stat['empty_ref']+=1
                continue
            stat['usable']+=1
            pairs.append((h,j))
        common=len(pairs)==len(H)
        if common:
            for h in H: counts[h]['common']+=1
        if not pairs: continue
        while n<=a:
            for r,mem in maps.items():
                mem.add(body[n]+np.exp(1j*heading[n])*lift(points(n),c,r),times[n])
            n+=1
        clouds={f'r{r}':m.read(body[a],heading[a],times[a],r)[0] for r,m in maps.items()}
        extra=extensions(lift(points(a),c,12),6)
        js=np.array([j for _,j in pairs])
        ex,_=motion.examples(d,[a],[js])
        p,cmd,idx,_=motion.batch(ex,'cpu')
        with torch.no_grad():
            pred=net(p,cmd,idx,'odometry')[0].numpy()
        if not np.isfinite(pred).all(): raise ValueError('Nonfinite pose')
        for (h,j),(x,y,angle) in zip(pairs,pred):
            if h<2 and row.split=='train': continue
            masks,features=candidates(clouds,extra,x,y,angle,c)
            if row.split=='validation':
                k,gain=decide(models[h],features) if h>=2 else (0,0.)
                picks.append(dict(episode=row.episode,window=i,horizon_s=h,choice=NAMES[k],estimated_best_gain=gain))
            ref=points(j)
            tree=cKDTree(ref)
            if row.split=='train':
                rows.append((h,row.episode,features,[score(m,ref,tree)['f1_24'] for m in masks]))
                continue
            fixed=0 if h<2 else NAMES.index('line3' if h==5 else 'quadratic3')
            indices={name:NAMES.index(name) for name in ('r6','r12','line3','quadratic3','spline3')}
            indices.update(fixed=fixed,learned=k)
            cache={}
            for name,ix in indices.items():
                if ix not in cache: cache[ix]=score(masks[ix],ref,tree)
                rows.append(dict(episode=row.episode,window=i,anchor=a,target=j,horizon_s=h,
                    actual_s=times[j]-times[a],common=common,method=name,**cache[ix]))
    log.extend(counts.values())

def report(rows,log,out,args):
    counts=pd.DataFrame(log)
    counts['active_episodes']=(counts.usable>0).astype(int)
    totals=counts.groupby(['split','horizon_s']).sum(numeric_only=True)
    totals.to_csv(out/'counts.csv')
    print(totals.to_string())
    df=pd.DataFrame(rows)
    if df.empty: raise ValueError('No usable validation frames')
    df.to_csv(out/'windows.csv',index=False)
    old=pd.read_csv(args.experiment/'windows.csv')
    old=old[old.method=='v42b_memory']
    new=df[df.method=='r6']
    if args.limit: old=old[old.episode.isin(new.episode)]
    keys=['episode','window','anchor','target','horizon_s']
    joined=old.merge(new,on=keys,how='outer',indicator=True,validate='one_to_one')
    if not (joined._merge=='both').all(): raise ValueError('V42B window mismatch')
    drift=max(abs(joined[k+'_x']-joined[k+'_y']).max() for k in ('f1_24','f1_12'))
    print('V42B max F1 drift',drift)
    if not np.isfinite(drift) or drift>.0001: raise ValueError('V42B baseline mismatch')
    rng=np.random.default_rng(43)
    results=[]
    for cohort,q in [('available',df),('same_anchors',df[df.common])]:
        if q.empty:
            print('No anchors valid at every horizon')
            continue
        ep=q.groupby(['horizon_s','method','episode']).mean(numeric_only=True)
        ep.to_csv(out/(cohort+'_episodes.csv'))
        means=ep.groupby(level=[0,1]).mean()
        means.to_csv(out/(cohort+'_means.csv'))
        print(cohort,'| frozen V42B | train-only selector')
        means['uncovered_pct']=100*(1-means.coverage_24)
        means.to_csv(out/(cohort+'_means.csv'))
        print(means[['empty','coverage_24','f1_24','f1_12','chamfer','uncovered_pct']].round(5).to_string())
        for h,g in ep.groupby(level=0):
            for m,b in [('learned','fixed'),('learned','r6'),('fixed','r6'),('learned','line3'),('learned','quadratic3')]:
                delta=g.xs(m,level=1)-g.xs(b,level=1)
                x=delta.f1_24.to_numpy()
                lo,hi=np.quantile(rng.choice(x,(3000,len(x))).mean(1),[.025,.975]) if len(x)>1 else (np.nan,np.nan)
                results.append(dict(cohort=cohort,horizon=h,model=m,reference=b,episodes=len(x),
                    wins=int((x>0).sum()),gain=x.mean(),strict_gain=delta.f1_12.mean(),low=lo,high=hi,coverage_gain=delta.coverage_24.mean(),
                    chamfer_reduction=-delta.chamfer.mean()))
    paired=pd.DataFrame(results)
    paired.to_csv(out/'paired.csv',index=False)
    print('Primary: 2 s learned vs fixed (quadratic3), available anchors. Descriptive episode intervals.')
    print(paired[paired.cohort=='available'].round(5).to_string(index=False))
    print('Saved',out.resolve())

def main():
    global audit,warp,motion,torch
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v19c-run',type=Path,default=Path('v19c_20261215_004034_473452'))
    ap.add_argument('--run',type=Path,default=Path('v28_memory_20261215_164919_345468'))
    ap.add_argument('--limit',type=int,default=0,help='Smoke test episodes per split')
    ap.add_argument('--experiment',type=Path,default=Path('v42b_motion_20261216_121218_574549'))
    args=ap.parse_args()
    if args.limit<0: ap.error('Invalid limit')
    base=config(args.experiment)
    if base['radius']!=6: raise ValueError('Expected six metre baseline')
    args.history,args.cell_mm,args.tolerance=base['history'],base['cell_mm'],base['tolerance']
    import torch
    import dwd_v19a as audit
    import dwd_v17_future_warp as warp
    import dwd_v22c as motion
    torch.set_num_threads(2)
    state=torch.load(args.run/'last.pt',map_location='cpu',weights_only=True)
    ck=torch.load(Path(state['v24_run'])/'best.pt',map_location='cpu',weights_only=True)
    if Path(config(Path(ck['v21_run']))['v19c_run']).resolve()!=args.v19c_run.resolve(): raise ValueError('Check --v19c-run')
    ck=torch.load(args.experiment/'last.pt',map_location='cpu',weights_only=True)
    if Path(ck['run']).resolve()!=args.run.resolve(): raise ValueError('V28 mismatch')
    net=motion.Motion(ck['odometry']['cal'].numpy())
    net.load_state_dict(ck['odometry'])
    net.eval()
    v17=Path(config(args.v19c_run)['source_run'])
    c=config(Path(config(v17)['v16_run']))
    raw=(Path(c['v14'])/'run_metadata.json').read_bytes()
    meta=json.loads(raw)
    ctrl=(Path(c['v15_run'])/'control.pt').read_bytes()
    if warp.digest(ctrl)!=c['control_sha256']: raise ValueError('Changed control checkpoint')
    source=Path(c['cache'])/warp.digest(ctrl+raw+b'v16a')[:16]
    split=pd.read_csv(v17/'episode_split.csv')
    if split.telemetry_sha256.duplicated().any(): raise ValueError('Duplicate signatures')
    if set(split.split)!={'train','validation'}: raise ValueError('Invalid split')
    if args.limit: split=split.groupby('split').head(args.limit)
    readers=dict(audit.V.discover([Path(r) for r in meta['training_roots']]))
    out=Path('v43b_selector_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    print('V43B | frozen V42B | output',out.resolve(),flush=True)
    log=[]; picks=[]; models=None
    for role in ('train','validation'):
        rows=[]
        subset=split[split.split==role]
        for i,r in enumerate(subset.itertuples(index=False),1):
            print(role,i,'/',len(subset),Path(r.episode).name,flush=True)
            episode(r,readers[r.episode],meta,source,args,net,rows,log,models,picks)
            pd.DataFrame(log).to_csv(out/'manifest.csv',index=False)
        if role=='train': models=fit(rows,out)
    choices=pd.DataFrame(picks)
    choices.to_csv(out/'choices.csv',index=False)
    print(pd.crosstab(choices.horizon_s,choices.choice))
    report(rows,log,out,args)

if __name__=='__main__': main()
