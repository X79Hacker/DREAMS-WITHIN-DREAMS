"""V45A geometric Transformer vs frozen V44. Only load trusted joblib files. Logged controls treated as planned.
Noise affects pose history for BEV and motion. Future yaw only stratifies scores.
Only load selector.joblib from your own trusted V43B run."""
import hashlib,time
from types import SimpleNamespace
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
    out['params']=[]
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
        out["params"].append((seg[-1],np.clip(poly[1],-2,2),np.clip(2*poly[0],-1,1)))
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

from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

def extend(base,extra,x,y,angle,c,u):
    # Shared corrections preserve the separate observed boundary endpoints.
    ds,scale,da,cubic,loglen=np.clip(u,-1,1)
    t=np.arange(.005,6**float(loglen)+.001,.005)
    mask=base.copy()
    for endpoint,slope,acc in extra['params']:
        dy=slope+.30*ds+(acc*(1+scale)+.24*da)*t+.12*cubic*t*t
        z=endpoint+t+1j*.005*np.cumsum(np.clip(dy,-2,2))
        mask |= render(z,c,complex(x,y),angle)
    return mask

def teacher(masks,extra,x,y,angle,c,ref,tree,args):
    # Future labels enter only the training target, never the feature vector.
    def utility(m):
        r=score(m,ref,tree)
        return .8*r['f1_24']+.2*r['f1_12']
    start=utility(masks[0])
    best=start+.002
    target=np.zeros(6)
    if extra['params']:
        proposals=args.rng.uniform(-1,1,(args.proposals,5))
        proposals[:3]=0
        proposals[:3,4]=[0,np.log(3)/np.log(6),1]
        for u in proposals:
            value=utility(extend(masks[1],extra,x,y,angle,c,u))
            if value>best:
                best=value
                target=np.r_[u,1.]
    return target

import torch
from torch import nn

def profile(z):
    # Lateral centroid and occupancy per side in 16 forward bins.
    out=np.zeros((2,16,2),np.float32)
    for s in range(2):
        q=z[(z.real>=0)&(z.real<8)&((z.imag>=0)==bool(s))]
        b=(q.real*2).astype(int)
        count=np.bincount(b,minlength=16)
        out[s,:,0]=np.bincount(b,weights=q.imag,minlength=16)/np.maximum(count,1)
        out[s,:,1]=count>0
    return out.ravel()

def tokens(history,commands,h,features):
    if not len(commands): raise ValueError('No planned controls')
    a=np.asarray([chunk.mean(0) if len(chunk) else np.zeros(3)
                  for chunk in np.array_split(commands,10)])
    return np.r_[history.ravel(),a.ravel(),h,features].astype(np.float32)

class Forecast(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.register_buffer('mean',torch.zeros(width))
        self.register_buffer('std',torch.ones(width))
        self.geo=nn.Linear(65,128)
        self.action=nn.Linear(3,128)
        self.query=nn.Linear(width-745,128)
        self.pos=nn.Parameter(torch.randn(1,22,128)*.03)
        self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(
            128,4,384,.1,activation='gelu',batch_first=True,norm_first=True) for _ in range(3)])
        self.head=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,6))

    def forward(self,x):
        x=((x-self.mean)/self.std).clamp(-6,6)
        seq=torch.cat([self.query(x[:,745:])[:,None],
                       self.geo(x[:,:715].reshape(-1,11,65)),
                       self.action(x[:,715:745].reshape(-1,10,3))],1)+self.pos
        for block in self.blocks: seq=block(seq)
        y=self.head(seq[:,0])
        return torch.cat([y[:,:5].tanh(),y[:,5:]],1)

def fit(train,out,args):
    if not train: raise ValueError('No usable training windows')
    X,Y=[torch.from_numpy(np.stack(a).astype(np.float32)) for a in zip(*train)]
    if not torch.isfinite(X).all(): raise ValueError('Invalid features')
    torch.manual_seed(args.seed)
    net=Forecast(X.shape[1])
    net.mean.copy_(X.mean(0))
    net.std.copy_(X.std(0,unbiased=False).clamp_min(1e-4))
    net.to(args.device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0004)
    print('Training',len(X),'samples, parameters',sum(p.numel() for p in net.parameters()),flush=True)
    for epoch in range(args.epochs):
        total=0.
        for ids in torch.randperm(len(X)).split(args.batch_size):
            y=Y[ids].to(args.device)
            pred=net(X[ids].to(args.device))
            gate=nn.functional.binary_cross_entropy_with_logits(pred[:,5],y[:,5])
            residual=((pred[:,:5]-y[:,:5]).square().mean(1)*y[:,5]).sum()/y[:,5].sum().clamp_min(1)
            loss=gate+residual
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total+=loss.item()*len(ids)
        print('Epoch',epoch+1,'loss',round(total/len(X),6),flush=True)
        torch.save(net.state_dict(),out/'v45a.pt')
    return net.eval()

@torch.no_grad()
def forecast(net,vector,device):
    y=net(torch.from_numpy(vector[None]).to(device))[0]
    u=torch.cat([y[:5],y[5:].sigmoid()]).cpu().numpy()
    if not np.isfinite(u).all(): raise ValueError('Nonfinite prediction')
    return u

def decide(model,features):
    gains=model.predict(features[None])[0]
    k=int(gains.argmax())
    return (k if gains[k]>.002 else 0),float(gains[k])

def episode(row,read,meta,source,args,net,rows,log,models,picks):
    d=audit.session(row.episode,read,row.telemetry_sha256)
    clean_yaw=np.deg2rad(d.gt_yaw_deg.to_numpy(float))
    d=perturb(d,row.telemetry_sha256,args.level,args.draw)
    if args.external and row.split!='train':
        past=args.external_past[row.telemetry_sha256]
    else:
        with np.load(source/row.telemetry_sha256/'data.npz',allow_pickle=False) as a:
            if not bool(a['enabled']): raise ValueError('Disabled geometry '+row.episode)
            past=a['past']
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
        history=[]
        for f in range(max(0,a-9),a+1):
            if f>a: raise ValueError('Future history')
            rel=(body[f]-body[a]+np.exp(1j*heading[f])*lift(points(f),c,12))*np.exp(-1j*heading[a])
            history.append(np.r_[profile(rel),times[f]-times[a]])
        if len(history)!=10: raise ValueError('Need 10 historical frames')
        history=np.stack(history+[np.r_[profile(clouds['r12']),0.]])
        js=np.array([j for _,j in pairs])
        ex,_=motion.examples(d,[a],[js])
        p,cmd,idx,_=motion.batch(ex,'cpu')
        with torch.no_grad():
            pred=net(p,cmd,idx,'odometry')[0].numpy()
        if not np.isfinite(pred).all(): raise ValueError('Nonfinite pose')
        for (h,j),(x,y,angle) in zip(pairs,pred):
            if h<2 and row.split=='train': continue
            start=time.perf_counter()
            masks,features=candidates(clouds,extra,x,y,angle,c)
            vector=tokens(history,ex[0][1][:j-a],h,features)
            mid=time.perf_counter()
            if row.split=='validation':
                chosen={}
                for label,bank in models.items():
                    tic=time.perf_counter()
                    k,gain=decide(bank[h],features) if h>=2 else (0,0.)
                    elapsed=time.perf_counter()-tic
                    chosen[label]=k
                    picks.append(dict(noise=args.level,model=label,episode=row.episode,window=i,horizon_s=h,
                        choice=NAMES[k],estimated_best_gain=gain,candidate_ms=1000*(mid-start),selector_ms=1000*elapsed))
                tic=time.perf_counter()
                u=args.policy[h].predict(features[None])[0] if h>=2 else np.zeros(6)
                if not np.isfinite(u).all(): raise ValueError('Invalid V44 output')
                u=np.clip(u,-1,1)
                active=bool(extra['params']) and u[5]>=.5
                chosen['v44']=len(masks) if active else 0
                if active: masks.append(extend(masks[1],extra,x,y,angle,c,u[:5]))
                picks.append(dict(noise=args.level,model='v44',episode=row.episode,window=i,horizon_s=h,
                    choice='continuous' if active else 'r6',gate_score=u[5],length_m=6**u[4] if active else 0,
                    slope_delta=.30*u[0],acc_scale=1+u[1],acc_delta=.24*u[2],cubic=.04*u[3],
                    candidate_ms=1000*(mid-start),selector_ms=1000*(time.perf_counter()-tic)))
                tic=time.perf_counter()
                w=forecast(args.transformer,vector,args.device) if h>=2 else np.zeros(6)
                use=bool(extra['params']) and w[5]>=.5
                chosen['v45a']=len(masks) if use else 0
                if use: masks.append(extend(masks[1],extra,x,y,angle,c,w[:5]))
                picks.append(dict(noise=args.level,model='v45a',episode=row.episode,window=i,horizon_s=h,
                    choice='continuous' if use else 'r6',gate_score=w[5],length_m=6**w[4] if use else 0,
                    candidate_ms=1000*(mid-start),selector_ms=1000*(time.perf_counter()-tic)))
            ref=points(j)
            tree=cKDTree(ref)
            if row.split=='train':
                rows.append((vector,teacher(masks,extra,x,y,angle,c,ref,tree,args)))
                continue
            turn='sharp' if abs(np.angle(np.exp(1j*(clean_yaw[j]-clean_yaw[a])),deg=True))>=15 else 'other'
            indices=dict(zip(NAMES,range(len(NAMES))))
            indices.update(chosen)
            cache={}
            for name,ix in indices.items():
                if ix not in cache: cache[ix]=score(masks[ix],ref,tree)
                rows.append(dict(noise=args.level,turn=turn,episode=row.episode,window=i,anchor=a,target=j,horizon_s=h,
                    actual_s=times[j]-times[a],common=common,method=name,**cache[ix]))
    log.extend(counts.values())

def report(rows,log,out,args):
    counts=pd.DataFrame(log)
    counts['active_episodes']=(counts.usable>0).astype(int)
    counts.to_csv(out/'manifest.csv',index=False)
    df=pd.DataFrame(rows)
    if df.empty: raise ValueError('No eligible windows')
    df.to_csv(out/'windows.csv',index=False)
    if not args.external:
        baseline=pd.read_csv(args.v44/'windows.csv')
        baseline=baseline[(baseline.noise==0)&(baseline.method=='v44')]
        now=df[(df.noise==0)&(df.method=='v44')]
        if args.limit: baseline=baseline[baseline.episode.isin(now.episode)]
        j=baseline.merge(now,on=['episode','window','anchor','target','horizon_s'],how='outer',indicator=True,validate='one_to_one')
        drift=(j.f1_24_x-j.f1_24_y).abs().max()
        print('V44 max drift',drift)
        if not (j._merge=='both').all() or not drift<=.0001: raise ValueError('V44 mismatch')
        old=pd.read_csv(args.selector/'windows.csv')
        new=df[(df.noise==0)&df.method.isin(['learned','r6','quadratic3','line3','spline3'])]
        old=old[old.method.isin(new.method.unique())]
        if args.limit: old=old[old.episode.isin(new.episode)]
        j=old.merge(new,on=['episode','window','anchor','target','horizon_s','method'],how='outer',indicator=True,validate='one_to_one')
        if not (j._merge=='both').all(): raise ValueError('V43B window mismatch')
        drift=max(abs(j[k+'_x']-j[k+'_y']).max() for k in ('f1_24','f1_12'))
        print('V43B max window drift',drift)
        if not np.isfinite(drift) or drift>.0001: raise ValueError('Inspect baseline mismatch')
    data=pd.concat([df,df.assign(turn='all')])
    ep=data.groupby(['noise','turn','horizon_s','method','episode']).mean(numeric_only=True)
    ep.to_csv(out/'episodes.csv')
    means=ep.groupby(level=[0,1,2,3]).mean()
    means.to_csv(out/'means.csv')
    rng=np.random.default_rng(43)
    pairs=[]
    for (level,turn,h),g in ep.groupby(level=[0,1,2]):
        if h<2: continue
        for label in ['v45a']:
            for ref in ['v44','learned','quadratic1','line3','r6']:
                d=g.xs(label,level='method')-g.xs(ref,level='method')
                x=d.f1_24.to_numpy()
                if not np.isfinite(x).all(): raise ValueError('Unmatched windows')
                lo,hi=np.quantile(rng.choice(x,(3000,len(x))).mean(1),[.025,.975]) if len(x)>1 else (np.nan,np.nan)
                pairs.append(dict(noise=level,turn=turn,horizon=h,model=label,reference=ref,episodes=len(x),
                    wins=int((x>0).sum()),ties=int((x==0).sum()),gain=x.mean(),low=lo,high=hi,
                    strict_gain=d.f1_12.mean(),coverage_gain=d.coverage_24.mean(),chamfer_reduction=-d.chamfer.mean()))
    if not pairs: raise ValueError('No windows >=2 seconds')
    paired=pd.DataFrame(pairs)
    paired.to_csv(out/'paired.csv',index=False)
    print(means.loc[(0,'all')][['f1_24','f1_12','coverage_24','chamfer','empty']].round(5).to_string())
    print('Primary: clean 2 s v45a vs v44. Descriptive paired episode intervals.')
    focus=paired[(paired.turn=='all')&(paired.reference.isin(['v44','learned','quadratic1']))]
    focus.to_csv(out/'headline.csv',index=False)
    print(focus.round(5).to_string(index=False))
    print('Saved',out.resolve())

def main():
    global audit,warp,motion,torch
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v19c-run',type=Path,default=Path('v19c_20261215_004034_473452'))
    ap.add_argument('--run',type=Path,default=Path('v28_memory_20261215_164919_345468'))
    ap.add_argument('--limit',type=int,default=0,help='Smoke test episodes per split')
    ap.add_argument('--experiment',type=Path,default=Path('v42b_motion_20261216_121218_574549'))
    ap.add_argument('--selector',type=Path,default=Path('v43b_selector_20261216_123939_642684'))
    ap.add_argument('--external',type=Path)
    ap.add_argument('--noise',nargs='+',type=int,default=[0])
    ap.add_argument('--draw',type=int,default=1)
    ap.add_argument('--seed',type=int,default=44)
    ap.add_argument('--epochs',type=int,default=12)
    ap.add_argument('--proposals',type=int,default=12)
    ap.add_argument('--batch-size',type=int,default=32)
    ap.add_argument('--v44',type=Path,default=Path('v44_validation_20261216_182705_032326'))
    ap.add_argument('--evaluate',type=Path,help='Trusted V45A run directory')
    args=ap.parse_args()
    if args.batch_size<1: ap.error("Invalid batch size")
    if args.epochs<1 or args.proposals<3: ap.error('Need >=1 epoch and >=3 proposals')
    if args.external and not args.evaluate: ap.error('Use --evaluate with the frozen V45A validation run directory')
    if min(args.noise)<0: ap.error('Negative noise')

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
    out=Path('v45a_'+('external_' if args.external else 'validation_')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    print('Output',out.resolve(),flush=True)
    stored=joblib.load(args.selector/'selector.joblib')
    if stored['names']!=NAMES: raise ValueError('Wrong candidate order')
    models={'learned':stored['models']}
    args.level=0
    if not args.external:
        readers=dict(audit.V.discover([Path(r) for r in meta['training_roots']]))
    args.device='cuda' if torch.cuda.is_available() else 'cpu'
    print('Device',args.device,flush=True)
    args.policy=joblib.load(args.v44/'v44.joblib')
    if args.evaluate:
        state=torch.load(args.evaluate/'v45a.pt',map_location='cpu',weights_only=True)
        args.transformer=Forecast(len(state['mean']))
        args.transformer.load_state_dict(state)
        args.transformer.to(args.device).eval()
    else:
        args.rng=np.random.default_rng(args.seed)
        train=[]
        for i,r in enumerate(split[split.split=='train'].itertuples(index=False),1):
            if args.limit and i>args.limit: break
            print('Training targets',i,flush=True)
            episode(r,readers[r.episode],meta,source,args,net,train,[],None,[])
        args.transformer=fit(train,out,args)
        del train
    jobs=[]
    if args.external:
        seen=set()
        args.external_past={}
        for name,read in audit.V.discover([args.external]):
            ep=audit.V.load_episode(name,read)
            sig=warp.v16.exp.signature(ep)
            if sig in set(split.telemetry_sha256): raise ValueError('Development telemetry overlap '+str(name))
            if sig in seen: continue
            seen.add(sig)
            args.external_past[sig]=np.asarray([r[1] for r in warp.v16.v10.WindowSet([ep],{0}).rows])
            jobs.append((SimpleNamespace(episode=name,split='validation',telemetry_sha256=sig),read))
            del ep
            if args.limit and len(jobs)>=args.limit: break
    else:
        jobs=[(r,readers[r.episode]) for r in split[split.split=='validation'].itertuples(index=False)]
        if args.limit: jobs=jobs[:args.limit]
    if not jobs: raise ValueError('No episodes found')
    rows=[]; log=[]; picks=[]
    for level in sorted(set(args.noise+[0])):
        args.level=level
        for i,(r,read) in enumerate(jobs,1):
            print('Noise',level,i,'/',len(jobs),Path(r.episode).name,flush=True)
            before=len(log)
            episode(r,read,meta,source,args,net,rows,log,models,picks)
            for record in log[before:]: record.update(noise=level,signature=r.telemetry_sha256)
    choices=pd.DataFrame(picks)
    choices.to_csv(out/'choices.csv',index=False)
    if len(choices): choices.groupby(['noise','model','horizon_s'])[['candidate_ms','selector_ms']].median().to_csv(out/'timings.csv')
    print('Frozen selector file bytes',(args.selector/'selector.joblib').stat().st_size)
    try:
        import psutil
        info=psutil.Process().memory_info()
        print('Process RSS MiB at reporting',round(info.rss/2**20,1),'Windows peak working set MiB',getattr(info,'peak_wset',0)/2**20 or 'unavailable')
    except ImportError: print('Install psutil for process memory reporting')
    report(rows,log,out,args)

if __name__=='__main__': main()
