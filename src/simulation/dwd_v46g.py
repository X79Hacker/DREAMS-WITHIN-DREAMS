"""V46G fixed vs adaptive 16 cm projected-geometry ablation. direct outline forecasts. Assumes logged controls are known plans."""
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


import torch
from torch import nn
import torch.nn.functional as F

def raster(points):
    m=np.zeros((180,320),bool)
    x,y=np.floor(points/6).astype(int).T
    m[y.clip(0,179),x.clip(0,319)]=1
    return m

def block(i,o,s=1):
    return nn.Sequential(nn.Conv2d(i,o,3,s,1),nn.GroupNorm(4,o),nn.SiLU(),
                         nn.Conv2d(o,o,3,1,1),nn.GroupNorm(4,o),nn.SiLU())

VARIANTS=['control','fixed_combined','metadata','static','dynamic','adaptive_combined']
# Fixed longitudinal stations in the anchor robot's frame, metres.
STATIONS=(.45,.85,1.5,2.5,4.,6.)
# per side log arc, directed tangent, signed curvature, then log width/area/perimeter
D=9
G=len(STATIONS)*D

def image_xy(z,c):
    w,h,fx,fy,cx,cy,f,l,height,ground=c
    q=z-complex(f,l)
    if np.any(q.real<=.05): return None
    p=np.c_[cx-fx*q.imag/q.real,cy+fy*(height-ground)/q.real]
    return p if np.all((p>=0)&(p<[w,h])) else None

def measure(sides):
    g=np.full(D,np.nan)
    for k,p in enumerate(sides):
        if p is None: continue
        arc=np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
        a,b=p[2]-p[0],p[-1]-p[2]
        if arc<3 or min(np.linalg.norm(a),np.linalg.norm(b))<1: continue
        turn=np.arctan2(a[0]*b[1]-a[1]*b[0],a@b)
        g[3*k:3*k+3]=[np.log(arc),np.arctan2(*(a+b)[::-1]),2*turn/arc]
    if np.isfinite(g[:6]).all():
        a,b=sides
        # Require ordered, noncrossing boundaries at the same depths.
        if np.all(a[:,0]>b[:,0]+2) and np.all(np.diff(a[:,1])<0) and np.all(np.diff(b[:,1])<0):
            ring=np.vstack([a,b[::-1],a[:1]])
            area=.5*abs(np.sum(ring[:-1,0]*ring[1:,1]-ring[:-1,1]*ring[1:,0]))
            per=np.linalg.norm(np.diff(ring,axis=0),axis=1).sum()
            if area>4: g[6:]=np.log([np.linalg.norm(a[2]-b[2]),area,per])
    return g

def candidates(z,c):
    # Disjoint sample bands prevent a single point supporting two depths.
    grid=np.arange(5,181)*.04
    coords=np.full((len(grid),2),np.nan)
    for k,sign in enumerate((-1,1)):
        q=z[z.imag*sign>0]
        q=q[np.argsort(q.real)]
        lo=q.real.searchsorted(grid-.01999)
        hi=q.real.searchsorted(grid+.01999)
        for i in np.flatnonzero(hi>lo):
            y=q.imag[lo[i]:hi[i]]
            if np.ptp(y)<=.32:
                coords[i,k]=np.median(y)
    for step in (1,):
        pool=[]
        for i in range(len(grid)-4*step):
            idx=i+np.arange(5)*step
            ys=coords[idx]
            valid=np.isfinite(ys).all(0)
            if not valid.any(): continue
            sides=[]
            for k in range(2):
                q=grid[idx]+1j*ys[:,k]
                sides.append(q if valid[k] and np.max(abs(np.diff(q)))<.45 else None)
            p=[image_xy(q,c) if q is not None else None for q in sides]
            ok=np.isfinite(measure(p)[[0,3,6]])
            if ok.any(): pool.append((i,ok,sides))
        # Prefer paired boundaries, then near to far. No overlapping intervals.
        chosen=[]
        for i,ok,sides in sorted(pool,key=lambda x:(-int(x[1][2]),x[0])):
            if all(abs(i-j)>4*step for j,_,_ in chosen):
                chosen.append((i,ok,sides))
                if len(chosen)==6: break
        yield 'adaptive_'+str(step*16)+'cm',[(grid[i],step*.16,s) for i,_,s in sorted(chosen,key=lambda x:x[0])]


WIDTH=4*G+12

def geometry(hist,indices,times,body,heading,c,chosen=None):

    # World correspondence is approximate. Require support for all five
    # stations of a side in each historical cloud before measuring a change.
    anchor=indices[-1]
    z=hist[-1]
    trees=[cKDTree(np.c_[q.real,q.imag]) for q in hist[:-1]]
    features=[]
    location=np.zeros((6,2),np.float32)
    for slot,depth in enumerate(STATIONS):
        span=max(.32,.2*depth)
        if chosen is not None:
            if slot>=len(chosen):
                features.append(np.zeros((4,D)))
                continue
            depth,span,sides=chosen[slot]
        else:
            sides=[]
            for sign in (-1,1):
                q=z[z.imag*sign>0]
                pts=[]
                for d in np.linspace(depth,depth+max(.32,.2*depth),5):
                    yy=q.imag[abs(q.real-d)<max(.025,.012*d)]
                    if not len(yy) or np.ptp(yy)>.32: break
                    pts.append(complex(d,np.median(yy)))
                sides.append(np.asarray(pts) if len(pts)==5 and np.max(abs(np.diff(pts)))<.45 else None)
        location[slot]=[depth/2,span/.32]
        now=measure([image_xy(q,c) if q is not None else None for q in sides])
        numer=np.zeros(D); denom=np.zeros(D)
        for f,tree in zip(indices[:-1],trees):
            dt=times[anchor]-times[f]
            if dt<=.001: continue
            old=[]
            for q in sides:
                if q is None or tree.query(np.c_[q.real,q.imag])[0].max()>.08:
                    old.append(None)
                else:
                    past=(body[anchor]-body[f]+q*np.exp(1j*heading[anchor]))*np.exp(-1j*heading[f])
                    old.append(image_xy(past,c))
            diff=now-measure(old)
            diff[[1,4]]=np.angle(np.exp(1j*diff[[1,4]]))
            ok=np.isfinite(diff)
            numer[ok]+=dt*diff[ok]
            denom[ok]+=dt*dt
        # Through-anchor least squares slope over valid past observations.
        slope=numer/np.maximum(denom,1e-9)
        static=(now-[4,0,0,4,0,0,6,9,6])/[2,3,.03,2,3,.03,2,3,2]
        dynamic=slope/[2,2,.05,2,2,.05,2,4,2]
        features.append([np.nan_to_num(static),dynamic,np.isfinite(now),denom>0])
    values=np.asarray(features,np.float32).transpose(1,0,2).reshape(-1).clip(-5,5)
    return np.r_[values,location.ravel()]

def both_features(hist,indices,times,body,heading,c):
    if min(indices)<0 or max(indices)>indices[-1]: raise ValueError('Bad history indices')
    args=(hist,indices,times,body,heading,c)
    method,chosen=next(candidates(hist[-1],c))
    assert method=='adaptive_16cm'
    return np.r_[geometry(*args),geometry(*args,chosen)]

def availability(data,out,split):
    arr=np.stack([r[1][20:] for r in data]).reshape(-1,2,WIDTH)
    if not np.isfinite(arr).all(): raise ValueError('Invalid geometry')
    rows=[]
    for i,name in enumerate(['fixed','adaptive16']):
        flags=arr[:,i,2*G:4*G].reshape(-1,2,6,D)
        for j,kind in enumerate(['static','dynamic']):
            x=flags[:,j]
            rows.append(dict(sampling=name,feature=kind,side_fraction=x[:,:,[0,3]].mean(),
                strip_fraction=x[:,:,6].mean(),any_strip=x[:,:,6].any(1).mean()))
    table=pd.DataFrame(rows)
    table.to_csv(out/(split+'_support.csv'),index=False)
    print(split,'support weighted by forecast rows',table.round(4).to_string(index=False),flush=True)

def branch(u,variant):
    if variant not in VARIANTS: raise ValueError(variant)
    start=20 if variant=='fixed_combined' else 20+WIDTH
    g=u[:,start:start+WIDTH].clone()
    if variant=='control': g.zero_()
    if variant in ('metadata','dynamic'): g[:,:G]=0
    if variant in ('metadata','static'): g[:,G:2*G]=0
    return g

class Outline(nn.Module):
    def __init__(self,attention):
        super().__init__()
        self.enc=nn.Sequential(block(9,24,2),block(24,48,2),block(48,64,2))
        self.cond=nn.Sequential(nn.Linear(20,64),nn.SiLU(),nn.Linear(64,128))
        self.dec=nn.Sequential(block(64,64),nn.Conv2d(64,64,1),nn.PixelShuffle(4),
                               nn.Conv2d(4,4,3,1,1),nn.PixelShuffle(2))
        self.register_buffer('coords',torch.stack(torch.meshgrid(torch.linspace(-1,1,180),
                            torch.linspace(-1,1,320),indexing='ij'))[None])
        self.attention=attention
        if attention:
            self.pos=nn.Parameter(torch.randn(1,360,64)*.02)
            self.tokens=nn.Linear(1,64)
            self.mix=nn.Sequential(*[nn.TransformerEncoderLayer(64,4,128,0.,
                batch_first=True,norm_first=True) for _ in range(2)])
        else:
            self.mix=block(64,64)

        self.geo=nn.Sequential(nn.Linear(WIDTH,64,bias=False),nn.SiLU(),nn.Linear(64,128,bias=False))
        nn.init.zeros_(self.geo[-1].weight)

    def forward(self,x,u,variant):
        n=x.size(0)
        z=self.enc(torch.cat([x,self.coords.expand(n,-1,-1,-1)],1))
        cond=self.cond(u[:,:20])
        cond=cond+self.geo(branch(u,variant))
        a,b=cond.chunk(2,1)
        z=z*(1+a[:,:,None,None])+b[:,:,None,None]
        if self.attention:
            patches=F.adaptive_avg_pool2d(x[:,:6],(6,10)).flatten(1)
            q=self.tokens(patches.unsqueeze(-1)*20)+self.pos
            q=q+F.adaptive_avg_pool2d(z,(6,10)).flatten(2).transpose(1,2).repeat(1,6,1)
            r=self.mix(q).reshape(n,6,60,64).mean(1).transpose(1,2).reshape(n,64,6,10)
            z=z+F.interpolate(r,z.shape[-2:],mode='bilinear',align_corners=False)
        else:
            z=z+self.mix(z)

        return self.dec(z)[:,0,:180]

def batch(data,ids,device):
    packed=np.stack([data[i][0] for i in ids])
    a=torch.from_numpy(np.unpackbits(packed,axis=-1)).float().to(device)
    u=torch.from_numpy(np.stack([data[i][1] for i in ids])).to(device)
    return a[:,:7],u,a[:,7]

def audit_batch(data,device):
    # Verify separation at the packed input/target boundary.
    packed,u=data[0][:2]
    changed=packed.copy()
    changed[7]^=255
    x,a,y=batch(data,[0],device)
    x2,a2,y2=batch([(changed,u)],[0],device)
    if not (torch.equal(x,x2) and torch.equal(a,a2) and not torch.equal(y,y2)):
        raise RuntimeError('Target separation failed')
    print('Packed target separation passed',flush=True)

def train_pair(data,out,args):
    if not data: raise ValueError('No training data')
    audit_batch(data,args.device)
    availability(data,out,'train')
    names=VARIANTS
    nets=[]
    for name in names:
        torch.manual_seed(args.seed)
        model=Outline(True).to(args.device)
        nets.append((name,model,torch.optim.AdamW(model.parameters(),lr=.0005)))
        print(name,sum(p.numel() for p in model.parameters()),flush=True)
    for _,m,_ in nets[1:]:
        if not all(torch.equal(a,b) for a,b in zip(nets[0][1].parameters(),m.parameters())):
            raise RuntimeError('Initial parameter mismatch')
    print('Matched initial weights verified')
    rng=np.random.default_rng(args.seed)
    for epoch in range(args.epochs):
        order=rng.permutation(len(data))
        totals=np.zeros(len(names))
        for k in range(0,len(data),args.batch_size):
            ids=order[k:k+args.batch_size]
            x,u,y=batch(data,ids,args.device)
            for i,(name,m,opt) in enumerate(nets):
                opt.zero_grad(set_to_none=True)
                z=m(x,u,name)
                p=z.sigmoid()
                dice=1-((2*(p*y).sum((1,2))+1)/(p.sum((1,2))+y.sum((1,2))+1)).mean()
                loss=dice+F.binary_cross_entropy_with_logits(z,y,pos_weight=z.new_tensor(12.))
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
                opt.step()
                totals[i]+=loss.item()*len(ids)
            if k%(args.batch_size*250)==0: print('Epoch',epoch+1,k,'/',len(data),flush=True)
        print('Epoch',epoch+1,'/'.join(names)+' loss',totals/len(data),flush=True)
        tmp=out/'temp.pt'
        torch.save({name:m.state_dict() for name,m,_ in nets},tmp)
        tmp.replace(out/'v46g.pt')

def evaluate(data,out,args):
    if not data: raise ValueError('No validation windows')
    audit_batch(data,args.device)
    availability(data,out,'eval')
    state=torch.load((args.evaluate or out)/'v46g.pt',map_location='cpu',weights_only=True)
    models={}
    for label in VARIANTS:
        m=Outline(True)
        m.load_state_dict(state[label])
        models[label]=m.to(args.device).eval()
    rows=[]
    with torch.no_grad():
        for k in range(0,len(data),args.batch_size):
            ids=range(k,min(k+args.batch_size,len(data)))
            x,u,y=batch(data,ids,args.device)
            results={label:(m(x,u,label)>0).cpu().numpy() for label,m in models.items()}
            for j,i in enumerate(ids):
                _,_,meta,ref=data[i]
                tree=cKDTree(ref)
                for label,masks in results.items():
                    rows.append(dict(**meta,method=label,**score(masks[j],ref,tree)))
                if i<15:
                    from PIL import Image
                    panel=np.concatenate([x[j,6].cpu().numpy(),*[results[label][j] for label in VARIANTS],y[j].cpu().numpy()],1)
                    Image.fromarray(((1-panel)*255).astype('uint8')).save(out/f"sample_{i}_{meta['horizon_s']}s.png")
    df=pd.DataFrame(rows)
    df.to_csv(out/'predictions.csv',index=False)
    base=args.baseline
    if base is None and args.external and Path(args.external).name.lower()=='world model6':
        base=Path('v46_external_20261216_200129_393063')
    if base and (base/'windows.csv').exists():
        old=pd.read_csv(base/'windows.csv')
        keys=['episode','window','anchor','target','horizon_s']
        target=df[df.method=='control'][keys]
        for label in ['v46a','v46b']:
            ref=old[old.method==label]
            if args.limit: ref=ref[ref.episode.isin(target.episode)]
            test=target.merge(ref[keys],how='outer',indicator=True,validate='one_to_one')
            if not (test._merge=='both').all(): raise ValueError('Prior V46 window mismatch. Check --baseline')
            df=pd.concat([df,ref[df.columns]],ignore_index=True)
    elif args.baseline: raise FileNotFoundError(base/'windows.csv')
    df.to_csv(out/'windows.csv',index=False)
    ep=df.groupby(['horizon_s','method','episode'])[['f1_24','f1_12','coverage_24','precision_24','chamfer','gap95','empty']].mean()
    ep.to_csv(out/'episodes.csv')
    print(ep.groupby(level=[0,1]).mean().round(5).to_string())
    rng=np.random.default_rng(46)
    rows=[]
    for h,g in ep.groupby(level=0):
        for label in VARIANTS:
            for ref in VARIANTS[:VARIANTS.index(label)]+sorted(set(df.method)-set(VARIANTS)):
                d=g.xs(label,level=1)-g.xs(ref,level=1)
                x=d.f1_24.to_numpy()
                lo,hi=np.quantile(rng.choice(x,(3000,len(x))).mean(1),[.025,.975]) if len(x)>1 else (np.nan,np.nan)
                rows.append(dict(horizon=h,model=label,reference=ref,episodes=len(x),wins=sum(x>0),
                    gain=x.mean(),low=lo,high=hi,strict_gain=d.f1_12.mean(),coverage_gain=d.coverage_24.mean(),
                    chamfer_reduction=-d.chamfer.mean(),empty_change=d['empty'].mean()))
    r=pd.DataFrame(rows)
    r.to_csv(out/'paired.csv',index=False)
    print('Primary 2s adaptive_combined vs fixed_combined. Descriptive paired episode intervals.')
    print(r[r.model=='adaptive_combined'].round(5).to_string(index=False))
    print('Saved',out.resolve())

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
        hist=[]
        for f in past[i][-5:]:
            if f>a: raise ValueError("Future observation in input")
            rel=(body[f]-body[a]+np.exp(1j*heading[f])*lift(points(f),c,12))*np.exp(-1j*heading[a])
            hist.append(rel)
        if len(hist)!=5: raise ValueError('Expected five past indices')
        geo=both_features(hist,past[i][-5:],times,body,heading,c)
        js=np.array([j for _,j in pairs])
        ex,_=motion.examples(d,[a],[js])
        p,cmd,idx,_=motion.batch(ex,'cpu')
        with torch.no_grad():
            pred=net(p,cmd,idx,'odometry')[0].numpy()
        if not np.isfinite(pred).all(): raise ValueError('Nonfinite pose')
        for (h,j),(x,y,angle) in zip(pairs,pred):
            view=[render(z,c,complex(x,y),angle) for z in hist+[clouds['r12']]]
            ref=points(j)
            packed=np.packbits(np.stack(view+[raster(points(a)),raster(ref)]),axis=-1)
            controls=ex[0][1][:j-a]
            plan=np.stack([chunk.mean(0) if len(chunk) else np.zeros(3) for chunk in np.array_split(controls,5)])
            u=np.r_[plan.ravel(),x,y,np.sin(angle),np.cos(angle),h,geo].astype(np.float32)
            if row.split=='train':
                rows.append((packed,u))
            else:
                turn='sharp' if abs(np.angle(np.exp(1j*(clean_yaw[j]-clean_yaw[a])),deg=True))>=15 else 'other'
                rows.append((packed,u,dict(episode=row.episode,window=i,anchor=a,target=j,horizon_s=h,turn=turn),ref))
    log.extend(counts.values())

def main():
    global audit,warp,motion,torch
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v19c-run',type=Path,default=Path('v19c_20261215_004034_473452'))
    ap.add_argument('--run',type=Path,default=Path('v28_memory_20261215_164919_345468'))
    ap.add_argument('--limit',type=int,default=0,help='Smoke test episodes per split')
    ap.add_argument('--experiment',type=Path,default=Path('v42b_motion_20261216_121218_574549'))
    ap.add_argument('--external',type=Path)
    ap.add_argument('--baseline',type=Path)
    ap.add_argument('--evaluate',type=Path)
    ap.add_argument('--epochs',type=int,default=6)
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--seed',type=int,default=46)
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    if args.self_test:
        import tempfile
        torch.set_num_threads(2)
        args.device='cpu'
        args.batch_size=2
        args.epochs=1
        args.external=args.evaluate=args.baseline=None
        c=(1920,1080,900,900,960,540,0,0,.2,0)
        t=np.array([0.,.14,.37,.57,.8])
        q=np.arange(.3,8,.003)
        z=np.r_[q+.35j,q-.35j]
        def check(body,hist):
            return geometry(hist,np.arange(5),t,body,np.zeros(5),c)[:4*G].reshape(4,-1)
        still=check(t*0,[z]*5)
        assert still[3,6] and np.allclose(still[1],0)
        moving=check(t*.3,[z]*5)
        assert moving[1,6]>0 and moving[1,7]>0 and moving[1,8]>0
        assert not check(t*.3,[z[:0]]*4+[z])[3].any()
        moving=both_features([z]*5,np.arange(5),t,t*.3,np.zeros(5),c)
        u=torch.from_numpy(np.r_[np.zeros(20,np.float32),moving])[None]
        assert branch(u,'metadata')[:,:2*G].count_nonzero()==0
        assert branch(u,'static')[:,G:2*G].count_nonzero()==0
        assert branch(u,'dynamic')[:,:G].count_nonzero()==0
        assert branch(u,'adaptive_combined')[0,G+7]>0
        assert not both_features([z[:0]]*5,np.arange(5),t,t*.3,np.zeros(5),c)[WIDTH:].any()
        print('Stationary, approaching and missing support tests passed')
        data=[]
        for i in range(4):
            m=np.zeros((8,180,320),bool)
            m[:,:,100+i:103+i]=True
            m[7]=np.roll(m[7],3,axis=1)
            meta=dict(episode=str(i),window=0,anchor=10,target=30,horizon_s=2.,turn='other')
            data.append((np.packbits(m,axis=-1),np.r_[np.zeros(20,np.float32),moving.ravel()],meta,
                         (np.argwhere(m[7])[:,::-1]+.5)*6))
        with tempfile.TemporaryDirectory() as folder:
            train_pair(data,Path(folder),args)
            evaluate(data,Path(folder),args)
        print('Synthetic self-test passed')
        return
    args.draw=1
    if min(args.epochs,args.batch_size)<1: ap.error('Positive epochs and batch size required')
    if args.external and not args.evaluate: ap.error('Supply --evaluate PATH to trained run')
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
    out=Path('v46g_'+('external_' if args.external else 'validation_')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    print('Output',out.resolve(),flush=True)
    args.level=0
    args.device='cuda' if torch.cuda.is_available() else 'cpu'
    print('Device',args.device,flush=True)
    if not args.external:
        readers=dict(audit.V.discover([Path(r) for r in meta['training_roots']]))
    if not args.evaluate:
        tr=[]
        for i,r in enumerate(split[split.split=='train'].itertuples(index=False),1):
            if args.limit and i>args.limit: break
            print('Prepare train',i,flush=True)
            episode(r,readers[r.episode],meta,source,args,net,tr,[],None,[])
        train_pair(tr,out,args)
        del tr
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
    rows=[]; log=[]
    for i,(r,read) in enumerate(jobs,1):
        print('Validation',i,'/',len(jobs),flush=True)
        episode(r,read,meta,source,args,net,rows,log,None,[])
    pd.DataFrame(log).to_csv(out/'manifest.csv',index=False)
    evaluate(rows,out,args)

if __name__=='__main__': main()
