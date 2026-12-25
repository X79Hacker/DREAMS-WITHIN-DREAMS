"""V50 visible BEV outline forecast comparison. direct outline forecasts. Assumes logged controls are known plans."""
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

# Camera-centred horizontal plane, 2 cm cells, 3.2 m across and 3.2 m ahead.
S=160
CELL=.02
def grids(u):
    fx,fy,cx,cy,height=u[:,60:].reshape(-1,5,1,1).unbind(1)
    def mesh(h,w):
        return torch.meshgrid(torch.arange(h,device=u.device)+.5,torch.arange(w,device=u.device)+.5,indexing='ij')
    v,x=mesh(180,320)
    d=fy*height/(v-cy).clamp_min(.0001)
    right=(x-cx)*d/fx
    g=torch.stack((2*right/(S*CELL),2*d/(S*CELL)-1),-1)
    valid=(v>cy)&(d>.05)&(g.abs()<1).all(-1)
    g=g.clamp(-2,2)
    row,col=mesh(S,S)
    projx=cx+fx*(col-S/2)/row
    projy=cy+fy*height/(CELL*row)
    inv=torch.stack((projx/160-1,projy/90-1),-1)
    return g,valid,inv

def splat(a,gr):
    g,ok,_=gr
    ij=((g+1)*(S/2)).long().clamp(0,S-1)
    ind=(ij[...,1]*S+ij[...,0]).flatten(1)
    out=a.new_zeros(a.size(0),a.size(1),S*S)
    out.scatter_add_(2,ind[:,None].expand(-1,a.size(1),-1),(a*ok[:,None]).flatten(2))
    return out.view(a.size(0),a.size(1),S,S).clamp_max(1)

def labels(y,gr):
    # Visible outline occupancy only. Exclude cells without a projected pixel.
    target,mask=splat(torch.stack((y,torch.ones_like(y)),1),gr).unbind(1)
    return target,mask

def aux_loss(b,t,mask):
    p=b.sigmoid()*mask
    dice=1-(2*(p*t).sum((1,2))+1)/(p.sum((1,2))+t.sum((1,2))+1)
    ce=F.binary_cross_entropy_with_logits(b,t,pos_weight=b.new_tensor(12.),reduction='none')
    return (dice+(ce*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)).mean()


VARIANTS=['control','v50a','v50b','v50c','v50d']
TRAJ={'v50d'}

def rollout(d,a,last,net):
    # Only observed poses through a. Command intervals through last are treated as planned.
    pos=d.iloc[max(0,a-8):a+1]
    z=pos.gt_x_m.to_numpy(float)+1j*pos.gt_y_m.to_numpy(float)
    yaw=np.unwrap(np.deg2rad(pos.gt_yaw_deg.to_numpy(float)))
    plan=d.iloc[max(0,a-8):last+1]
    l,r=plan[['u_left','u_right']].to_numpy(float)[:-1].T
    dt=np.diff(plan.sim_time_s.to_numpy(float))
    cmd=np.column_stack(((l+r)/2,r-l,dt))
    n=len(z)-1
    past=np.zeros((8,6))
    if n:
        ds=np.diff(z)*np.exp(-.5j*(yaw[1:]+yaw[:-1]))
        rates=np.column_stack((ds.real,np.diff(yaw)))/np.maximum(dt[:n,None],1e-5)
        rates[dt[:n]<=0]=0
        past[-n:]=np.column_stack((cmd[:n],rates,np.ones(n)))
    c=cmd[n:]
    if np.any(dt<0) or not np.isfinite(cmd).all(): raise ValueError('Bad plan')
    with torch.no_grad():
        path=net(torch.Tensor(past[None]),torch.Tensor(c[None]),torch.arange(len(c))[None],'odometry')[0].numpy()
    if not np.isfinite(path).all(): raise ValueError('Nonfinite predicted trajectory')
    return c,path

def conditioning(c,path,h):
    # Five original command chunks plus predicted end poses and mean segment rates.
    chunks=np.array_split(np.arange(len(c)),5)
    plan=[]; tokens=[]; prev=np.zeros(3); elapsed=0.
    for ids in chunks:
        if not len(ids):
            plan.append(np.zeros(3)); tokens.append(np.zeros(8)); continue
        plan.append(c[ids].mean(0))
        end=path[ids[-1]]
        dt=c[ids,2].sum()
        elapsed+=dt
        delta=end-prev
        v=(delta[0]*np.cos((prev[2]+end[2])/2)+delta[1]*np.sin((prev[2]+end[2])/2))
        tokens.append([end[0],end[1],np.sin(end[2]),np.cos(end[2]),
                       v/max(dt,1e-5),delta[2]/max(dt,1e-5),elapsed/h,1.])
        prev=end
    x,y,r=path[-1]
    return np.r_[np.ravel(plan),x,y,np.sin(r),np.cos(r),h,np.ravel(tokens)].astype(np.float32)

class Outline(nn.Module):
    def __init__(self,variant):
        super().__init__()
        self.enc=nn.Sequential(block(9,24,2),block(24,48,2),block(48,64,2))
        self.cond=nn.Sequential(nn.Linear(20,64),nn.SiLU(),nn.Linear(64,128))
        self.dec=nn.Sequential(block(64,64),nn.Conv2d(64,64,1),nn.PixelShuffle(4),
                               nn.Conv2d(4,4,3,1,1),nn.PixelShuffle(2))
        self.register_buffer('coords',torch.stack(torch.meshgrid(torch.linspace(-1,1,180),
                            torch.linspace(-1,1,320),indexing='ij'))[None])
        attention=True
        self.variant=variant
        if attention:
            self.pos=nn.Parameter(torch.randn(1,360,64)*.02)
            self.tokens=nn.Linear(1,64)
            self.mix=nn.Sequential(*[nn.TransformerEncoderLayer(64,4,128,0.,
                batch_first=True,norm_first=True) for _ in range(2)])
        else:
            self.mix=block(64,64)


        if variant in VARIANTS:
            self.local=nn.Conv2d(24,8,1)
            self.region=nn.Conv2d(48,8,1)
            self.context=nn.Conv2d(64,8,1)
            self.refine=nn.Sequential(block(25,16),nn.Conv2d(16,4,1),nn.PixelShuffle(2))
            nn.init.zeros_(self.refine[-2].weight)
            nn.init.zeros_(self.refine[-2].bias)
        if variant in VARIANTS:
            self.temporal=nn.TransformerEncoderLayer(64,4,128,0.,batch_first=True,norm_first=True)
            self.time_weight=nn.Linear(64,1)
            nn.init.zeros_(self.time_weight.weight)
            nn.init.zeros_(self.time_weight.bias)
        if variant in VARIANTS:
            self.plan=nn.Linear(3,64)
            self.order=nn.Parameter(torch.randn(1,5,64)*.02)
            self.cross=nn.MultiheadAttention(64,4,batch_first=True)
            nn.init.zeros_(self.cross.out_proj.weight)
            nn.init.zeros_(self.cross.out_proj.bias)

        if variant!='control':
            self.bev=nn.Sequential(nn.Conv2d(64,16,1),nn.SiLU())
            self.boundary=nn.Sequential(block(22,24),block(24,16),nn.Conv2d(16,1,1))
            self.fusion=nn.Conv2d(2,1,3,padding=1)
            nn.init.zeros_(self.fusion.weight)
            nn.init.zeros_(self.fusion.bias)
        if variant in TRAJ:
            self.traj=nn.Linear(8,64,bias=False)
            nn.init.zeros_(self.traj.weight)

    def forward(self,x,u,variant,gr):
        assert variant==self.variant
        n=x.shape[0]
        fine=self.enc[0](torch.cat([x,self.coords.expand(n,-1,-1,-1)],1))
        mid=self.enc[1](fine)
        z=self.enc[2](mid)
        a,b=self.cond(u[:,:20]).chunk(2,1)
        z=z*(1+a[:,:,None,None])+b[:,:,None,None]
        patches=F.adaptive_avg_pool2d(x[:,:6],(6,10)).flatten(1)
        q=self.tokens(patches.unsqueeze(-1)*20)+self.pos
        q=q+F.adaptive_avg_pool2d(z,(6,10)).flatten(2).transpose(1,2).repeat(1,6,1)
        q=self.mix(q)
        if variant in VARIANTS:
            plan=self.plan(u[:,:15].reshape(n,5,3))+self.order
            if variant in TRAJ:
                plan=plan+self.traj(u[:,20:60].reshape(n,5,8))
            q=q+self.cross(q,plan,plan,need_weights=False)[0]
        q=q.reshape(n,6,60,64)
        if variant in VARIANTS:
            # Five historical projections and one persistent map per spatial location.
            seq=q.transpose(1,2).reshape(n*60,6,64)
            weights=self.time_weight(self.temporal(seq)).softmax(1)
            pooled=(seq*weights).sum(1).reshape(n,60,64)
        else:
            pooled=q.mean(1)
        r=pooled.transpose(1,2).reshape(n,64,6,10)
        def resize(t,shape):
            return F.interpolate(t,shape,mode='bilinear',align_corners=False)
        z=z+resize(r,z.shape[-2:])
        b=None
        if variant!='control':
            g,valid,inv=gr
            # x already contains five past outlines and persistent memory
            # warped using predicted motion. No target tensor enters this call.
            spatial=F.grid_sample(self.bev(z),inv,align_corners=False)
            b=self.boundary(torch.cat([spatial,splat(x[:,:6],gr)],1))[:,0]
            rendered=F.grid_sample(b[:,None],g,align_corners=False)
            if variant=='v50b':
                return rendered[:,0].masked_fill(~valid,-12.),b
        logits=self.dec(z)[:,:,:180]
        if variant in VARIANTS:
            size=fine.shape[-2:]
            fused=torch.cat([self.local(fine),resize(self.region(mid),size),
                             resize(self.context(z),size),F.avg_pool2d(logits,2)],1)
            logits=logits+self.refine(fused)
        if variant in ('v50c','v50d'):
            logits=logits+self.fusion(torch.cat((logits,rendered),1))*valid[:,None]
        return logits[:,0],b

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
    names=VARIANTS
    nets=[]
    for name in names:
        torch.manual_seed(args.seed)
        model=Outline(name).to(args.device)
        nets.append((name,model,torch.optim.AdamW(model.parameters(),lr=.0005)))
        print(name,sum(p.numel() for p in model.parameters()),flush=True)
    shared={}
    for _,m,_ in nets:
        for key,p in m.named_parameters():
            if key in shared and not torch.equal(p,shared[key]): raise RuntimeError(key)
            shared[key]=p
    print('Matched initial weights verified')
    rng=np.random.default_rng(args.seed)
    for epoch in range(args.epochs):
        order=rng.permutation(len(data))
        totals=np.zeros(len(names))
        for k in range(0,len(data),args.batch_size):
            ids=order[k:k+args.batch_size]
            x,u,y=batch(data,ids,args.device)
            gr=grids(u)
            t,mask=labels(y,gr)
            for i,(name,m,opt) in enumerate(nets):
                opt.zero_grad(set_to_none=True)
                z,b=m(x,u,name,gr)
                p=z.sigmoid()
                dice=1-((2*(p*y).sum((1,2))+1)/(p.sum((1,2))+y.sum((1,2))+1)).mean()
                loss=dice+F.binary_cross_entropy_with_logits(z,y,pos_weight=z.new_tensor(12.))
                if b is not None: loss=loss+.25*aux_loss(b,t,mask)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
                opt.step()
                totals[i]+=loss.item()*len(ids)
            if k%(args.batch_size*250)==0: print('Epoch',epoch+1,k,'/',len(data),flush=True)
        print('Epoch',epoch+1,'/'.join(names)+' loss',totals/len(data),flush=True)
        tmp=out/'temp.pt'
        torch.save({name:m.state_dict() for name,m,_ in nets},tmp)
        tmp.replace(out/'v50.pt')

def evaluate(data,out,args):
    if not data: raise ValueError('No validation windows')
    audit_batch(data,args.device)
    state=torch.load((args.evaluate or out)/'v50.pt',map_location='cpu',weights_only=True)
    models={}
    for label in VARIANTS:
        m=Outline(label)
        m.load_state_dict(state[label])
        models[label]=m.to(args.device).eval()
    rows=[]; audit_rows=[]
    with torch.no_grad():
        for k in range(0,len(data),args.batch_size):
            ids=range(k,min(k+args.batch_size,len(data)))
            x,u,y=batch(data,ids,args.device)
            gr=grids(u)
            t,mask=labels(y,gr)
            results={}
            diagnostics={}
            fraction=((y*gr[1]).sum((1,2))/y.sum((1,2)).clamp_min(1)).cpu().numpy()
            for label,m in models.items():
                z,b=m(x,u,label,gr)
                results[label]=(z>0).cpu().numpy()
                if b is not None:
                    pred=(b>0)*mask
                    diagnostics[label]=((2*(pred*t).sum((1,2)))/(pred.sum((1,2))+t.sum((1,2))).clamp_min(1)).cpu().numpy()
                    if k==0:
                        from PIL import Image
                        panel=torch.cat([pred[0],t[0]],1)
                        Image.fromarray(((1-panel)*255).byte().cpu().numpy()).save(out/(label+'_bev_pred_target.png'))
            for j,i in enumerate(ids):
                _,_,meta,ref=data[i]
                audit_rows.append(dict(**meta,grid_coverage=fraction[j],**{k:v[j] for k,v in diagnostics.items()}))
                tree=cKDTree(ref)
                for label,masks in results.items():
                    rows.append(dict(**meta,method=label,**score(masks[j],ref,tree)))
                if i<15:
                    from PIL import Image
                    panel=np.concatenate([x[j,6].cpu().numpy(),*[results[label][j] for label in VARIANTS],y[j].cpu().numpy()],1)
                    Image.fromarray(((1-panel)*255).astype('uint8')).save(out/f"sample_{i}_{meta['horizon_s']}s.png")
    check=pd.DataFrame(audit_rows)
    check.to_csv(out/'bev_audit.csv',index=False)
    print('Grid coverage and visible BEV Dice, episode means')
    print(check.groupby(['horizon_s','episode'])[['grid_coverage']+VARIANTS[1:]].mean().groupby(level=0).mean())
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
    print('Primary 2s v50c vs control. Descriptive paired episode intervals.')
    print(r.round(5).to_string(index=False))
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
            if f<0 or f>a: raise ValueError("Future observation in input")
            rel=(body[f]-body[a]+np.exp(1j*heading[f])*lift(points(f),c,12))*np.exp(-1j*heading[a])
            hist.append(rel)
        if len(hist)!=5: raise ValueError('Expected five past indices')
        commands,path=rollout(d,a,max(j for h,j in pairs),net)
        for h,j in pairs:
            x,y,angle=path[j-a-1]
            view=[render(z,c,complex(x,y),angle) for z in hist+[clouds['r12']]]
            ref=points(j)
            packed=np.packbits(np.stack(view+[raster(points(a)),raster(ref)]),axis=-1)
            w,hh,fx,fy,cx,cy,_,_,height,ground=c
            u=np.r_[conditioning(commands[:j-a],path[:j-a],h),fx*320/w,fy*180/hh,cx*320/w,cy*180/hh,height-ground].astype(np.float32)
            if row.split=='train':
                rows.append((packed,u))
            else:
                turn='sharp' if abs(np.angle(np.exp(1j*(clean_yaw[j]-clean_yaw[a])),deg=True))>=15 else 'other'
                rows.append((packed,u,dict(episode=row.episode,window=i,anchor=a,target=j,horizon_s=h,turn=turn),ref))
    log.extend(counts.values())

@torch.no_grad()
def audit_grid(data,out,args):
    records=[]
    for k in range(0,len(data),args.batch_size):
        ids=range(k,min(k+args.batch_size,len(data)))
        _,u,y=batch(data,ids,args.device)
        gr=grids(u)
        t,mask=labels(y,gr)
        rendered=F.grid_sample(t[:,None],gr[0],align_corners=False)[:,0]
        pred=(rendered>.5)&gr[1]
        coverage=(y*gr[1]).sum((1,2))/y.sum((1,2)).clamp_min(1)
        dice=(2*(pred*y).sum((1,2)))/(pred.sum((1,2))+y.sum((1,2))).clamp_min(1)
        for j,i in enumerate(ids):
            records.append(dict(**data[i][2],grid_coverage=coverage[j].item(),
                  roundtrip_dice=dice[j].item(),empty_bev=int(not t[j].any())))
    if not records: raise ValueError('No evaluation windows')
    df=pd.DataFrame(records)
    df.to_csv(out/'grid_check.csv',index=False)
    print('Target projection diagnostic only, equal episode means')
    print(df.groupby(['horizon_s','episode'])[['grid_coverage','roundtrip_dice','empty_bev']].mean().groupby(level=0).mean())
    print('Saved',out.resolve())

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
    ap.add_argument('--audit-only',action='store_true',help='Check target grid coverage without training')
    args=ap.parse_args()
    if args.self_test:
        import tempfile
        torch.set_num_threads(2)
        args.device='cpu'
        args.batch_size=2
        args.epochs=1
        args.external=args.evaluate=args.baseline=None
        x=torch.rand(2,7,180,320)
        cam=[150,150,160,90,.2]
        u=torch.rand(2,65)
        u[:,60:]=torch.tensor(cam)
        gr=grids(u)
        assert gr[1][:,120,160].all() and not gr[1][:,80,160].any()
        assert abs(float(gr[0][0,120,160,1])-(2*30/30.5/3.2-1))<1e-5
        u[:,19]=torch.tensor([2.,5.])
        with torch.no_grad():
            for name in VARIANTS:
                torch.manual_seed(46)
                y,b=Outline(name).eval()(x,u,name,gr)
                if name=="v50b": continue
                if name=='control': ref=y
                torch.testing.assert_close(y,ref,atol=1e-5,rtol=1e-5)
        print('Direct path initial logits matched')
        data=[]
        for i in range(10):
            m=np.zeros((8,180,320),bool)
            m[:,:,100+i:103+i]=True
            m[7]=np.roll(m[7],3,axis=1)
            meta=dict(episode=str(i),window=0,anchor=10,target=30,horizon_s=H[i%5],turn='other')
            data.append((np.packbits(m,axis=-1),np.r_[conditioning(np.tile([.2,0.,.1],(10,1)),np.zeros((10,3)),H[i%5]),cam].astype(np.float32),meta,
                         (np.argwhere(m[7])[:,::-1]+.5)*6))
        with tempfile.TemporaryDirectory() as folder:
            audit_grid(data,Path(folder),args)
            train_pair(data,Path(folder),args)
            evaluate(data,Path(folder),args)
        print('Synthetic self-test passed')
        return
    args.draw=1
    if min(args.epochs,args.batch_size)<1: ap.error('Positive epochs and batch size required')
    if args.external and not args.evaluate and not args.audit_only: ap.error('Supply --evaluate PATH to trained run')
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
    out=Path('v50_'+('external_' if args.external else 'validation_')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    print('Output',out.resolve(),flush=True)
    args.level=0
    args.device='cuda' if torch.cuda.is_available() else 'cpu'
    print('Device',args.device,flush=True)
    if not args.external:
        readers=dict(audit.V.discover([Path(r) for r in meta['training_roots']]))
    if not args.evaluate and not args.audit_only:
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
    if args.audit_only: return audit_grid(rows,out,args)
    evaluate(rows,out,args)

if __name__=='__main__': main()
