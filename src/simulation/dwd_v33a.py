"""V33A: matched fine-tuning of V31B persistent fusion with masked auxiliary losses.
Supervise current metric map geometry from both forecast branches. Frozen upstream
models. Simulator history, logged command plan. Development split only."""
import os,copy
from pathlib import Path
import argparse,json
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
def lift(p,c,limit):
    w,h,fx,fy,cx,cy,f,l,m,plane=c
    x,y=p[p[:,1]>cy].T
    z=fy*(m-plane)/(y-cy)
    ok=(z>.05)&(z<=limit)
    return complex(f,l)+z[ok]*(1-1j*(x[ok]-cx)/fx)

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

from scipy.fft import dct
X=np.arange(9)*.05
def describe(rel):
    # Row 0 is the missing token. Rows 1..8 cover four strips on either side.
    table=np.zeros((9,16),np.float32)
    token=np.zeros(len(rel),np.uint8)
    counts=np.zeros(4,int)
    for j,start in enumerate((.15,.55,.95,1.35)):
        sides=[]; strict=0
        strip=(rel.real>=start)&(rel.real<start+.4)
        for k,sign in enumerate((1,-1)):
            row=1+2*j+k
            y=np.full(9,np.nan)
            for i,x in enumerate(start+X):
                q=sign*rel.imag[np.abs(rel.real-x)<=.024]
                q=q[q>0]
                if len(q) and np.ptp(q)>.12:
                    y[:]=np.nan
                    break
                if len(q) and np.ptp(q)<=.12: y[i]=sign*np.median(q)
            valid=np.isfinite(y)
            strict+=int(valid.all() and np.max(np.abs(np.diff(y)))<=.12)
            # At most two missing interior stations, no extrapolation or large gaps.
            ids=np.flatnonzero(valid)
            if len(ids)<7 or not valid[0] or not valid[-1] or max(np.diff(ids))>2:
                continue
            y=np.interp(X,X[ids],y[ids])
            if np.max(np.abs(np.diff(y)))>.12: continue
            a,b,c=np.polyfit(X-.2,y,2)
            fit=a*(X-.2)**2+b*(X-.2)+c
            rms=np.sqrt(np.mean((fit-y)**2))
            arc=np.hypot(.05,np.diff(y)).sum()
            residual=y-np.linspace(y[0],y[-1],9)
            spec=np.abs(np.fft.rfft(residual[:-1]))/4
            cos=dct(residual,norm='ortho')/3
            support=valid.mean()*np.exp(-rms/.04)
            u=table[row]
            u[:4]=[c,np.arctan(b),(arc-.4)/.1,1]
            u[4:6]=[2*a/(1+b*b)**1.5,1]
            u[10:]=[spec[1]/.01,spec[2]/.005,cos[1]/.005,cos[2]/.01,1,support]
            sides.append((row,y,arc))
            ok=strip&(sign*rel.imag>0)&(np.abs(rel.imag-np.interp(rel.real,start+X,y))<=.07)
            token[ok]=row
            counts[1]+=1
        counts[0]+=strict
        counts[3]+=int(strict==2)
        if len(sides)==2:
            (r,y0,l0),(s,y1,l1)=sides
            width=y0-y1
            area=.025*np.sum(width[:-1]+width[1:])
            perimeter=l0+l1+width[0]+width[-1]
            table[[r,s],6:10]=[width[4],area/.4,perimeter/3,1]
            counts[2]+=1

    return table

def targets(rel):
    # Undo V32B scaling before clipping. Keep physical units. One region per strip.
    u=describe(rel)[1:].astype(float)
    vals=u[:,[0,1,2,4,10,11,12,13]].copy()
    vals[:,1]=np.degrees(vals[:,1])
    vals[:,2]=.4+.1*vals[:,2]
    vals[:,4:]*=[.01,.005,.005,.01]
    vals[u[:,3]==0]=np.nan
    reg=u[::2,6:9]*[1,.4,3]
    reg[u[::2,9]==0]=np.nan
    return np.r_[vals.ravel(),reg.ravel()]

def project_bev(rel,count,age,pose,c):
    w,h,fx,fy,cx,cy,f,l,m,plane=c
    dx,dy,ang=pose
    v=(rel-complex(dx,dy))*np.exp(-1j*ang)-complex(f,l)
    z=np.maximum(v.real,.05)
    x=(cx-fx*v.imag/z)*320/w
    y=(cy+fy*(m-plane)/z)*180/h
    ok=(v.real>.05)&(x>=0)&(x<320)&(y>=0)&(y<180)
    idx=y[ok].astype(int)*320+x[ok].astype(int)
    # current, accumulated occupancy, observation support, recency
    features=np.zeros((4,180*320),np.uint8)
    features[1,idx]=255
    features[0,idx[age[ok]<=1e-7]]=255
    np.maximum.at(features[2],idx,np.rint(255*np.minimum(count[ok]/8.,1)).astype(np.uint8))
    np.maximum.at(features[3],idx,np.rint(255*np.exp(-age[ok]/2.)).astype(np.uint8))
    ids=np.flatnonzero(features[1]).astype(np.uint16)
    return ids,features[:,ids]

def build_maps(data,read,anchors,poses,cam):
    t=data.sim_time_s.to_numpy(float)
    body=data.gt_x_m.to_numpy(float)+1j*data.gt_y_m.to_numpy(float)
    yaw=np.deg2rad(data.gt_yaw_deg.to_numpy(float))
    if np.any(np.diff(t)<0) or not all(np.isfinite(x).all() for x in (t,body,yaw)):
        raise ValueError('Check timestamps and pose data')
    names=data.image.astype(str).tolist()
    curves=audit.curves_for(read,set(names[:max(anchors)+1]))
    memory=Map(.005)
    result=[None]*len(anchors)
    labels=[None]*len(anchors)
    n=0
    for j in np.argsort(anchors):
        a=int(anchors[j])
        while n<=a:
            paths=curves.get(names[n],[])
            if paths:
                pts=audit.points(np.asarray(audit.draw(paths,1920))>0)
                local=lift(pts,cam,6.)
                memory.add(body[n]+np.exp(1j*yaw[n])*local,t[n])
            n+=1
        cloud=memory.read(body[a],yaw[a],t[a],6.)
        labels[j]=targets(cloud[0])
        result[j]=[project_bev(*cloud,p,cam) for p in poses[j,1:]]
    return result,np.stack(labels)

def dense_maps(ds,batch):
    maps=np.zeros((len(batch[0]),2,4,180*320),np.uint8)
    for b,(e,i) in enumerate(zip(batch[0].tolist(),batch[1].tolist())):
        d=ds.episodes[e]
        for k,(ids,values) in enumerate(d['bev'][d['lookup'][i]]):
            maps[b,k][:,ids]=values
    return maps.reshape(-1,4,180,320)

import torch
import torch.nn as nn
import torch.nn.functional as F
class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.Conv2d(25,8,3,padding=1),nn.SiLU())
        self.block=nn.Sequential(nn.Conv2d(18,16,3,padding=1),nn.SiLU(),
            nn.Conv2d(16,16,3,padding=2,dilation=2),nn.SiLU(),
            nn.Conv2d(16,12,3,padding=4,dilation=4),nn.SiLU(),nn.Conv2d(12,1,1))
        nn.init.zeros_(self.block[-1].weight)
        nn.init.zeros_(self.block[-1].bias)

    def forward(self,z,ctx,maps,mode):
        if mode=='control': maps=torch.zeros_like(maps)
        elif mode=='current':
            now=maps[:,:1]
            maps=torch.cat((now,now,now*(32/255),now),1)
        prob=z.sigmoid()
        time=torch.arange(len(z),device=z.device).remainder(2).float().view(-1,1,1,1).expand_as(z)
        moved=F.interpolate(self.context(ctx),size=(180,320),mode='bilinear',align_corners=False)
        cues=torch.cat((z.clamp(-10,10)/10,prob,F.avg_pool2d(prob,7,1,3),time,
                        maps,F.max_pool2d(maps[:,:2],5,1,2),moved),1)
        return z+2.5*self.block(cues).tanh()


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


GROUPS={
    'geometry':[8*i+j for i in range(8) for j in (1,3)],
    'spectral':[8*i+j for i in range(8) for j in (4,5)],
    'region':[64+3*i+j for i in range(4) for j in (1,2)]}
MODES=('control',*GROUPS,'combined')

class Supervised(Fusion):
    def __init__(self,weights):
        super().__init__()
        self.load_state_dict(weights)
        self.aux=nn.Sequential(nn.AdaptiveAvgPool2d((4,6)),nn.Flatten(),
            nn.LayerNorm(288),nn.Linear(288,96),nn.SiLU(),nn.Linear(96,76))

    def forward(self,z,ctx,maps):
        prob=z.sigmoid()
        time=torch.arange(len(z),device=z.device).remainder(2).float().view(-1,1,1,1).expand_as(z)
        moved=F.interpolate(self.context(ctx),size=(180,320),mode='bilinear',align_corners=False)
        cues=torch.cat((z.clamp(-10,10)/10,prob,F.avg_pool2d(prob,7,1,3),time,
                        maps,F.max_pool2d(maps[:,:2],5,1,2),moved),1)
        shared=self.block[:-1](cues)
        return z+2.5*self.block[-1](shared).tanh(),self.aux(shared)

def stats_for(y):
    good=np.isfinite(y)
    n=good.sum(0)
    mean=np.where(good,y,0.).sum(0)/np.maximum(n,1)
    sd=np.sqrt(np.where(good,(y-mean)**2,0.).sum(0)/np.maximum(n,1))
    return mean,np.where((n>=20)&(sd>1e-8),sd,np.nan)

def labels_for(ds,batch,mean,sd,device):
    y=np.stack([ds.episodes[e]['targets'][ds.episodes[e]['lookup'][i]]
        for e,i in zip(batch[0].tolist(),batch[1].tolist())])
    return torch.tensor((y-mean)/sd,dtype=torch.float32,device=device).repeat_interleave(2,0)

def masked(pred,y,mode):
    if mode=='control': return pred.new_zeros(())
    parts=[]
    for group,idx in GROUPS.items():
        if mode not in (group,'combined'): continue
        target=y[:,idx]
        valid=torch.isfinite(target)
        err=F.smooth_l1_loss(pred[:,idx],torch.where(valid,target,0.),reduction='none')
        parts.append((err*valid).sum()/valid.sum().clamp_min(1))
    return torch.stack(parts).mean()

def main():
    global audit,warp
    import dwd_v19a as audit
    import dwd_v17_future_warp as warp
    from dwd_v28_memory import torch,History,Dual,motion,v19,v21,v22d,DataLoader
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=Path('v28_memory_20261215_164919_345468'))
    ap.add_argument('--batch-size',type=int,default=2)
    ap.add_argument('--head',choices=['dual','ordered','recent'],default='dual')
    ap.add_argument('--experiment',type=Path,default=Path('v31b_20261215_213229_032430'))
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--epochs',type=int,default=4)
    ap.add_argument('--weight',type=float,default=.05)
    ap.add_argument('--lr',type=float,default=.0001)
    ap.add_argument('--resume',type=Path,help='Evaluate saved V33A folder only')
    args=ap.parse_args()
    if args.epochs<1 or not 0<args.lr<1 or not 0<args.weight<100: ap.error('Invalid training settings')
    if args.resume:
        saved=json.loads((args.resume/'config.json').read_text())
        for k in ('run','experiment'): setattr(args,k,Path(saved[k]))
        args.head=saved['head']
    ck=torch.load(args.experiment/'last.pt',map_location='cpu',weights_only=True)
    if ck['head']!=args.head or Path(ck['run']).resolve()!=args.run.resolve():
        raise ValueError('Specify the same --run and --head as V31B')
    torch.manual_seed(args.seed)
    if args.batch_size<1: ap.error('Positive batch size required')
    print('V33A | matched V31B fine-tuning',flush=True)
    state=torch.load(args.run/'last.pt',map_location='cpu',weights_only=True)
    v24_path=Path(state['v24_run'])/'best.pt'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    v24_state = torch.load(v24_path, map_location='cpu', weights_only=True)
    v21_run, motion_run = Path(v24_state['v21_run']), Path(v24_state['motion_run'])
    cfg21 = motion.config(v21_run)
    v19run = Path(cfg21['v19c_run'])
    cfg19 = motion.config(v19run)
    v17run = Path(cfg19['source_run'])
    cfg17 = motion.config(v17run)
    cfg16 = motion.config(Path(cfg17['v16_run']))
    raw_meta = (Path(cfg16['v14']) / 'run_metadata.json').read_bytes()
    meta = __import__('json').loads(raw_meta)
    control = (Path(cfg16['v15_run']) / 'control.pt').read_bytes()
    if warp.digest(control) != cfg16['control_sha256']:
        raise ValueError('V15 control checkpoint changed')

    split = pd.read_csv(v17run / 'episode_split.csv')
    held_out = set(split.telemetry_sha256.astype(str))
    v19_state = torch.load(v19run / 'last.pt', map_location='cpu', weights_only=True)
    v21_state = torch.load(v21_run / 'last.pt', map_location='cpu', weights_only=True)
    original_motion = torch.load(motion_run / 'last.pt', map_location='cpu', weights_only=True)
    if Path(original_motion['source_run']).resolve() != v19run.resolve():
        raise ValueError('V22C and V24 use different V19C decoder runs')

    baseline = v19.Decoder().to(device).eval()
    baseline.load_state_dict(v19_state['models']['direct320'])
    baseline.requires_grad_(False)
    new_net = motion.Motion(v24_state['odometry']['cal'].cpu().numpy()).to(device).eval()
    new_net.load_state_dict(v24_state['odometry'])

    if set(split.split)!={'train','validation'}: raise ValueError('Unexpected split')
    if split.empty or split.telemetry_sha256.duplicated().any():
        raise ValueError('Invalid development split')
    new_net.requires_grad_(False)

    source=Path(cfg16['cache'])/warp.digest(control+raw_meta+b'v16a')[:16]
    features=Path(cfg17['cache'])/cfg17['feature_key']
    cache=Path('dataset_cache/v19c_01')/cfg17['feature_key']
    readers=dict(audit.V.discover([Path(x) for x in meta['training_roots']]))
    out=Path('v33a_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Output',out.resolve(),device,flush=True)
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    sets={key:History() for key in ('train','validation')}
    manifest=[]; labels={}
    if args.resume: split=split[split.split=='validation']
    for n,row in enumerate(split.itertuples(index=False),1):
        print('Preparing',n,'/',len(split),row.split,flush=True)
        ds=sets[row.split]
        read=readers[row.episode]
        old_cache=source/row.telemetry_sha256
        feature_cache=features/row.telemetry_sha256
        start=len(ds.rows)
        ds.add(row, old_cache, feature_cache, cache, read, meta, False)
        with np.load(old_cache/'data.npz', allow_pickle=False) as saved:
            enabled = bool(saved['enabled'])
        d = ds.episodes[-1]
        data = audit.session(row.episode, read, row.telemetry_sha256)
        cam = warp.camera(read) if enabled else None
        trajectory = warp.v16.v11.estimated_trajectory(
            data, meta['calibration_forward'], meta['calibration_turn'])
        past, future = d['past'], d['future']
        if np.any(np.diff(past,axis=1)<0):
            raise ValueError('History out of order')
        examples, intervals = motion.examples(data, past[:, -1], future)
        p, commands, idx, _ = motion.batch(examples, device)
        with torch.no_grad():
            poses = new_net(p, commands, idx, 'odometry').cpu().numpy().astype(float)
        if not np.isfinite(poses).all(): raise ValueError('Bad forecast')


        del ds.rows[start:]
        times=data.sim_time_s.to_numpy(float)
        keep=[]
        older=[]
        for i,tail in enumerate(past):
            anchor=tail[-1]
            wanted=times[anchor]-np.array([3.8,2.8,1.8,1.2])
            if wanted[0]<times[0]-1e-6: continue
            ids=np.array([audit.V.nearest_index(times,q) for q in wanted])
            if np.max(np.abs(times[ids]-wanted))>.15 or np.any(np.diff(times[np.r_[ids,tail]])<=0): continue
            keep.append(i)
            older.append([*ids,anchor])
        manifest.append(dict(episode=row.episode,split=row.split,geometry=enabled,total=len(past),eligible=len(keep)))
        if not keep: continue
        yaw=np.deg2rad(data.gt_yaw_deg.to_numpy(float))
        d['turn_deg']=np.abs(np.angle(np.exp(1j*(yaw[future]-yaw[past[:,-1,None]])),deg=True))
        if not enabled: raise ValueError('Geometry unavailable: '+row.episode)
        d['bev'],d['targets']=build_maps(data,read,past[keep,-1],poses[keep],cam)
        grid,valid=v22d.grids(poses[keep],cam)
        recent=v22d.project(d['direct320'],past[keep],cam,trajectory,poses[keep])
        early=v22d.project(d['direct320'],np.asarray(older),cam,trajectory,poses[keep])
        if not np.array_equal(early[:,-1],recent[:,-1]): raise ValueError('Anchor mismatch')
        d.update(packed=np.concatenate([early[:,:4],recent],axis=1),
                 forecast_grid=grid,forecast_valid=valid,lookup={i:j for j,i in enumerate(keep)})
        ds.rows.extend((len(ds.episodes)-1,i) for i in keep)
    pd.DataFrame(manifest).to_csv(out/'manifest.csv',index=False)
    val=sets['validation']
    print(len(val),'eligible windows',flush=True)
    if not len(val): raise ValueError('No eligible validation windows')
    import torch.nn as nn
    import torch.nn.functional as F
    train=sets['train']
    head=Dual().to(device)
    head.variant=args.head
    head.load_state_dict(state['heads'][args.head])
    head.eval().requires_grad_(False)

    @torch.no_grad()
    def frozen(ds,batch):
        rgb,ctx=v19.shared(batch,device)
        hist,prior,_=batch[-1]['direct320']
        prior=prior.to(device).float()
        seq=batch[-1]['aligned'].to(device).float()
        base=baseline(rgb,ctx,hist.to(device).float(),prior)
        z=head(base,seq,prior,ctx)[:,1:].flatten(0,1)
        moved=ctx.reshape(len(rgb),3,50,45,80)[:,1:,24:49].flatten(0,1)
        maps=torch.from_numpy(dense_maps(ds,batch)).to(device).float()/255
        return z,moved,maps


    reference=Fusion().to(device)
    reference.load_state_dict(ck['models']['persistent'])
    reference.eval().requires_grad_(False)
    init=Supervised(ck['models']['persistent']).to(device)
    nets={name:copy.deepcopy(init) for name in MODES}
    if args.resume:
        state33=torch.load(args.resume/'last.pt',map_location='cpu',weights_only=True)
        for key,net in nets.items(): net.load_state_dict(state33['models'][key])
        mean,sd=state33['mean'].numpy(),state33['sd'].numpy()
    else:
        if not len(train): raise ValueError('No training windows')
        y=np.concatenate([d['targets'] for d in train.episodes if 'targets' in d])
        mean,sd=stats_for(y)
        for group,idx in GROUPS.items():
            active=np.isfinite(sd[idx])
            print(group,'usable slots',active.sum(),'/',len(idx),flush=True)
            if not active.any(): raise ValueError('No usable targets for '+group)
        opts={k:torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.0001) for k,net in nets.items()}
        loader=DataLoader(train,batch_size=args.batch_size,shuffle=True,num_workers=0)
        logs=[]
        print('Training windows',len(train),'order',MODES,flush=True)
        for epoch in range(1,args.epochs+1):
            totals=np.zeros((len(MODES),2))
            for step,batch in enumerate(loader,1):
                inputs=frozen(train,batch)
                target=batch[-1]['direct320'][2][:,1:].to(device).float().unsqueeze(2)
                y=labels_for(train,batch,mean,sd,device)
                if epoch==step==1: expected=reference(*inputs,'persistent')
                for ix,(mode,net) in enumerate(nets.items()):
                    opt=opts[mode]
                    opt.zero_grad(set_to_none=True)
                    z,aux=net(*inputs)
                    if epoch==step==1: torch.testing.assert_close(z,expected)
                    base=warp.v16.v11.hybrid_loss(z.reshape_as(target),target)
                    extra=masked(aux,y,mode)
                    loss=base+args.weight*extra
                    if not torch.isfinite(loss): raise ValueError('Nonfinite loss '+mode)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                    opt.step()
                    totals[ix]+=[base.item(),extra.item()]
                if step==1 or step%250==0 or step==len(loader):
                    print('Epoch',epoch,'batch',step,'/',len(loader),'boundary',np.round(totals[:,0]/step,5),flush=True)
            for name,(base,aux) in zip(MODES,totals/len(loader)):
                logs.append(dict(epoch=epoch,model=name,boundary=base,aux=aux))
            pd.DataFrame(logs).to_csv(out/'training.csv',index=False)
            torch.save(dict(epoch=epoch,models={k:m.state_dict() for k,m in nets.items()},
                            mean=torch.from_numpy(mean),sd=torch.from_numpy(sd)),out/'pending.pt')
            os.replace(out/'pending.pt',out/'last.pt')
    auxrows=[]
    for net in nets.values(): net.eval()
    old=pd.read_csv(args.experiment/'windows.csv')
    old=old[old.model=='persistent'].copy()
    old['horizon_s']=old.horizon_s.round(2)
    old=old[old.horizon_s.isin([.5,1.])].set_index(['episode','window','horizon_s'])
    if not old.index.is_unique: raise ValueError('Duplicate V31B windows')
    loader=DataLoader(val,batch_size=args.batch_size,shuffle=False,num_workers=0)
    rows=[]; seen=set()
    with torch.no_grad():
        for step,batch in enumerate(loader,1):
            inputs=frozen(val,batch)
            outputs={'v31b':reference(*inputs,'persistent')}
            y=labels_for(val,batch,mean,sd,device)
            for name,net in nets.items():
                outputs[name],pred=net(*inputs)
                if name=='control': continue
                for group,idx in GROUPS.items():
                    if name not in ('combined',group): continue
                    err=(pred[:,idx]-y[:,idx]).abs().cpu().numpy()
                    referr=y[:,idx].abs().cpu().numpy()
                    for k in (0,1):
                        a=err[k::2]
                        auxrows.append(dict(model=name,group=group,horizon_s=(.5,1.)[k],
                            count=np.isfinite(a).sum(),absolute=np.nansum(a),mean_guess=np.nansum(referr[k::2])))
            if not all(torch.isfinite(z).all() for z in outputs.values()): raise ValueError('Invalid output')
            masks={k:(v.reshape(-1,2,180,320)>0).cpu().numpy() for k,v in outputs.items()}
            for b,(e,i) in enumerate(zip(batch[0].tolist(),batch[1].tolist())):
                d=val.episodes[e]
                for k,h in enumerate((.5,1.)):
                    j=d['future'][i,k+1]
                    ref=d[f'ref{j}']
                    if not len(ref): continue
                    key=(d['name'],i,h)
                    prev=old.loc[key]
                    if int(prev.frame)!=j or key in seen: raise ValueError('V31B window mismatch')
                    seen.add(key)
                    turn='sharp' if d['turn_deg'][i,k+1]>=15 else 'other'
                    tree=cKDTree(ref)
                    for name,mask in masks.items():
                        stats=score(mask[b,k],ref,tree)
                        drift=max(abs(stats[f'f1_{t}']-prev[f'f1_{t}']) for t in (12,24)) if name=='v31b' else np.nan
                        rows.append(dict(episode=d['name'],window=i,frame=int(j),turn=turn,horizon_s=h,
                                         model=name,drift=drift,**stats))
            if step%40==0 or step==len(loader): print('Validation',step,'/',len(loader),flush=True)
    if seen!=set(old.index): raise ValueError('Incomplete V31B window match')
    summary=pd.DataFrame(auxrows).groupby(['model','group','horizon_s']).sum()
    summary['normalized_mae']=summary.absolute/summary['count'].replace(0,np.nan)
    summary['baseline_mae']=summary.mean_guess/summary['count'].replace(0,np.nan)
    summary.to_csv(out/'auxiliary.csv')
    report(rows,out)

def report(rows,out):
    df=pd.DataFrame(rows)
    df.to_csv(out/'windows.csv',index=False)
    drift=df.groupby('horizon_s').drift.mean().max()
    print('V31B maximum horizon mean absolute drift',drift)
    if not np.isfinite(drift) or drift>.0001: raise ValueError('Inspect baseline drift in windows.csv')
    data=pd.concat([df,df.assign(turn='all')],ignore_index=True)
    ep=data.drop(columns=['window','frame','drift']).groupby(['turn','horizon_s','model','episode']).mean(numeric_only=True)
    ep.to_csv(out/'episodes.csv')
    means=ep.groupby(level=['turn','horizon_s','model']).mean()
    means.to_csv(out/'means.csv')
    print('Validation only | primary geometry vs control at 1 s, all turns')
    print(means.loc['all'].round(5).to_string())
    rng=np.random.default_rng(42)
    pairs=[]
    for (turn,h),g in ep.groupby(level=['turn','horizon_s']):
        for model,ref in ([(m,'control') for m in MODES[1:]]+[(m,'v31b') for m in MODES]):
            delta=g.xs(model,level='model')-g.xs(ref,level='model')
            if delta.isna().any().any(): raise ValueError('Incomplete pairs')
            x=delta.f1_24.to_numpy()
            lo,hi=np.quantile(rng.choice(x,(10000,len(x))).mean(1),[.025,.975]) if len(x)>1 else (np.nan,np.nan)
            pairs.append(dict(turn=turn,horizon_s=h,model=model,reference=ref,episodes=len(x),
                wins=int((x>0).sum()),f1_gain=x.mean(),low=lo,high=hi,strict_gain=delta.f1_12.mean(),
                precision_gain=delta.precision_24.mean(),coverage_gain=delta.coverage_24.mean(),
                chamfer_reduction=-delta.chamfer.mean(),gap95_reduction=-delta.gap95.mean()))
    paired=pd.DataFrame(pairs)
    paired.to_csv(out/'paired.csv',index=False)
    print('Positive favors model | descriptive episode bootstrap')
    print(paired.query("turn=='all' or reference=='control'").round(6).to_string(index=False))
    print('Output',out.resolve())

if __name__=='__main__': main()
