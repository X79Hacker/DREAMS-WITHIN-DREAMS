"""V35B + V36A/B. Frozen V31B, postprocessors calibrated only on development
validation episodes. World model6 is reused external simulation data.
Only oracle rows use target-dependent edits. No model selection on external.
Run from project root. --reuse previous_output loads saved feature caches.
"""
import os,hashlib,gc
from types import SimpleNamespace
import torch
from torch import nn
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
        result[j]=[project_bev(*cloud,p,cam) for p in poses[j,1:]]
    return result

def dense_maps(ds,batch):
    maps=np.zeros((len(batch[0]),2,4,180*320),np.uint8)
    for b,(e,i) in enumerate(zip(batch[0].tolist(),batch[1].tolist())):
        d=ds.episodes[e]
        for k,(ids,values) in enumerate(d['bev'][d['lookup'][i]]):
            maps[b,k][:,ids]=values
    return maps.reshape(-1,4,180,320)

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

def discover(root,exclude=()):
    import dwd_v19a as audit
    import dwd_v17_future_warp as warp
    jobs=[]; seen=set()
    for name,read in audit.V.discover([root]):
        ep=audit.V.load_episode(name,read)
        sig=warp.v16.exp.signature(ep)
        del ep
        if sig in exclude: raise ValueError('Previously evaluated episode: '+name)
        if sig in seen:
            print('Duplicate skipped:',name)
            continue
        seen.add(sig)
        jobs.append((SimpleNamespace(episode=name,telemetry_sha256=sig,split='validation'),read))
        print('Loaded',len(jobs),Path(name).name,flush=True)
    if not jobs: raise ValueError('No episodes in '+str(root))
    return jobs

def extract(args,out,external,level):
    stage='external_'+str(level) if external else 'calibration'
    print('Extracting',stage,flush=True)
    global audit,warp
    import dwd_v19a as audit
    import dwd_v17_future_warp as warp
    from dwd_v28_memory import torch,History,Dual,motion,v19,v21,v22d,DataLoader

    for file in ('last.pt','windows.csv'):
        if not (args.experiment/file).is_file(): raise FileNotFoundError(args.experiment/file)
    ck=torch.load(args.experiment/'last.pt',map_location='cpu',weights_only=True)
    args.run=Path(ck['run'])
    args.head=ck['head']
    old=pd.read_csv(args.experiment/'windows.csv')
    old=old.loc[old.model=='persistent'].copy()
    if old.empty: raise ValueError('No persistent V31B rows in windows.csv')
    old['horizon_s']=old.horizon_s.round(2)
    print('V31B',args.experiment,flush=True)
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

    if external:
        jobs=discover(args.external,held_out)
        if args.limit: jobs=jobs[:args.limit]
        v16=warp.v16
        root=Path('dataset_cache/v31suite')/hashlib.sha256((str(v17run.resolve())+cfg16['control_sha256']).encode()).hexdigest()[:12]
        cache=root/'v19'
        ctrl=spatial=None
    else:
        split=split.loc[split.split=='validation']
        if args.limit:
            split=split.head(args.limit)
            old=old.loc[old.episode.isin(split.episode)]
        old=old[old.horizon_s.isin([.5,1.])].set_index(['episode','window','horizon_s'])
        if not old.index.is_unique or old.empty: raise ValueError('Bad V31B validation index')
        source=Path(cfg16['cache'])/warp.digest(control+raw_meta+b'v16a')[:16]
        features=Path(cfg17['cache'])/cfg17['feature_key']
        cache=Path('dataset_cache/v19c_01')/cfg17['feature_key']
        readers=dict(audit.V.discover([Path(x) for x in meta['training_roots']]))
        jobs=[(r,readers[r.episode]) for r in split.itertuples(index=False)]
    val=History()
    manifest=[]
    for n,(row,read) in enumerate(jobs,1):
        print('Preparing',n,'/',len(jobs),stage,flush=True)
        ds=val
        sig=row.telemetry_sha256
        if external:
            old_cache=root/'v16'/sig
            feature_cache=root/'v17'/sig
            if not all((old_cache/x).is_file() for x in ('rgb.npy','data.npz')):
                if ctrl is None:
                    ctrl=v16.v13.PointHybrid().to(device).eval()
                    ctrl.load_state_dict(torch.load(Path(cfg16['v15_run'])/'control.pt',map_location=device,weights_only=True))
                old_cache.mkdir(parents=True,exist_ok=True)
                v16.build(old_cache,row.episode,read,meta,ctrl,device,args.batch_size,sig)
            if not all((feature_cache/x).is_file() for x in ('inputs.npz','memory.npy')):
                if spatial is None:
                    spatial=v16.Spatial(int(cfg16['width']),not bool(cfg16.get('no_align',False))).to(device).eval()
                    spatial.load_state_dict(torch.load(Path(cfg17['v16_run'])/'spatial.pt',map_location=device,weights_only=True))
                warp.prepare(feature_cache,old_cache,row.episode,read,spatial,meta,device,args.batch_size)
        else:
            old_cache=source/sig
            feature_cache=features/sig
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
        observed=perturb(data,sig,level,1)
        examples, intervals = motion.examples(observed, past[:, -1], future)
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
        manifest.append(dict(episode=row.episode,split=stage,signature=sig,geometry=enabled,total=len(past),eligible=len(keep)))
        if not keep: continue
        yaw=np.deg2rad(data.gt_yaw_deg.to_numpy(float))
        d['turn_deg']=np.abs(np.angle(np.exp(1j*(yaw[future]-yaw[past[:,-1,None]])),deg=True))
        if not enabled: raise ValueError('Geometry unavailable: '+row.episode)
        d['bev']=build_maps(observed,read,past[keep,-1],poses[keep],cam)
        grid,valid=v22d.grids(poses[keep],cam)
        recent=v22d.project(d['direct320'],past[keep],cam,trajectory,poses[keep])
        early=v22d.project(d['direct320'],np.asarray(older),cam,trajectory,poses[keep])
        if not np.array_equal(early[:,-1],recent[:,-1]): raise ValueError('Anchor mismatch')
        d.update(packed=np.concatenate([early[:,:4],recent],axis=1),
                 forecast_grid=grid,forecast_valid=valid,lookup={i:j for j,i in enumerate(keep)})
        ds.rows.extend((len(ds.episodes)-1,i) for i in keep)
    pd.DataFrame(manifest).to_csv(out/(stage+'_manifest.csv'),index=False)

    print(len(val),'eligible windows',flush=True)
    if not len(val): raise ValueError('No eligible validation windows')
    import torch.nn as nn
    import torch.nn.functional as F

    head=Dual().to(device)
    head.variant=args.head
    head.load_state_dict(state['heads'][args.head])
    head.eval().requires_grad_(False)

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

    @torch.no_grad()
    def frozen(ds,batch):
        rgb,ctx=v19.shared(batch,device)
        hist,prior,_=batch[-1]['direct320']
        prior=prior.to(device).float()
        seq=batch[-1]['aligned'].to(device).float()
        base=baseline(rgb,ctx,hist.to(device).float(),prior)
        z=head(base,seq,prior,ctx)[:,1:].flatten(0,1)
        moved=ctx.reshape(len(rgb),3,50,45,80)[:,1:,24:49].flatten(0,1)
        return z,moved


    net=Fusion().to(device)
    net.load_state_dict(ck['models']['persistent'])
    net.eval().requires_grad_(False)
    rows=[]; errors=[]; seen=set(); skipped=0
    loader=DataLoader(val,batch_size=args.batch_size,shuffle=False,num_workers=0)
    with torch.inference_mode():
        for step,batch in enumerate(loader,1):
            z,moved=frozen(val,batch)
            maps=torch.from_numpy(dense_maps(val,batch)).to(device).float()/255
            logits=net(z,moved,maps,'persistent')[:,0].cpu().numpy()
            if not np.isfinite(logits).all(): raise ValueError('Invalid logits')
            hist=maps.cpu().numpy()
            raw=z[:,0].cpu().numpy()
            for b,(e,i) in enumerate(zip(batch[0].tolist(),batch[1].tolist())):
                d=val.episodes[e]
                for k,h in enumerate((.5,1.)):
                    j=d['future'][i,k+1]
                    ref=d[f'ref{j}']
                    if not len(ref): continue
                    key=(d['name'],i,h)
                    if key in seen or (not external and int(old.loc[key].frame)!=j): raise ValueError('Window mismatch')
                    seen.add(key)
                    t=b*2+k
                    mask=logits[t]>0
                    stats=score(mask,ref,cKDTree(ref))
                    if not external:
                        prev=old.loc[key]
                        errors.append(max(abs(stats[f'f1_{q}']-prev[f'f1_{q}']) for q in (12,24)))
                    turn='sharp' if d['turn_deg'][i,k+1]>=15 else 'other'
                    rows.append(enriched(key,turn,logits[t],raw[t],hist[t],ref))
            if step%40==0 or step==len(loader): print('Frozen inference',step,'/',len(loader),flush=True)

    if not rows: raise ValueError('No usable examples')
    if not external:
        if seen!=set(old.index) or not np.isfinite(errors).all() or max(errors)>1e-4: raise ValueError('Baseline drift')
        print('Calibration maximum F1 drift',max(errors))
    print(stage,'nonempty targets',len(rows),'skipped',2*len(val)-len(rows),flush=True)
    return rows

from scipy.ndimage import uniform_filter,maximum_filter,distance_transform_edt
from scipy.special import expit
from scipy.stats import rankdata

def xy(ids):
    return np.column_stack((ids%320,ids//320))
def record(key,turn,z,raw,maps,ref):
    ids=np.flatnonzero(z>0)
    x,y=xy(ids).T
    p=expit(z)
    a=x/320.; b=y/180.
    feats=[a,b,a*a,b*b,a*b,np.abs(a-.5),p[y,x],z[y,x],expit(raw[y,x]),(z-raw)[y,x]]
    for size in (5,15):
        feats.extend([uniform_filter(p,size)[y,x],uniform_filter((z>0).astype('f'),size)[y,x],
                      maximum_filter(p,size)[y,x]-p[y,x]])
        for m in maps: feats.append(maximum_filter(m,size)[y,x])
    for m in maps[:2]:
        dist=distance_transform_edt(m==0)[y,x] if m.any() else np.full(len(ids),40.)
        feats.extend([np.minimum(dist,40),np.exp(-dist/4),np.exp(-dist/4)*p[y,x]])
    X=np.column_stack(feats).astype('f')
    if not np.isfinite(X).all(): raise ValueError('Invalid features')
    bad=cKDTree(ref).query((xy(ids)+.5)*6)[0]>24
    return key,turn,ids,X,bad,ref

def fit(train,rng):
    # Classify error risk by L2-regularized logistic regression.
    from scipy.optimize import minimize
    pairs=[]
    for _,_,ids,x,y,_,_ in train:
        if len(ids):
            idx=rng.choice(len(ids),min(192,len(ids)),replace=False)
            pairs.append((x[idx],y[idx]))
    if not pairs: raise ValueError('No training predictions')
    x,y=[np.concatenate(a).astype(float) for a in zip(*pairs)]
    mean=x.mean(0); sd=x.std(0).clip(.0001)
    x=np.column_stack(((x-mean)/sd,np.ones(len(x))))
    def objective(w):
        z=x@w
        reg=w.copy();reg[-1]=0
        return (np.logaddexp(0,z)-y*z).mean()+.0005*(reg@reg),x.T@(expit(z)-y)/len(y)+.001*reg
    opt=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':200})
    if not opt.success: raise RuntimeError(opt.message)
    return mean,sd,opt.x

def keep(ids,risk,guard):
    ok=np.ones(len(ids),bool)
    n=int(.15*len(ids))
    if n:
        rm=np.argsort(-risk,kind='stable')[:n]
        ok[rm]=False
        if guard:
            dist=cKDTree(xy(ids[ok])).query(xy(ids[rm]))[0]
            ok[rm[dist>2]]=True
    return ok


def enriched(key,turn,z,raw,maps,ref):
    # Directional context for regression. No future values used in inputs.
    r=record(key,turn,z,raw,maps,ref)
    x,y=xy(r[2]).T
    cols=[]
    for field in (expit(z),expit(raw),maximum_filter(maps[1],3)):
        for radius in (2,5):
            for dx,dy in ((-1,0),(1,0),(0,1),(0,-1)):
                cols.append(field[(y+dy*radius).clip(0,179),(x+dx*radius).clip(0,319)])
    return (*r,np.column_stack(cols).astype('f'))

def save_rows(path,rows):
    payload={}
    for i,(key,turn,ids,x,bad,ref,extra) in enumerate(rows):
        payload[str(i)+'x']=np.column_stack([ids,x,bad,extra]).astype('f')
        payload[str(i)+'r']=ref
    payload['index']=np.array([[*r[0],r[1],r[3].shape[1]] for r in rows],dtype=str)
    tmp=path.with_suffix('.pending.npz')
    np.savez(tmp,**payload)
    os.replace(tmp,path)

def load_rows(path):
    rows=[]
    with np.load(path,allow_pickle=False) as f:
        for i,(ep,j,h,turn,width) in enumerate(f['index']):
            p=f[str(i)+'x']; n=int(width)+1
            rows.append(((ep,int(j),float(h)),turn,p[:,0].astype(int),p[:,1:n],p[:,n].astype(bool),f[str(i)+'r'],p[:,n+1:]))
    return rows

def offsets(ids,ref):
    a=xy(ids)
    dist,ind=cKDTree(ref).query((a+.5)*6)
    return dist,ref[ind]/6-.5-a

def bound(v,limit):
    return v*np.minimum(1.,limit/np.maximum(1e-8,np.linalg.norm(v,axis=1)))[:,None]

def train(rows,epochs,device,out):
    rng=np.random.default_rng(35)
    models={}
    for h in (.5,1.):
        sub=[r for r in rows if r[0][2]==h]
        print('Fitting reliability and offsets on calibration only',h,'s',flush=True)
        logistic=fit(sub,rng)
        examples=[]
        for _,_,ids,x,_,ref,extra in sub:
            if not len(ids): continue
            j=rng.choice(len(ids),min(384,len(ids)),replace=False)
            dist,v=offsets(ids[j],ref)
            # Do not teach large jumps to unrelated branches.
            v[dist>60]=0
            examples.append((np.c_[x[j],extra[j]],bound(v,4)))
        X,Y=[np.concatenate(q).astype('f') for q in zip(*examples)]
        mu=X.mean(0,dtype=float).astype('f')
        sd=X.std(0,dtype=float).clip(.001).astype('f')
        a=torch.tensor((X-mu)/sd,device=device)
        b=torch.tensor(Y,device=device)
        net=nn.Sequential(nn.Linear(X.shape[1],64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2)).to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=.002)
        for epoch in range(epochs):
            total=0.
            for idx in torch.randperm(len(a),device=device).split(2048):
                loss=nn.functional.smooth_l1_loss(net(a[idx]),b[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total+=loss.item()*len(idx)
            if not np.isfinite(total): raise ValueError('Nonfinite fit')
            print(h,'s | epoch',epoch+1,'/',epochs,'offset loss',round(total/len(a),6),flush=True)
        net.cpu().eval().requires_grad_(False)
        models[h]=(logistic,mu,sd,net)
        torch.save(dict(logistic=[torch.tensor(q) for q in logistic],mu=torch.tensor(mu),sd=torch.tensor(sd),
                        weights=net.state_dict()),out/('postprocessor_'+str(h)+'.pt'))
    return models

def raster(points):
    mask=np.zeros((180,320),bool)
    p=np.rint(points).astype(int)
    mask[p[:,1].clip(0,179),p[:,0].clip(0,319)]=True
    return mask

def predict(ids,x,extra,model):
    (m,s,w),mu,sd,net=model
    risk=((x-m)/s)@w[:-1]+w[-1]
    g=keep(ids,risk,True)
    a=xy(ids)
    with torch.no_grad():
        move=net(torch.tensor((np.c_[x,extra]-mu)/sd,dtype=torch.float32)).numpy()
    if not np.isfinite(move).all(): raise ValueError('Invalid displacement')
    shifted=a+bound(move,2.)
    return dict(v31b=raster(a),guarded_conf=raster(a[keep(ids,-x[:,7],True)]),
                guarded=raster(a[g]),move=raster(shifted),guarded_move=raster(shifted[g]),
                guarded_half=raster((a+.5*bound(move,2.))[g])),risk

def evaluate(rows,models,out):
    out.mkdir()
    results=[]; privileged=[]; bands=[]; auc=[]
    for n,((ep,i,h),turn,ids,x,bad,ref,extra) in enumerate(rows,1):
        pred,risk=predict(ids,x,extra,models[h])
        meta=dict(episode=ep,window=i,horizon_s=h,turn=turn)
        tree=cKDTree(ref)
        for label,mask in pred.items():
            results.append(dict(**meta,model=label,**score(mask,ref,tree)))
        if bad.any() and not bad.all():
            count=bad.sum()
            for label,r in [('confidence',-x[:,7]),('probe',risk)]:
                auc.append(dict(**meta,model=label,auc=(rankdata(r)[bad].sum()-count*(count+1)/2)/(count*(len(ids)-count))))
        # Privileged diagnostics below never feed the models.
        dist,delta=offsets(ids,ref)
        bands.append(dict(**meta,fp24_36=int(((dist>24)&(dist<=36)).sum()),
            fp36_48=int(((dist>36)&(dist<=48)).sum()),fp48_96=int(((dist>48)&(dist<=96)).sum()),
            fp96plus=int((dist>96).sum()),all_fp=int(bad.sum())))
        for radius in (12,24,48):
            corrected=xy(ids)+bound(delta,radius/6)*bad[:,None]
            privileged.append(dict(**meta,model='oracle_'+str(radius),**score(raster(corrected),ref,tree)))
        if n%200==0: print('Scoring',n,'/',len(rows),flush=True)
    if auc:
        a=pd.DataFrame(auc)
        a.to_csv(out/'auc_windows.csv',index=False)
        print('Mixed-window AUROC',a.groupby(['horizon_s','model','episode']).auc.mean().groupby(level=[0,1]).mean())
    def aggregate(records,name):
        d=pd.DataFrame(records)
        d.to_csv(out/(name+'_windows.csv'),index=False)
        keys=['turn','horizon_s']+(['model'] if 'model' in d else [])
        ep=pd.concat([d,d.assign(turn='all')]).drop(columns='window').groupby(keys+['episode']).mean(numeric_only=True)
        ep.to_csv(out/(name+'_episodes.csv'))
        means=ep.groupby(level=keys).mean()
        means.to_csv(out/(name+'_means.csv'))
        print(name,means.loc['all'].round(5).to_string(),sep='\n')
        return ep
    data=aggregate(results,'forecast')
    aggregate(bands,'false_positive_counts')
    print('V36A oracle moves use future labels. Diagnostic only.')
    aggregate(privileged,'oracle')
    summary=[]
    rng=np.random.default_rng(3636)
    for (turn,h),g in data.groupby(level=['turn','horizon_s']):
        for label,ref in [('guarded','guarded_conf'),('guarded','v31b'),('move','v31b'),
                          ('guarded_move','guarded'),('guarded_move','v31b'),('guarded_half','guarded')]:
            d=g.xs(label,level='model')-g.xs(ref,level='model')
            v=d.f1_24.to_numpy()
            lo,hi=np.quantile(rng.choice(v,(5000,len(v))).mean(1),[.025,.975]) if len(v)>1 else (np.nan,np.nan)
            summary.append(dict(turn=turn,horizon=h,model=label,reference=ref,episodes=len(v),wins=int((v>0).sum()),
                 gain=v.mean(),low=lo,high=hi,strict_gain=d.f1_12.mean(),coverage_change=d.coverage_24.mean(),
                 precision_change=d.precision_24.mean(),chamfer_reduction=-d.chamfer.mean(),gap95_reduction=-d.gap95.mean()))
    pairs=pd.DataFrame(summary)
    pairs.to_csv(out/'paired.csv',index=False)
    print('Reused simulator cohort | descriptive episode bootstrap | primary 1 s guarded vs guarded_conf and guarded_move vs guarded')
    print(pairs.query("turn=='all' or (turn=='sharp' and horizon==1)").round(6).to_string(index=False))
    print('Saved',out.resolve(),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--external',type=Path,default=Path(r'C:\world model6'))
    ap.add_argument('--experiment',type=Path,default=Path('v31b_20261215_213229_032430'))
    ap.add_argument('--epochs',type=int,default=6)
    ap.add_argument('--batch-size',type=int,default=2)
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--reuse',type=Path)
    ap.add_argument('--noise',action='store_true',help='Also evaluate 2x and 5x pose noise, one draw each')
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(),4))
    torch.manual_seed(36)
    if args.self_test: return self_test()
    if args.epochs<1 or args.batch_size<1 or args.limit<0: ap.error('Invalid settings')
    if not args.external.is_dir(): ap.error('Missing external root '+str(args.external))
    out=Path('v36_suite_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Output',out.resolve(),flush=True)
    stamp=dict(checkpoint=hashlib.sha256((args.experiment/'last.pt').read_bytes()).hexdigest(),
               external=str(args.external.resolve()),limit=args.limit,version=1)
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    (out/'cache_key.json').write_text(json.dumps(stamp,indent=2))
    if args.reuse and json.loads((args.reuse/'cache_key.json').read_text())!=stamp:
        raise ValueError('Cache settings mismatch')
    def get(external,level):
        name=('external_'+str(level) if external else 'calibration')+'.npz'
        if args.reuse and (args.reuse/name).exists():
            print('Reusing saved snapshot',name,flush=True)
            return load_rows(args.reuse/name)
        rows=extract(args,out,external,level)
        save_rows(out/name,rows)
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        return rows
    dev=get(False,0)
    models=train(dev,args.epochs,'cuda' if torch.cuda.is_available() else 'cpu',out)
    del dev
    for level in ([0,2,5] if args.noise else [0]):
        test=get(True,level)
        evaluate(test,models,out/('scores_noise_'+str(level)))
        del test
    print('Complete',out.resolve())

def self_test():
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as td:
        root=Path(td)
        rows=[]
        for i in range(6):
            z=np.full((180,320),-2.,dtype='f')
            z[55,30:90]=2
            z[95,40:55]=.6
            ref=(xy(np.flatnonzero(z>1))+.5)*6
            for h in (.5,1.):
                rows.append(enriched((str(i),0,h),'sharp' if i%2 else 'other',z,z,np.zeros((4,180,320),'f'),ref))
        save_rows(root/'test.npz',rows)
        r=load_rows(root/'test.npz')
        nets=train(r[:8],2,'cpu',root)
        evaluate(r[8:],nets,root/'check')
        assert len(pd.read_csv(root/'check'/'paired.csv'))==36
        print('Synthetic checks passed')

if __name__=='__main__': main()
