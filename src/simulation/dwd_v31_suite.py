"""V31 validation suite. Run in Dreams-Within-Dreams.
external: frozen V31B on reused episodes. noise: matched simulated odometry drift.
seeds: repeat V31B fusion training only. final: independent new root.
all: external, noise, seeds. Never runs final automatically.
Logged command plans, simulator history, no future pose inputs. Episode bootstrap
is descriptive. Test layout novelty must be verified by the experimenter.
"""
import argparse, hashlib, json, os, subprocess, sys, copy
from types import SimpleNamespace
from datetime import datetime
from pathlib import Path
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

MODES=('control','current','persistent')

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

def evaluate(args,out,jobs,device,level,draw):
    global audit,warp
    import dwd_v19a as audit
    import dwd_v17_future_warp as warp
    from dwd_v28_memory import torch,History,Dual,motion,v19,v21,v22d,DataLoader
    torch.manual_seed(args.seed)
    print('Output',out.resolve(),'device',device,'noise',level,'draw',draw,flush=True)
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

    if held_out.intersection(r.telemetry_sha256 for r,_ in jobs):
        raise ValueError('Development telemetry appears in external cohort')
    val=History()
    v16=warp.v16
    root=Path('dataset_cache/v31suite')/hashlib.sha256((str(v17run.resolve())+cfg16['control_sha256']).encode()).hexdigest()[:12]
    cache=root/'v19'
    ctrl=None
    spatial=None
    manifest=[]
    for n,(row,read) in enumerate(jobs,1):
        print('Preparing',n,'/',len(jobs),Path(row.episode).name,flush=True)
        sig=row.telemetry_sha256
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
        ds=val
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
        observed=perturb(data,sig,level,draw)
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
        manifest.append(dict(episode=row.episode,telemetry_sha256=sig,split='external',geometry=enabled,total=len(past),eligible=len(keep)))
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
    pd.DataFrame(manifest).to_csv(out/'manifest.csv',index=False)
    if not len(val): raise ValueError('No eligible windows: check episode duration')
    print('Eligible windows',len(val),flush=True)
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
        maps=torch.from_numpy(dense_maps(ds,batch)).to(device).float()/255
        return z,moved,maps

    init=Fusion().to(device)
    nets={k:copy.deepcopy(init) for k in MODES}

    ck=torch.load(args.experiment/'last.pt',map_location='cpu',weights_only=True)
    if ck['epoch']!=args.epochs or ck['head']!=args.head or Path(ck['run']).resolve()!=args.run.resolve():
        raise ValueError('Checkpoint/config mismatch')
    for mode,net in nets.items(): net.load_state_dict(ck['models'][mode]); net.eval()
    loader=DataLoader(val,batch_size=args.batch_size,shuffle=False,num_workers=0)
    rows=[]; seen=set()
    with torch.no_grad():
        for step,batch in enumerate(loader,1):
            inputs=frozen(val,batch)
            outputs={'v28':inputs[0],**{k:m(*inputs,k) for k,m in nets.items()}}
            if not all(torch.isfinite(z).all() for z in outputs.values()): raise ValueError('Invalid output')
            masks={k:(v.reshape(-1,2,180,320)>0).cpu().numpy() for k,v in outputs.items()}
            for b,(e,i) in enumerate(zip(batch[0].tolist(),batch[1].tolist())):
                d=val.episodes[e]
                for k,h in enumerate((.5,1.)):
                    j=d['future'][i,k+1]
                    ref=d[f'ref{j}']
                    if not len(ref): continue
                    key=(d['name'],i,h)
                    if key in seen: raise ValueError('V28 window mismatch')
                    seen.add(key)
                    turn='sharp' if d['turn_deg'][i,k+1]>=15 else 'other'
                    tree=cKDTree(ref)
                    for name,mask in masks.items():
                        stats=score(mask[b,k],ref,tree)
                        drift=np.nan
                        rows.append(dict(episode=d['name'],window=i,frame=int(j),turn=turn,horizon_s=h,
                                         model=name,drift=drift,**stats))
            if step%40==0 or step==len(loader): print('Validation',step,'/',len(loader),flush=True)

    if not rows: raise ValueError('No nonempty references')
    print('Empty targets skipped:',2*len(val)-len(seen))
    report(rows,out)
    return pd.read_csv(out/'episodes.csv')
def report(rows,out):
    df=pd.DataFrame(rows)
    df.to_csv(out/'windows.csv',index=False)
    data=pd.concat([df,df.assign(turn='all')],ignore_index=True)
    ep=data.drop(columns=['window','frame','drift']).groupby(['turn','horizon_s','model','episode']).mean(numeric_only=True)
    ep.to_csv(out/'episodes.csv')
    means=ep.groupby(level=['turn','horizon_s','model']).mean()
    means.to_csv(out/'means.csv')
    print('Frozen simulation evaluation | primary persistent vs current at 1 s, all turns')
    print(means.loc['all'].round(5).to_string())
    rng=np.random.default_rng(42)
    pairs=[]
    for (turn,h),g in ep.groupby(level=['turn','horizon_s']):
        for model,ref in [('persistent','current'),('persistent','control'),('current','control'),('persistent','v28')]:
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
    print(paired.query("turn=='all' or reference=='current'").round(6).to_string(index=False))
    print('Output',out.resolve())


def robustness(frames,out):
    data=pd.concat(frames,ignore_index=True)
    data.to_csv(out/'noise_by_draw.csv',index=False)
    metrics=['f1_24','f1_12','coverage_24','precision_24','chamfer','gap95']
    grouped=data.groupby(['level','turn','horizon_s','model','episode'])[metrics].mean()
    grouped.groupby(level=['level','turn','horizon_s','model']).mean().to_csv(out/'noise_means.csv')
    rows=[]
    for (level,turn,h),g in grouped.groupby(level=['level','turn','horizon_s']):
        p=g.xs('persistent',level='model').droplevel(['level','turn','horizon_s'])
        c=g.xs('current',level='model').droplevel(['level','turn','horizon_s'])
        base=grouped.loc[(0.,turn,h,'persistent')]
        if not p.index.equals(c.index) or not p.index.equals(base.index): raise ValueError('Noise cohort changed')
        diff=p-c
        rows.append(dict(level=level,turn=turn,horizon_s=h,episodes=len(p),
            persistent_f1=p.f1_24.mean(),current_f1=c.f1_24.mean(),memory_gain=diff.f1_24.mean(),
            wins=int((diff.f1_24>0).sum()),persistent_change_vs_clean=(p.f1_24-base.f1_24).mean(),
            chamfer_change_vs_clean=(p.chamfer-base.chamfer).mean(),coverage_gain=diff.coverage_24.mean()))
    tab=pd.DataFrame(rows)
    tab.to_csv(out/'robustness.csv',index=False)
    print('Noise averaged within episode before comparison')
    print(tab.query("turn=='all'").round(5).to_string(index=False))

def seed_summary(runs,out):
    parts=[]
    original=None
    for seed,folder in runs.items():
        ep=pd.read_csv(folder/'episodes.csv')
        w=pd.read_csv(folder/'windows.csv')
        keys=set(map(tuple,w[['episode','window','frame','horizon_s','model']].to_numpy()))
        if len(keys)!=len(w): raise ValueError('Duplicate window')
        if original is None: original=keys
        if original!=keys: raise ValueError('Seed cohorts differ')
        parts.append(ep.assign(seed=seed))
    all_ep=pd.concat(parts,ignore_index=True)
    all_ep.to_csv(out/'seed_episodes.csv',index=False)
    pivot=all_ep.pivot(index=['seed','turn','horizon_s','episode'],columns='model',values='f1_24')
    if pivot.isna().any().any(): raise ValueError('Unmatched seed results')
    pivot['memory_gain']=pivot.persistent-pivot.current
    pivot['vs_control']=pivot.persistent-pivot.control
    tab=pivot.groupby(level=['seed','turn','horizon_s']).mean().reset_index()
    tab.to_csv(out/'seeds.csv',index=False)
    tab.groupby(['turn','horizon_s']).memory_gain.agg(['mean','std','min','max']).to_csv(out/'seed_spread.csv')
    print('Validation by fusion training seed')
    print(tab.query("turn=='all'").round(6).to_string(index=False))

def train_seeds(args,out):
    runs={args.seed:args.experiment}
    for seed in args.seeds:
        if seed in runs: continue
        print('Training fusion heads with seed',seed,flush=True)
        cmd=[sys.executable,'-u','dwd_v31b.py','--seed',str(seed),'--epochs',str(args.epochs),
             '--batch-size',str(args.training_batch),'--run',str(args.run),'--head',args.head]
        folder=None
        with (out/f'seed_{seed}.log').open('w',encoding='utf8') as log:
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                                  encoding='utf8',errors='replace',env=dict(os.environ,PYTHONIOENCODING='utf8'))
            try:
                for line in proc.stdout:
                    log.write(line); log.flush(); print(line,end='',flush=True)
                    if line.startswith('Output '):
                        loc=line.strip()[7:]
                        if loc.endswith((' cuda',' cpu')): loc=loc.rsplit(' ',1)[0]
                        folder=Path(loc)
                if proc.wait()!=0: raise RuntimeError('Training failed. See '+log.name)
            except BaseException:
                if proc.poll() is None: proc.terminate()
                raise
        if folder is None or not (folder/'episodes.csv').exists(): raise ValueError('Cannot locate seed output')
        cfg=json.loads((folder/'config.json').read_text())
        if int(cfg['seed'])!=seed: raise ValueError('Wrong training seed')
        runs[seed]=folder
        (out/'seed_runs.json').write_text(json.dumps(runs,default=str,indent=2))
    seed_summary(runs,out)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['external','noise','seeds','all','final'])
    ap.add_argument('--experiment',type=Path,default=Path('v31b_20261215_213229_032430'))
    ap.add_argument('--root',type=Path,default=Path(r'C:\world model6'))
    ap.add_argument('--fresh',type=Path)
    ap.add_argument('--batch-size',type=int,default=2)
    ap.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    ap.add_argument('--levels',type=float,nargs='+',default=[.5,1,2,5])
    ap.add_argument('--draws',type=int,default=1)
    args=ap.parse_args()
    if args.stage=='final' and not args.fresh: ap.error('Use final --fresh "C:\\world model7" with newly collected layouts')
    if args.stage!='final' and args.fresh: ap.error('--fresh is only for final')
    if args.batch_size<1 or args.draws<1 or any(not np.isfinite(n) or n<=0 for n in args.levels):
        ap.error('Use positive batch size, draws and noise levels. Clean is included automatically.')
    if len(set(args.levels))!=len(args.levels): ap.error('Repeated noise level')
    cfg=json.loads((args.experiment/'config.json').read_text())
    args.run=Path(cfg['run']); args.head=cfg['head']; args.seed=int(cfg['seed'])
    args.epochs=int(cfg['epochs']); args.training_batch=int(cfg['batch_size'])
    if cfg.get('resume'): ap.error('Select the original training folder')
    out=Path('v31suite_'+args.stage+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Suite output',out.resolve(),flush=True)
    protocol=dict(vars(args),noise='per interval speed 0.02 m/s and yaw rate 1 deg/s times level, integrated',
                  primary='persistent minus current F1@24 at 1s, all eligible windows, equal episode weight',
                  checkpoint_sha256=hashlib.sha256((args.experiment/'last.pt').read_bytes()).hexdigest())
    (out/'protocol.json').write_text(json.dumps(protocol,default=str,indent=2))
    if args.stage!='seeds':
        import torch,gc
        device='cuda' if torch.cuda.is_available() else 'cpu'
        if args.stage=='final':
            exclude=set()
            for root in {args.root,Path(r'C:\world model5')}:
                if root.resolve()==args.fresh.resolve(): ap.error('Final requires a different root')
                if root==args.root or root.is_dir():
                    print('Checking previous cohort',root,flush=True)
                    exclude.update(r.telemetry_sha256 for r,_ in discover(root))
            jobs=discover(args.fresh,exclude)
        else:
            jobs=discover(args.root)
        pd.DataFrame([vars(r) for r,_ in jobs]).to_csv(out/'cohort.csv',index=False)
        tests=[(0.,0)]
        if args.stage in ('noise','all'):
            tests.extend((n,d) for n in args.levels for d in range(1,args.draws+1))
        frames=[]
        for level,draw in tests:
            sub=out/('clean' if not level else f'noise_{level}_draw_{draw}')
            sub.mkdir()
            df=evaluate(args,sub,jobs,device,level,draw)
            frames.append(df.assign(level=level,draw=draw))
            gc.collect()
            if device=='cuda': torch.cuda.empty_cache()
        if len(frames)>1: robustness(frames,out)
    if args.stage in ('seeds','all'): train_seeds(args,out)
    print('Suite completed',out.resolve())

if __name__=='__main__': main()
