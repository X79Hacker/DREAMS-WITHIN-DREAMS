"""V30C | 1-second refinement only, frozen V28. Fixed final epoch. Validation only.
Primary comparison refined50 vs fixed60. Never use recorded future poses as inputs.
Use --resume <V30C folder> to evaluate saved weights without training.
"""
import os
import argparse,json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

def measure(mask,ref,tree):
    pts=(np.argwhere(mask)[:,::-1]+.5)*6
    diag=np.hypot(1920,1080)
    a=tree.query(pts)[0] if len(pts) else np.array([diag])
    b=cKDTree(pts).query(ref)[0] if len(pts) else np.array([diag])
    out=dict(empty=int(not len(pts)),cells=len(pts),chamfer=(a.mean()+b.mean())/2,
             gap95=np.quantile(b,.95),far_cells=int((a>96).sum()) if len(pts) else 0)
    for t in (12,24):
        pr=(a<=t).mean()
        rec=(b<=t).mean()
        out.update({f'precision_{t}':pr,f'coverage_{t}':rec,f'f1_{t}':2*pr*rec/max(pr+rec,1e-12)})
    return out

def main():
    global audit,warp
    import dwd_v19a as audit
    import dwd_v17_future_warp as warp
    from dwd_v28_memory import torch,History,Dual,motion,v19,v21,v22d,DataLoader
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=Path('v28_memory_20261215_164919_345468'))
    ap.add_argument('--batch-size',type=int,default=2)
    ap.add_argument('--head',choices=['dual','ordered','recent'],default='dual')
    ap.add_argument('--epochs',type=int,default=4)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--resume',type=Path,help='V30C output folder with last.pt; evaluate only')
    args=ap.parse_args()
    if args.epochs<1: ap.error('Positive epochs required')
    torch.manual_seed(args.seed)
    if args.batch_size<1: ap.error('Positive batch size required')
    print('V30C | frozen V28, trainable 1 s residual',flush=True)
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
    if args.resume: split=split.loc[split.split=='validation']
    source=Path(cfg16['cache'])/warp.digest(control+raw_meta+b'v16a')[:16]
    features=Path(cfg17['cache'])/cfg17['feature_key']
    cache=Path('dataset_cache/v19c_01')/cfg17['feature_key']
    readers=dict(audit.V.discover([Path(x) for x in meta['training_roots']]))
    out=Path('v30c_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Output',out.resolve(),device,flush=True)
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    sets={key:History() for key in ('train','validation')}
    manifest=[]; labels={}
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

    class Refiner(nn.Module):
        def __init__(self):
            super().__init__()
            self.context=nn.Sequential(nn.Conv2d(25,8,3,padding=1),nn.SiLU())
            self.net=nn.Sequential(nn.Conv2d(16,16,3,padding=1),nn.SiLU(),
                nn.Conv2d(16,16,3,dilation=2,padding=2),nn.SiLU(),
                nn.Conv2d(16,12,3,dilation=4,padding=4),nn.SiLU(),nn.Conv2d(12,1,1))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def forward(self,z,ctx,seq):
            prob=z.sigmoid()
            cues=torch.cat([z.clamp(-10,10)/10,prob,F.avg_pool2d(prob,5,1,2),
                F.avg_pool2d(prob,15,1,7),seq[:,-1:],seq[:,-5:].mean(1,keepdim=True),
                seq[:,:4].mean(1,keepdim=True),seq.amax(1,keepdim=True)],1)
            low=F.interpolate(self.context(ctx),size=z.shape[-2:],mode='bilinear',align_corners=False)
            return z+2.5*self.net(torch.cat([cues,low],1)).tanh()

    @torch.no_grad()
    def frozen(batch):
        rgb,ctx=v19.shared(batch,device)
        hist,prior,_=batch[-1]['direct320']
        prior=prior.to(device).float()
        seq=batch[-1]['aligned'].to(device).float()
        base=baseline(rgb,ctx,hist.to(device).float(),prior)
        z=head(base,seq,prior,ctx)[:,2]
        return z,ctx.reshape(len(z),3,50,45,80)[:,2,24:49],seq[:,:,2]

    def objective(z,target):
        # Approximate proximity in grid cells. Exact HD metrics only at evaluation.
        base=warp.v16.v11.hybrid_loss(z[:,None],target[:,None])
        p=z.sigmoid()
        near=F.max_pool2d(target,7,1,3)
        recover=F.max_pool2d(p,5,1,2)
        extra=(p*(1-near)).sum((1,2,3))/(1+p.sum((1,2,3)))
        miss=((1-recover)*target).sum((1,2,3))/(1+target.sum((1,2,3)))
        return base+.10*extra.mean()+.20*miss.mean()

    net=Refiner().to(device)
    if args.resume:
        ck=torch.load(args.resume/'last.pt',map_location='cpu',weights_only=True)
        if ck['head']!=args.head or Path(ck['run']).resolve()!=args.run.resolve():
            raise ValueError('Use the same --run and --head as training')
        net.load_state_dict(ck['state'])
        print('Evaluation only, epoch',ck['epoch'])
    else:
        if not len(train): raise ValueError('Missing training data')
        print('Training windows',len(train),'validation windows',len(val),flush=True)
        opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.0001)
        loader=DataLoader(train,batch_size=args.batch_size,shuffle=True,num_workers=0)
        for epoch in range(1,args.epochs+1):
            net.train()
            losses=[]
            for step,batch in enumerate(loader,1):
                z,ctx,seq=frozen(batch)
                target=batch[-1]['direct320'][2][:,2:3].to(device).float()
                if z.shape!=target.shape or seq.shape[1]!=9: raise ValueError('Unexpected V28 shapes')
                opt.zero_grad(set_to_none=True)
                refined=net(z,ctx,seq)
                if epoch==step==1 and not torch.equal(z,refined): raise ValueError('Expected identity initialization')
                loss=objective(refined,target)
                if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.item())
                if step==1 or step%250==0 or step==len(loader):
                    print('Epoch',epoch,'batch',step,'/',len(loader),'loss',round(float(np.mean(losses)),6),flush=True)
            torch.save(dict(epoch=epoch,state=net.state_dict(),head=args.head,run=str(args.run.resolve())),out/'pending.pt')
            os.replace(out/'pending.pt',out/'last.pt')
    net.eval()
    old=pd.read_csv(args.run/args.head/'windows.csv')
    old=old[np.isclose(old.horizon_s,1)].set_index(['episode','window'],verify_integrity=True)
    seen=set()
    rows=[]
    loader=DataLoader(val,batch_size=args.batch_size,num_workers=0)
    with torch.no_grad():
        for step,batch in enumerate(loader,1):
            z,ctx,seq=frozen(batch)
            refined=net(z,ctx,seq)
            if not torch.isfinite(refined).all(): raise ValueError('Nonfinite validation prediction')
            raw=z[:,0].cpu().numpy()
            new=refined[:,0].cpu().numpy()
            for b,(e,i) in enumerate(zip(batch[0].tolist(),batch[1].tolist())):
                d=val.episodes[e]
                j=d['future'][i,2]
                ref=d[f'ref{j}']
                if not len(ref): continue
                key=(d['name'],i)
                prev=old.loc[key]
                if int(prev.frame)!=j or key in seen: raise ValueError('V28 window mismatch')
                seen.add(key)
                turn='sharp' if d['turn_deg'][i,2]>=15 else 'other'
                tree=cKDTree(ref)
                for label,x,t in [('fixed50',raw,.5),('fixed60',raw,.6),('fixed70',raw,.7),('refined50',new,.5)]:
                    stats=measure(x[b]>np.log(t/(1-t)),ref,tree)
                    drift=max(abs(stats[f'f1_{r}']-prev[f'f1_{r}']) for r in (12,24)) if label=='fixed50' else np.nan
                    rows.append(dict(episode=d['name'],window=i,frame=int(j),turn=turn,method=label,drift=drift,**stats))
            if step%40==0 or step==len(loader): print('Validation',step,'/',len(loader),flush=True)
    if seen!=set(old.index): raise ValueError('Incomplete V28 validation match')
    report(rows,out)

def report(rows,out):
    df=pd.DataFrame(rows)
    df.to_csv(out/'windows.csv',index=False)
    drift=df.drift.mean()
    print('Baseline mean absolute F1 drift',drift)
    if not np.isfinite(drift) or drift>.0001: raise ValueError('V28 mismatch. Inspect windows.csv')
    full=pd.concat([df,df.assign(turn='all')],ignore_index=True)
    ep=full.drop(columns=['frame','window','drift']).groupby(['turn','method','episode']).mean(numeric_only=True)
    ep.to_csv(out/'episodes.csv')
    means=ep.groupby(level=['turn','method']).mean()
    means.to_csv(out/'means.csv')
    print('Development only | 1 s | primary refined50 vs fixed60')
    print(means.loc['all'].round(5).to_string())
    rng=np.random.default_rng(42)
    pairs=[]
    for turn,g in ep.groupby(level='turn'):
        for ref in ('fixed60','fixed50','fixed70'):
            delta=g.xs('refined50',level='method')-g.xs(ref,level='method')
            if delta.isna().any().any(): raise ValueError('Missing pair')
            x=delta.f1_24.to_numpy()
            lo,hi=np.quantile(rng.choice(x,(10000,len(x))).mean(1),[.025,.975]) if len(x)>1 else (np.nan,np.nan)
            pairs.append(dict(turn=turn,reference=ref,episodes=len(x),wins=int((x>0).sum()),
                f1_gain=x.mean(),low=lo,high=hi,strict_gain=delta.f1_12.mean(),
                precision_gain=delta.precision_24.mean(),coverage_gain=delta.coverage_24.mean(),
                chamfer_reduction=-delta.chamfer.mean(),gap95_reduction=-delta.gap95.mean()))
    paired=pd.DataFrame(pairs)
    paired.to_csv(out/'paired.csv',index=False)
    print('Positive favors refinement | descriptive episode bootstrap')
    print(paired.round(6).to_string(index=False))
    print('Output',out.resolve())

if __name__=='__main__': main()
