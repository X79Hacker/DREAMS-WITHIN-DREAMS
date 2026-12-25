"""V26 matched retraining of ordered memory on the saved development split."""
import copy, os
import json
import argparse, hashlib
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import dwd_v19a as audit
import dwd_v17_future_warp as warp
import dwd_v19c as v19
import dwd_v21 as v21
import dwd_v22c as motion
import dwd_v22d as v22d

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--epochs',type=int,default=4)
    ap.add_argument('--v24-run', type=Path, default=Path('v24_noise_robust_20261215_154853_330717'), help='V24 output directory containing best.pt')
    ap.add_argument('--batch-size', type=int, default=2)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if args.batch_size < 1: ap.error('Positive batch size required')
    print('Loading frozen models and development split...',flush=True)
    v24_path = args.v24_run / 'best.pt'
    if not v24_path.is_file():
        ap.error('V24 run folder must contain best.pt')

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
    memory = v21.Memory().to(device).eval()
    memory.load_state_dict(v21_state['heads']['ordered'])
    memory.requires_grad_(False)
    new_net = motion.Motion(v24_state['odometry']['cal'].cpu().numpy()).to(device).eval()
    new_net.load_state_dict(v24_state['odometry'])

    if args.epochs<1: ap.error('Positive epochs required')
    if set(split.split)!={'train','validation'} or len(held_out)!=len(split):
        raise ValueError('Invalid development split')
    new_net.requires_grad_(False)
    source=Path(cfg16['cache'])/warp.digest(control+raw_meta+b'v16a')[:16]
    features=Path(cfg17['cache'])/cfg17['feature_key']
    cache=Path('dataset_cache/v19c_01')/cfg17['feature_key']
    readers=dict(audit.V.discover([Path(x) for x in meta['training_roots']]))
    out=Path('v26_alignment_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Output',out.resolve(),device,flush=True)
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    sets={key:v22d.Study() for key in ('train','validation')}
    manifest=[]
    for n,row in enumerate(split.itertuples(index=False),1):
        print('Preparing',n,'/',len(split),row.split,flush=True)
        ds=sets[row.split]
        read=readers[row.episode]
        old_cache=source/row.telemetry_sha256
        feature_cache=features/row.telemetry_sha256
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
        grid,valid = v22d.grids(poses,cam)

        # V25 integrates forward speed and yaw rate through each anchor.
        # Entries after the anchor are never indexed by project().
        z=data.gt_x_m.to_numpy(float)+1j*data.gt_y_m.to_numpy(float)
        yaw=np.unwrap(np.deg2rad(data.gt_yaw_deg.to_numpy(float)))
        mid=(yaw[1:]+yaw[:-1])/2
        travel=(np.diff(z)*np.exp(-1j*mid)).real
        if np.any(np.diff(data.sim_time_s.to_numpy(float))<0):
            raise ValueError('Nonpositive timestep in '+row.episode)
        integrated=np.r_[0j,np.cumsum(travel*np.exp(1j*mid))]

        tracks={'v24':trajectory,'v25':(integrated,yaw)}
        for label,track in tracks.items():
            packed=v22d.project(d['direct320'],past,cam,track,poses)
            d[label]=(packed,grid,valid)
        changed=int(np.any(d['v24'][0]!=d['v25'][0],axis=(1,2,3,4)).sum())
        manifest.append(dict(split=row.split,episode=row.episode,enabled=enabled,windows=len(past),changed=changed))
    pd.DataFrame(manifest).to_csv(out/'manifest.csv',index=False)
    train,val=sets['train'],sets['validation']
    for key,ds in sets.items():
        subset=[r for r in manifest if r['split']==key]
        print(key,len(ds),'windows, geometry',sum(r['enabled'] for r in subset),'/',len(subset))
        if len(ds)!=meta[key+'_windows'] or not any(r['changed'] for r in subset):
            raise ValueError('Window count mismatch or no alignment differences')
    torch.manual_seed(args.seed)
    # Both memory heads start fresh from identical weights. Same data order and update budget.
    control_head=v21.Memory().to(device)
    heads={'v24':control_head,'v25':copy.deepcopy(control_head)}
    opts={k:torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001) for k,m in heads.items()}
    history=[]
    for epoch in range(1,args.epochs+1):
        order=np.random.default_rng(args.seed+epoch).permutation(len(train))
        stats={'epoch':epoch}
        for mode,head in heads.items():
            train.mode=mode
            head.train()
            loader=DataLoader(train,batch_size=args.batch_size,sampler=order.tolist(),num_workers=0)
            losses=[]
            for step,batch in enumerate(loader,1):
                target=batch[-1]['direct320'][2].to(device).float().unsqueeze(2)
                opt=opts[mode]
                opt.zero_grad(set_to_none=True)
                logits=v21.forward(batch,device,baseline,head,'ordered')
                loss=warp.v16.v11.hybrid_loss(logits,target)
                if not torch.isfinite(loss): raise ValueError('Invalid loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),2.,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.item())
                if step%250==0 or step==len(loader):
                    print(epoch,mode,step,'/',len(loader),flush=True)
            stats[mode]=float(np.mean(losses))
        print(stats,flush=True)
        history.append(stats)
        torch.save(dict(epoch=epoch,history=history,heads={k:v.state_dict() for k,v in heads.items()},
                        v24_run=str(args.v24_run)),out/'pending.pt')
        os.replace(out/'pending.pt',out/'last.pt')
    scores={}
    loader=DataLoader(val,batch_size=args.batch_size,num_workers=0)
    for label,mode,head in [('frozen24','v24',memory),('frozen25','v25',memory),
                            ('control','v24',heads['v24']),('v26','v25',heads['v25']),
                            ('control_swapped','v25',heads['v24']),('v26_swapped','v24',heads['v25'])]:
        val.mode=mode
        print('Scoring',label,flush=True)
        ep=v21.score(baseline,head.eval(),label,loader,device,out/label)
        if len(ep)!=3*len(val.episodes) or not np.isfinite(ep.to_numpy()).all():
            raise ValueError('Incomplete metrics')
        scores[label]=ep
    means=pd.concat(scores,names=['model']).groupby(['model','horizon_s']).mean()
    means.to_csv(out/'means.csv')
    print(means.round(5).to_string())
    rows=[]

    for label,ref in [('v26','control'),('v26','frozen24'),('v26','frozen25'),
                      ('v26','v26_swapped'),('control_swapped','control'),('frozen25','frozen24')]:
        diff=scores[label]-scores[ref]
        if diff.isna().any().any(): raise ValueError('Unmatched episodes')
        for h in (*warp.HORIZONS,'macro'):
            g=diff.groupby(level='episode').mean() if h=='macro' else diff.xs(h,level='horizon_s')
            x=g.f1_24.to_numpy()
            lo,hi=np.quantile(np.random.default_rng(args.seed).choice(x,(10000,len(x))).mean(1),[.025,.975])
            rows.append(dict(model=label,reference=ref,horizon=h,f1_24_gain=x.mean(),low=lo,high=hi,
                wins=int((x>0).sum()),f1_12_gain=g.f1_12.mean(),chamfer_reduction=-g.chamfer_hd_px.mean(),
                gap95_reduction=-g.gap95_hd_px.mean()))
    report=pd.DataFrame(rows)
    report.to_csv(out/'paired.csv',index=False)
    print('Development only. Positive gains favor model over reference. Primary: v26 vs control at 1 s.')
    print(report.round(6).to_string(index=False))
    print('Output',out.resolve())

if __name__=='__main__': main()
