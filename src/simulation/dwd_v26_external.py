"""V26 frozen external comparison on the reused world model6 cohort."""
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
    ap.add_argument('external_root', type=Path, nargs='?', default=Path(r'C:\world model6'))
    ap.add_argument('--v26-run',type=Path,default=Path('v26_alignment_20261215_162012_195581'))
    ap.add_argument('--batch-size', type=int, default=2)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if args.batch_size < 1: ap.error('Positive batch size required')
    print('Loading frozen models and external episodes...',flush=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck=torch.load(args.v26_run/'last.pt',map_location='cpu',weights_only=True)
    if ck['epoch']!=motion.config(args.v26_run)['epochs']:
        raise ValueError('Incomplete V26 checkpoint')
    args.v24_run=Path(ck['v24_run'])
    heads={}
    for key in ('v24','v25'):
        head=v21.Memory()
        head.load_state_dict(ck['heads'][key])
        heads[key]=head.to(device).eval().requires_grad_(False)
    print('V26 epoch',ck['epoch'],device,flush=True)
    v24_path = args.v24_run / 'best.pt'
    if not v24_path.is_file():
        ap.error('V24 run folder must contain best.pt')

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
    cache_root = Path('dataset_cache/v19c_external')
    cache = cache_root / 'v19c' / hashlib.sha256(str(v17run.resolve()).encode()).hexdigest()[:12]
    jobs, seen = [], set()
    for name, read in audit.V.discover([args.external_root]):
        ep = audit.V.load_episode(name, read)
        sig = warp.v16.exp.signature(ep)
        del ep
        if sig in held_out:
            raise ValueError('External episode overlaps development data: ' + name)
        if sig in seen:
            print('Duplicate skipped:', Path(name).name, flush=True)
            continue
        seen.add(sig)
        row = SimpleNamespace(episode=name, telemetry_sha256=sig, split='validation')
        old_cache = cache_root / 'v16' / hashlib.sha256(name.encode()).hexdigest()
        feature_cache = cache_root / 'v17' / sig
        jobs.append((row, old_cache, feature_cache, read))
    if not jobs:
        raise ValueError('No unique episodes found')

    out = Path('v26_external_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    ds = v22d.Study()
    manifest = []
    for ei, (row, old_cache, feature_cache, read) in enumerate(jobs, 1):
        print(f'Preparing {ei}/{len(jobs)} {Path(row.episode).name}', flush=True)
        if not (old_cache / 'data.npz').is_file() or not (feature_cache / 'inputs.npz').is_file():
            raise FileNotFoundError('Expected caches from the prior V22D external run are missing for '+row.episode)
        ds.add(row, old_cache, feature_cache, cache, read, meta, False)
        with np.load(old_cache/'data.npz', allow_pickle=False) as saved:
            enabled = bool(saved['enabled'])
        if not enabled:
            raise ValueError('Geometry unavailable for '+row.episode)
        d = ds.episodes[-1]
        data = audit.session(row.episode, read, row.telemetry_sha256)
        cam = warp.camera(read)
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
        if np.any(np.diff(data.sim_time_s.to_numpy(float))<=0):
            raise ValueError('Nonpositive timestep in '+row.episode)
        integrated=np.r_[0j,np.cumsum(travel*np.exp(1j*mid))]
        tracks={'v24':trajectory,'v25':(integrated,yaw)}
        counts={}
        for label,track in tracks.items():
            packed=v22d.project(d['direct320'],past,cam,track,poses)
            d[label]=(packed,grid,valid)
            counts[label]=int(np.any(packed!=d['v24'][0],axis=(1,2,3,4)).sum())
        manifest.append(dict(episode=row.episode,windows=len(past),**counts))
    pd.DataFrame(manifest).to_csv(out/'changed_windows.csv',index=False)
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    if len(jobs)!=20 or len(ds)!=815: raise ValueError('Expected the original 20 episodes / 815 windows')
    scores={}
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=False)
    for label,mode,head in [('v24','v24',memory),('control','v24',heads['v24']),('v26','v25',heads['v25'])]:
        ds.mode=mode
        print('Scoring',label,flush=True)
        ep=v21.score(baseline,head,label,loader,device,out/label)
        if len(ep)!=3*len(jobs) or not np.isfinite(ep.to_numpy()).all():
            raise ValueError('Missing or invalid metrics')
        scores[label]=ep
        if label=='v24':
            actual=ep.groupby(level='horizon_s').f1_24.mean().to_numpy()
            print('V24 F1@24',actual,flush=True)
            if not np.allclose(actual,[.94937,.85026,.69955],atol=.0001,rtol=0):
                raise ValueError('V24 baseline drift. Stop comparison.')
            print('V24 baseline reproduced',flush=True)
    means=pd.concat(scores,names=['model']).groupby(['model','horizon_s']).mean()
    means.to_csv(out/'means.csv')
    print(means.round(5).to_string())
    rows=[]
    for label,ref in [('v26','control'),('control','v24'),('v26','v24')]:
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
    print('Reused cohort, simulator history. Positive gains/reductions favor model vs reference.')
    print(report.round(6).to_string(index=False))
    print('Output',out.resolve())

if __name__=='__main__': main()
