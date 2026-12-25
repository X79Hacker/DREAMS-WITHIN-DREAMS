"""V27 leave-one-episode-out logit fusion on development data."""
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

    ap.add_argument('--v26-run',type=Path,default=Path('v26_alignment_20261215_162012_195581'))
    ap.add_argument('--batch-size', type=int, default=2)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if args.batch_size < 1: ap.error('Positive batch size required')
    print('Loading frozen models and validation episodes...',flush=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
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
    from scipy.spatial import cKDTree
    from torch.utils.data import default_collate
    if split.telemetry_sha256.duplicated().any(): raise ValueError('Duplicate signature')
    split=split[split.split=='validation']
    source=Path(cfg16['cache'])/warp.digest(control+raw_meta+b'v16a')[:16]
    features=Path(cfg17['cache'])/cfg17['feature_key']
    cache=Path('dataset_cache/v19c_01')/cfg17['feature_key']
    readers=dict(audit.V.discover([Path(x) for x in meta['training_roots']]))
    out=Path('v27_fusion_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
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

    if len(split)!=22 or len(ds)!=674: raise ValueError('Expected 22 validation episodes / 674 windows')
    weights=[0.,.25,.5,.75,1.]
    rows=[]
    print('Computing both forecasts once per batch',flush=True)
    with torch.no_grad():
        for start in range(0,len(ds),args.batch_size):
            ids=range(start,min(start+args.batch_size,len(ds)))
            logits=[]
            for key in ('v24','v25'):
                ds.mode=key
                batch=default_collate([ds[i] for i in ids])
                z=v21.forward(batch,device,baseline,heads[key],'ordered')[:,:,0]
                if not torch.isfinite(z).all(): raise ValueError('Invalid logits')
                logits.append(z)
            x,y=logits
            masks=torch.stack([x>0,*[(x*(1-w)+y*w)>0 for w in weights[1:-1]],y>0]).cpu().numpy()
            for b,i in enumerate(ids):
                ei,wi=ds.rows[i]
                d=ds.episodes[ei]
                for k,j in enumerate(d['future'][wi]):
                    ref=d[f'ref{j}']
                    if not len(ref): continue
                    tree=cKDTree(ref)
                    for q,w in enumerate(weights):
                        rows.append(dict(episode=d['name'],window=wi,horizon=float(warp.HORIZONS[k]),
                            weight=w,**audit.measure(masks[q,b,k],ref,tree)))
            if start//args.batch_size%25==0 or ids.stop==len(ds):
                print('Scored',ids.stop,'/',len(ds),flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(out/'windows.csv',index=False)
    cols=['f1_24','f1_12','precision_24','coverage_24','chamfer_hd_px','gap95_hd_px']
    ep=df.groupby(['episode','horizon','weight'])[cols].mean()
    if len(ep)!=22*3*len(weights) or not np.isfinite(ep.to_numpy()).all(): raise ValueError('Incomplete scores')
    table=ep.f1_24.unstack('weight')
    avg=table.groupby(level='horizon').mean()
    print('Validation F1@24 by V26 weight',avg.round(6),sep='\n')
    if not np.allclose(avg[[0.,1.]].to_numpy(),[[.97511,.97641],[.91666,.91664],[.78725,.78641]],rtol=0,atol=.0001):
        raise ValueError('V26 baselines differ from saved run. Check checkpoints and caches.')
    def choose(t):
        means=t.groupby(level='horizon').mean()
        return float(means.mean().idxmax()),[float(w) for w in means.idxmax(axis=1)]
    outputs=[]
    for name in table.index.unique('episode'):
        shared,individual=choose(table.drop(index=name,level='episode'))
        for method,ws in [('control',[0.]*3),('v26',[1.]*3),('equal',[.5]*3),('shared',[shared]*3),('v27',individual)]:
            for h,w in zip(sorted(table.index.unique('horizon')),ws):
                outputs.append(dict(method=method,episode=name,horizon=h,weight=w,**ep.loc[(name,h,w)].to_dict()))
    result=pd.DataFrame(outputs)
    result.to_csv(out/'episodes.csv',index=False)
    means=result.groupby(['method','horizon'])[cols].mean()
    means.to_csv(out/'means.csv')
    print(means.round(6).to_string())
    shared,individual=choose(table)
    (out/'weights.json').write_text(json.dumps(dict(shared=shared,v27=individual,horizons=[.2,.5,1.],v26_run=str(args.v26_run)),indent=2))
    print('Full validation fit for later use: shared',shared,'V27',individual)
    by=result.set_index(['method','episode','horizon'])[cols]
    rows=[]
    for ref in ['shared','control','v26','equal']:
        diff=by.loc['v27']-by.loc[ref]
        for h in (*warp.HORIZONS,'macro'):
            g=diff.groupby(level='episode').mean() if h=='macro' else diff.xs(h,level='horizon')
            rows.append(dict(reference=ref,horizon=h,gain_f1_24=g.f1_24.mean(),wins=int((g.f1_24>0).sum()),
                ties=int((g.f1_24==0).sum()),gain_f1_12=g.f1_12.mean(),chamfer_reduction=-g.chamfer_hd_px.mean(),
                gap95_reduction=-g.gap95_hd_px.mean()))
    report=pd.DataFrame(rows)
    report.to_csv(out/'paired.csv',index=False)
    print('Development only. V27 minus reference, leave-one-episode-out weight selection. Primary: shared macro.')
    print(report.round(6).to_string(index=False))
    print('Output',out.resolve())

if __name__=='__main__': main()
