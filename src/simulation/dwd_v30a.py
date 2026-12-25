"""V30A development audit. Frozen V28. No training or oracle input.
FP bands are percentages of predicted cells at HD distances (24,48], (48,96], >96.
near12_24 is still correct at tolerance 24. Distances use nearest points, not tracks.
Horizontal width and shift are proxies: mutual nearest run centers on the same
320-grid row within 120 HD px, conditional on a match. Horizontal/branching curves
can distort these. Positive dx means right. Width excess is signed. Means weight
windows then episodes equally, ignoring undefined conditional values. Empty
predictions score zero F1/precision/coverage, undefined distance and FP rates.
"""
import argparse,json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

def runs(mask):
    y,l=np.where(np.diff(np.pad(mask.astype(np.int8),((0,0),(1,1))),axis=1)==1)
    _,r=np.where(np.diff(np.pad(mask.astype(np.int8),((0,0),(1,1))),axis=1)==-1)
    return np.column_stack([y,(l+r)*3,(r-l)*6])

def alignment(mask,truth):
    a,b=runs(mask),runs(truth)
    result=dict(pred_runs=len(a),true_runs=len(b),matched_runs=0,abs_dx=np.nan,
                signed_dx=np.nan,width_excess=np.nan,wide_pct=np.nan,shifted_pct=np.nan)
    if not len(a) or not len(b): return result
    aa=a[:,:2]*[4096,1]
    bb=b[:,:2]*[4096,1]
    dist,j=cKDTree(bb).query(aa)
    keep=(dist<=120)&(cKDTree(aa).query(bb)[1][j]==np.arange(len(a)))
    if keep.any():
        _,dx,dw=(a[keep]-b[j[keep]]).T
        result.update(matched_runs=len(dx),abs_dx=np.abs(dx).mean(),signed_dx=dx.mean(),
                      width_excess=dw.mean(),wide_pct=100*(dw>=12).mean(),
                      shifted_pct=100*(np.abs(dx)>24).mean())
    return result

def measure(mask,ref,tree):
    if mask.shape!=(180,320): raise ValueError('Expected 320x180 output')
    p=(np.argwhere(mask)[:,::-1]+.5)*6
    extra=tree.query(p)[0]
    miss=cKDTree(p).query(ref)[0]
    truth=np.zeros_like(mask)
    truth[(ref[:,1]/6).astype(int),(ref[:,0]/6).astype(int)]=True
    out=alignment(mask,truth)
    out.update(cells=len(p),empty=int(not len(p)),area_ratio=len(p)/truth.sum(),
               pred_p95=np.quantile(extra,.95) if len(p) else np.nan,
               ref_p95=np.quantile(miss,.95) if len(p) else np.nan)
    for t in (12,24):
        pr=(extra<=t).mean() if len(p) else 0.
        rec=(miss<=t).mean()
        out.update({f'precision_{t}':pr,f'coverage_{t}':rec,f'f1_{t}':2*pr*rec/max(pr+rec,1e-12)})
    for name,l,r in [('near12_24',12,24),('fp24_48',24,48),('fp48_96',48,96),('fp96plus',96,np.inf)]:
        out[name]=100*((extra>l)&(extra<=r)).mean() if len(p) else np.nan
    return out

def report(rows,out):
    df=pd.DataFrame(rows)
    df.to_csv(out/'windows.csv',index=False)
    drift=df[df.cut==.5].groupby('horizon_s').drift.mean().max()
    print('Baseline max horizon mean absolute F1 drift',drift)
    if not np.isfinite(drift) or drift>.0001: raise ValueError('Baseline mismatch. Check windows.csv')
    keys=['turn','horizon_s','cut']
    allrows=pd.concat([df,df.assign(turn='all')],ignore_index=True)
    ep=allrows.drop(columns=['frame','window','drift']).groupby(keys+['episode']).mean(numeric_only=True)
    ep.to_csv(out/'episodes.csv')
    s=ep.groupby(level=keys).mean()
    s['episodes']=ep.groupby(level=keys).size()
    s['windows']=allrows.groupby(keys).size()
    s=s.reset_index()
    s.to_csv(out/'summary.csv',index=False)
    print('Validation only | FP bands as % of all predictions | distances in HD pixels')
    cols='turn horizon_s cut episodes windows precision_24 coverage_24 f1_24 f1_12 fp24_48 fp48_96 fp96plus pred_p95 ref_p95'.split()
    print(s.query("turn=='all' or horizon_s==1")[cols].round(4).to_string(index=False))
    print('Matched horizontal runs only | width excess >=12 px and absolute shift >24 px can overlap')
    print(s.query('horizon_s==1')['turn cut pred_runs matched_runs abs_dx signed_dx width_excess wide_pct shifted_pct'.split()].round(3).to_string(index=False))
    print('Output',out.resolve())
def main():
    global audit,warp
    import dwd_v19a as audit
    import dwd_v17_future_warp as warp
    from dwd_v28_memory import torch,History,Dual,motion,v19,v21,v22d,DataLoader
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=Path('v28_memory_20261215_164919_345468'))
    ap.add_argument('--batch-size',type=int,default=2)
    ap.add_argument('--head',choices=['dual','ordered','recent'],default='dual')
    args=ap.parse_args()
    if args.batch_size<1: ap.error('Positive batch size required')
    print('V30A | frozen validation only',flush=True)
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

    split=split[split.split=='validation'].copy()
    if split.empty or split.telemetry_sha256.duplicated().any():
        raise ValueError('Invalid development split')
    new_net.requires_grad_(False)
    source=Path(cfg16['cache'])/warp.digest(control+raw_meta+b'v16a')[:16]
    features=Path(cfg17['cache'])/cfg17['feature_key']
    cache=Path('dataset_cache/v19c_01')/cfg17['feature_key']
    readers=dict(audit.V.discover([Path(x) for x in meta['training_roots']]))
    out=Path('v30a_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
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
        d['pose_inputs']=(poses[keep],cam,trajectory,keep,np.asarray(older))
        ds.rows.extend((len(ds.episodes)-1,i) for i in keep)
    pd.DataFrame(manifest).to_csv(out/'manifest.csv',index=False)
    val=sets['validation']
    print(len(val),'eligible windows',flush=True)
    if not len(val): raise ValueError('No eligible validation windows')
    loader=DataLoader(val,batch_size=args.batch_size,shuffle=False,num_workers=0)
    rows=[]; global_rows=[]
    head=Dual().to(device)
    head.variant=args.head
    for mode in ('predicted',):
        print('Preparing',mode,args.head,flush=True)
        for d in val.episodes:
            if 'pose_inputs' not in d: continue
            poses,cam,trajectory,keep,older=d['pose_inputs']

            grid,valid=v22d.grids(poses,cam)
            recent=v22d.project(d['direct320'],d['past'][keep],cam,trajectory,poses)
            early=v22d.project(d['direct320'],older,cam,trajectory,poses)
            if not np.array_equal(early[:,-1],recent[:,-1]): raise ValueError('Anchor mismatch')
            d.update(packed=np.concatenate([early[:,:4],recent],axis=1),
                     forecast_grid=grid,forecast_valid=valid,lookup={i:j for j,i in enumerate(keep)})
        head.load_state_dict(state['heads'][args.head])
        head.eval()
        old=pd.read_csv(args.run/args.head/'windows.csv')
        old['horizon_s']=old.horizon_s.round(2)
        old=old.set_index(['episode','window','horizon_s'],verify_integrity=True)
        seen=set()
        with torch.no_grad():
            for step,batch in enumerate(loader,1):
                z=v21.forward(batch,device,baseline,head,args.head)
                if not torch.isfinite(z).all(): raise ValueError('Nonfinite logits')
                logits=z[:,:,0].float().cpu().numpy()
                for b,(e,i) in enumerate(zip(batch[0].tolist(),batch[1].tolist())):
                    d=val.episodes[e]
                    for k,j in enumerate(d['future'][i]):
                        ref=d[f'ref{j}']
                        if not len(ref): continue
                        h=round(float(warp.HORIZONS[k]),2)
                        key=(d['name'],i,h)
                        previous=old.loc[key]
                        if int(previous.frame)!=j or key in seen: raise ValueError('Window mismatch')
                        seen.add(key)
                        tree=cKDTree(ref)
                        turn='sharp' if d['turn_deg'][i,k]>=15 else 'other'
                        for cut in (.5,.7,.85):
                            stats=measure(logits[b,k]>np.log(cut/(1-cut)),ref,tree)
                            drift=max(abs(stats[f'f1_{t}']-previous[f'f1_{t}']) for t in (12,24)) if cut==.5 else np.nan
                            rows.append(dict(episode=d['name'],window=i,frame=int(j),horizon_s=h,
                                             turn=turn,cut=cut,drift=drift,**stats))
                if step%40==0 or step==len(loader): print('Audit',step,'/',len(loader),flush=True)
        if seen!=set(old.index): raise ValueError('V28 windows differ')
    report(rows,out)

if __name__=='__main__': main()
