"""V30B frozen V28 validation. Compare fixed thresholds, local peak thresholds
and directional probability ridges. Select per horizon on other episodes only.
Primary: guarded mixed vs guarded fixed, 1 s F1@24. Folds overlap, descriptive only.
Guards apply to fitting means and are not guarantees for held-out episodes.
"""
import argparse,json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import expit
from scipy.ndimage import gaussian_filter,maximum_filter,binary_dilation

def candidates(z):
    p=expit(z)
    base=z>0
    yield 'fixed50',base
    for t in (.60,.70,.85):
        yield f'fixed{round(t*100)}',z>np.log(t/(1-t))
    peak=maximum_filter(p,size=13,mode='nearest')
    for ratio in (.68,.82):
        yield f'local{round(ratio*100)}',base & (p>=ratio*peak)
    # Find a local peak across at least one of four axes, then restore
    # a small support band clipped to the original foreground.
    q=gaussian_filter(p,1.,mode='nearest')
    a=np.pad(q,1,mode='edge')
    h,w=q.shape
    ridge=np.zeros_like(base)
    for dy,dx in [(0,1),(1,0),(1,1),(1,-1)]:
        l=a[1-dy:1-dy+h,1-dx:1-dx+w]
        r=a[1+dy:1+dy+h,1+dx:1+dx+w]
        ridge |= (q>=l)&(q>=r)&(2*q-l-r>0.00001)
    ridge &= base
    for radius in (1,2):
        band=binary_dilation(ridge,iterations=radius)
        yield f'ridge{radius}',base & band
    yield 'hybrid',base & (band | (p>=.78*peak))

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

def pick(fit,fixed):
    base=fit.loc['fixed50']
    ok=(fit.coverage_24>=base.coverage_24-.02)&(fit.gap95<=base.gap95+5)&(fit['empty']<=base['empty'])
    if fixed: ok &= fit.index.str.startswith('fixed')
    return fit.loc[ok].sort_values(['f1_24','f1_12'],ascending=False,kind='stable').index[0]

def report(rows,out):
    df=pd.DataFrame(rows)
    df.to_csv(out/'windows.csv',index=False)
    drift=df[df.method=='fixed50'].groupby('horizon_s').drift.mean().max()
    print('Baseline max group mean absolute F1 drift',drift)
    if not np.isfinite(drift) or drift>.0001: raise ValueError('Baseline mismatch: inspect windows.csv')
    metrics=['f1_24','f1_12','precision_24','coverage_24','chamfer','gap95','empty','cells','far_cells']
    ep=df.groupby(['horizon_s','episode','method'])[metrics].mean().reset_index()
    ep.groupby(['horizon_s','method'])[metrics].mean().to_csv(out/'candidate_means.csv')
    selections=[]
    for h,g in ep.groupby('horizon_s'):
        if g.episode.nunique()<2: raise ValueError('Need multiple episodes')
        for e in g.episode.unique():
            fit=g[g.episode!=e].groupby('method')[metrics].mean()
            for rule,chosen in [('guard_fixed',pick(fit,True)),('guard_mixed',pick(fit,False))]:
                selections.append(dict(horizon_s=h,episode=e,method=chosen,rule=rule))
    choices=pd.DataFrame(selections)
    choices.to_csv(out/'choices.csv',index=False)
    chosen=df.merge(choices,on=['horizon_s','episode','method'])
    simple=df[df.method.isin(['fixed50','fixed70','local82','ridge2','hybrid'])].copy()
    simple['rule']=simple.method
    full=pd.concat([simple,chosen],ignore_index=True)
    data=pd.concat([full,full.assign(turn='all')],ignore_index=True)
    keys=['turn','horizon_s','rule']
    scores=data.groupby(keys+['episode'])[metrics].mean()
    scores.to_csv(out/'episodes.csv')
    summary=scores.groupby(level=keys).mean().reset_index()
    summary.to_csv(out/'summary.csv',index=False)
    pairs=[]
    for (turn,h),g in scores.groupby(level=['turn','horizon_s']):
        candidate=g.xs('guard_mixed',level='rule')
        for ref in ('fixed50','fixed70','guard_fixed'):
            delta=candidate-g.xs(ref,level='rule')
            if delta.isna().any().any(): raise ValueError('Incomplete pairing')
            pairs.append(dict(turn=turn,horizon_s=h,reference=ref,episodes=len(delta),
                wins=int((delta.f1_24>1e-10).sum()),ties=int((delta.f1_24.abs()<=1e-10).sum()),
                f1_gain=delta.f1_24.mean(),strict_gain=delta.f1_12.mean(),
                coverage_change=delta.coverage_24.mean(),chamfer_reduction=-delta.chamfer.mean(),
                gap95_reduction=-delta.gap95.mean()))
    paired=pd.DataFrame(pairs)
    paired.to_csv(out/'paired.csv',index=False)
    print('Development only | leave-one-episode-out selection')
    print(summary.query("turn=='all'").round(5).to_string(index=False))
    print('Guard mixed minus reference | primary all vs guard_fixed at 1 second')
    print(paired.query('horizon_s==1').round(6).to_string(index=False))
    print(choices.query("rule=='guard_mixed'").groupby(['horizon_s','method']).size())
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
    print('V30B | frozen validation only',flush=True)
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
    out=Path('v30b_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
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
                        for method,mask in candidates(logits[b,k]):
                            stats=measure(mask,ref,tree)
                            drift=max(abs(stats[f'f1_{t}']-previous[f'f1_{t}']) for t in (12,24)) if method=="fixed50" else np.nan
                            rows.append(dict(episode=d['name'],window=i,frame=int(j),horizon_s=h,
                                             turn=turn,method=method,drift=drift,**stats))
                if step%40==0 or step==len(loader): print('Audit',step,'/',len(loader),flush=True)
        if seen!=set(old.index): raise ValueError('V28 windows differ')
    report(rows,out)

if __name__=='__main__': main()
