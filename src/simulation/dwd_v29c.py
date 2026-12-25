"""V29C frozen V28 validation miss audit. Oracle future poses injected into explicit projection and warp only. Cached backbone unchanged.
Run beside the V28 dependencies. The three categories are assigned in priority
order at each tolerance. Unmatched does not establish physical invisibility.
"""
import argparse,json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

def classify(distances,tol):
    current=distances[0]<=tol
    history=np.minimum.reduce(distances[1:])<=tol
    return np.where(current,0,np.where(history,1,2))

def breakdown(labels,errors,tol):
    for n,key in enumerate(('current','history_only','unmatched')):
        mask=labels==n
        misses=mask & (errors>tol)
        yield dict(category=key,points=int(mask.sum()),misses=int(misses.sum()),
                   geometry_pct=100*mask.mean(),miss_pp=100*misses.mean())

def geometry(row,read,meta,source,ds_data):
    d=audit.session(row.episode,read,row.telemetry_sha256)
    with np.load(source/row.telemetry_sha256/'data.npz',allow_pickle=False) as a:
        if not bool(a['enabled']): raise ValueError('Geometry disabled '+row.episode)
        past,future=a['past'],a['future']
    w,h,fx,fy,cx,cy,mf,ml,mh,plane=warp.camera(read)
    if (w,h)!=(1920,1080) or mh<=plane: raise ValueError('Check HD camera calibration')
    names=d.image.astype(str).tolist()
    paths=audit.curves_for(read,set(names))
    times=d.sim_time_s.to_numpy(float)
    rot=np.exp(1j*np.deg2rad(d.gt_yaw_deg.to_numpy(float)))
    cam=d.gt_x_m.to_numpy(float)+1j*d.gt_y_m.to_numpy(float)+complex(mf,ml)*rot
    refs=[]; world=[]
    for j,name in enumerate(names):
        p=audit.points(np.asarray(audit.draw(paths.get(name,[]),1920))>0)
        refs.append(p)
        x,y=p[p[:,1]>cy].T
        z=fy*(mh-plane)/(y-cy)
        local=z*(1-1j*(x-cx)/fx)
        world.append(cam[j]+rot[j]*local[(z>.05)&(z<100)])
    rows=[]; skipped=0; eligible=0
    for i,tail in enumerate(past):
        anchor=tail[-1]
        wanted=times[anchor]-np.array([3.8,2.8,1.8,1.2])
        if wanted[0]<times[0]-1e-6: continue
        ids=np.array([audit.V.nearest_index(times,q) for q in wanted])
        if np.max(np.abs(times[ids]-wanted))>.15 or np.any(np.diff(times[np.r_[ids,tail]])<=0): continue
        eligible+=1
        groups=[[anchor],tail[-5:-1],ids,sorted(set(range(anchor))-set(np.r_[ids,tail[-5:]]))]
        clouds=[np.concatenate([world[n] for n in g]) if len(g) else np.empty(0,complex) for g in groups]
        for k,j in enumerate(future[i]):
            if j<=anchor: raise ValueError('Invalid future index')
            ref=refs[j]
            if not len(ref):
                skipped+=1
                continue
            distances=[]
            for cloud in clouds:
                local=(cloud-cam[j])/rot[j]
                local=local[(local.real>.05)&(local.real<100)]
                u=cx-fx*local.imag/local.real
                v=cy+fy*(mh-plane)/local.real
                ok=(u>=0)&(u<w)&(v>=0)&(v<h)
                tree=cKDTree(np.column_stack((u[ok],v[ok])))
                distances.append(tree.query(ref,distance_upper_bound=24.01)[0])
            yaw=abs(np.angle(rot[j]/rot[anchor],deg=True))
            for tol in (12,24):

                if not np.array_equal(ds_data[f'ref{j}'],ref): raise ValueError('HD reference mismatch')
                yield (i,k,tol), (classify(distances,tol), 'sharp' if yaw>=15 else 'other',int(j))

def summarize(df):
    data=pd.concat([df,df.assign(turn='all')],ignore_index=True)
    keys=['model','tol_px','horizon_s','turn','category']
    ep=data.groupby(keys+['episode'])[['geometry_pct','miss_pp']].mean()
    summary=ep.groupby(level=keys).mean()
    summary['episodes']=ep.groupby(level=keys).size()
    summary['windows_with_points']=data.points.gt(0).groupby([data[x] for x in keys]).sum()
    summary['miss_rate_pct']=100*summary.miss_pp/summary.geometry_pct.replace(0,np.nan)
    total=summary.miss_pp.groupby(level=keys[:-1]).transform('sum')
    summary['share_of_misses_pct']=100*summary.miss_pp/total.replace(0,np.nan)
    return ep,summary.reset_index()


def variants(pred,xy,yaw,anchors,future):
    """Convert world poses to relative body transforms in metres and radians."""
    a=anchors[:,None]
    move=(xy[future]-xy[a])*np.exp(-1j*yaw[a])
    delta=np.angle(np.exp(1j*(yaw[future]-yaw[a])))
    truth=np.stack([move.real,move.imag,delta],axis=-1)
    if truth.shape!=pred.shape or not np.isfinite(truth).all() or (future<=a).any():
        raise ValueError('Invalid recorded pose or time order')
    return dict(predicted=pred,fix_xy=np.concatenate([truth[...,:2],pred[...,2:]],-1),
                fix_yaw=np.concatenate([pred[...,:2],truth[...,2:]],-1),fix_both=truth)

def report(check,df,out):
    check.to_csv(out/'scores.csv',index=False)
    df.to_csv(out/'misses.csv',index=False)
    base=check.query("model=='predicted'")
    drift=base.groupby(['horizon_s','tol_px']).drift.mean().max()
    print('Baseline maximum group mean absolute F1 drift',drift)
    if not np.isfinite(drift) or drift>0.0001: raise ValueError('Baseline drift: inspect scores.csv')
    ep,summary=summarize(df)
    ep.to_csv(out/'category_episodes.csv')
    summary.to_csv(out/'categories.csv',index=False)
    for cat in ('current','history_only','unmatched'):
        check[cat]=df[df.category==cat].miss_pp.to_numpy()
    if not np.allclose(check[['current','history_only','unmatched']].sum(axis=1),100*(1-check.coverage)):
        raise ValueError('Miss accounting failed')
    data=pd.concat([check,check.assign(turn='all')],ignore_index=True)
    metrics=['f1','precision','coverage','chamfer','gap95','current','history_only','unmatched']
    keys=['tol_px','horizon_s','turn']
    scores=data.groupby(keys+['model','episode'])[metrics].mean()
    scores.to_csv(out/'episodes.csv')
    means=scores.groupby(level=keys+['model']).mean().reset_index()
    means.to_csv(out/'means.csv',index=False)
    rng=np.random.default_rng(42)
    rows=[]
    for key,g in scores.groupby(level=keys):
        ref=g.xs('predicted',level='model')
        for mode in ('fix_xy','fix_yaw','fix_both'):
            diff=g.xs(mode,level='model')-ref
            if not np.isfinite(diff.to_numpy()).all(): raise ValueError('Unmatched scores')
            x=diff.f1.to_numpy()
            lo,hi=np.quantile(rng.choice(x,(10000,len(x))).mean(1),[.025,.975]) if len(x)>1 else (np.nan,np.nan)
            rows.append(dict(zip(keys,key),model=mode,episodes=len(x),wins=int((x>0).sum()),
                f1_gain=x.mean(),low=lo,high=hi,precision_gain=diff.precision.mean(),
                coverage_gain=diff.coverage.mean(),chamfer_reduction_px=-diff.chamfer.mean(),
                gap95_reduction_px=-diff.gap95.mean(),**{c+'_recovered_pp':-diff[c].mean()
                for c in ('current','history_only','unmatched')}))
    paired=pd.DataFrame(rows)
    paired.to_csv(out/'paired.csv',index=False)
    print('Diagnostic only | primary fix_both vs predicted, 1 s F1@24, all turns')
    print(means.query("tol_px==24 and turn=='all'").round(5).to_string(index=False))
    print('Positive = improvement. Recovered pp = net fewer misses per 100 reference points.')
    print(paired.query("tol_px==24 and horizon_s==1").round(5).to_string(index=False))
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
    print('V29C | frozen validation only',flush=True)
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
    out=Path('v29c_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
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
        for (i,k,tol),value in geometry(row,read,meta,source,d):
            labels[len(ds.episodes)-1,i,k,tol]=value
        xy=data.gt_x_m.to_numpy(float)+1j*data.gt_y_m.to_numpy(float)
        yaw=np.deg2rad(data.gt_yaw_deg.to_numpy(float))
        d['pose_inputs']=(variants(poses[keep],xy,yaw,past[keep,-1],future[keep]),cam,trajectory,keep,np.asarray(older))
        ds.rows.extend((len(ds.episodes)-1,i) for i in keep)
    pd.DataFrame(manifest).to_csv(out/'manifest.csv',index=False)
    val=sets['validation']
    print(len(val),'eligible windows',flush=True)
    if not len(val): raise ValueError('No eligible validation windows')
    loader=DataLoader(val,batch_size=args.batch_size,shuffle=False,num_workers=0)
    rows=[]; global_rows=[]
    head=Dual().to(device)
    head.variant=args.head
    for mode in ('predicted','fix_xy','fix_yaw','fix_both'):
        print('Preparing',mode,args.head,flush=True)
        for d in val.episodes:
            if 'pose_inputs' not in d: continue
            choices,cam,trajectory,keep,older=d['pose_inputs']
            poses=choices[mode]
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
                pred=(z[:,:,0]>0).cpu().numpy()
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
                        p=audit.points(pred[b,k])
                        errors=cKDTree(p).query(ref)[0]
                        extra=cKDTree(ref).query(p)[0]
                        for tol in (12,24):
                            lab,turn,frame=labels[e,i,k,tol]
                            if frame!=j: raise ValueError('Frame mismatch')
                            rec=(errors<=tol).mean()
                            prec=(extra<=tol).mean() if len(p) else 0.
                            f1=2*prec*rec/max(prec+rec,1e-12)
                            info=dict(model=mode,episode=d['name'],window=i,horizon_s=h,
                                      frame=int(j),turn=turn,tol_px=tol)
                            global_rows.append(dict(**info,coverage=rec,precision=prec,
                                chamfer=(errors.mean()+extra.mean())*.5 if len(p) else np.hypot(1920,1080),
                                gap95=np.quantile(errors,.95) if len(p) else np.hypot(1920,1080),
                                f1=f1,drift=abs(f1-previous[f'f1_{tol}'])))
                            rows.extend(dict(**info,**r) for r in breakdown(lab,errors,tol))
                if step%40==0 or step==len(loader): print(mode,step,'/',len(loader),flush=True)
        if seen!=set(old.index): raise ValueError('V28 window set differs')
    report(pd.DataFrame(global_rows),pd.DataFrame(rows),out)

if __name__=='__main__': main()
