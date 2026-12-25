"""V60A: learned ego-motion residuals for frozen Dreams Within Dreams.

Train one regularized residual regressor per horizon, on native TRAIN
telemetry only. Correct the retrieval frame, not the frozen neural decoder
or compressed packet. Compare matched V56A and V59B Fourier-residual memory
under the old/new pose estimate, plus a future-pose ORACLE diagnostic.
Logged future PWM and sampling intervals are supplied plans; simulator
pose through the anchor and semantic depth are privileged observations.
Development X only. No autonomous rollout, no held-out test access.
"""
import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import dwd_v56a as b
import dwd_v58b as persistent
import dwd_v59b as codec

v, w = b.a.v, b.w
HORIZONS = tuple(float(h) for h in v.H)
RIDGE = .10
MAX_XY_M = .50
MAX_YAW_RAD = .50
BUDGET = 1024
LAGS = (.3, .8, 1.8, 3.8)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


def base_plan(t, cmd, a, j, h, cal):
    return v.plan(cmd[a:j], np.diff(t[a:j+1]), cal, h)


def motion_input(past_t, past_pos, past_yaw, past_cmd, future_dt, planned_cmd, h, cal):
    """Explicit causal interface: the actual future pose cannot be passed here."""
    past_t = np.asarray(past_t)
    dt = np.asarray(future_dt)
    pc = np.asarray(planned_cmd)
    move, angle, u = v.plan(pc, dt, cal, h)
    last = len(past_t)-1
    f = [*u, angle, dt.sum(), pc[0,0], pc[0,1], pc[-1,0], pc[-1,1],
         *pc.std(0), *np.abs(pc).mean(0), *past_cmd[-1]]
    # Recent observed motion and the difference from calibrated motion.
    # Every pose accessed is at or before the anchor.
    for lag in LAGS:
        q = int(np.abs(past_t-(past_t[-1]-lag)).argmin())
        elapsed = max(float(past_t[-1]-past_t[q]), 1e-6)
        actual = (past_pos[-1]-past_pos[q])*np.exp(-1j*past_yaw[q])
        actual_yaw = float(past_yaw[-1]-past_yaw[q])
        m, r, _ = v.plan(past_cmd[q:last], np.diff(past_t[q:]), cal, elapsed)
        f.extend([actual.real/elapsed, actual.imag/elapsed, actual_yaw/elapsed,
                  (actual.real-m.real)/elapsed, (actual.imag-m.imag)/elapsed,
                  float(wrap(actual_yaw-r))/elapsed,
                  *(past_cmd[q:last].mean(0) if q < last else (0.,0.))])
    x = np.asarray(f, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite motion features')
    return x, move, angle, u


def get_input(t,pos,yaw,cmd,a,j,h,cal):
    return motion_input(t[:a+1],pos[:a+1],yaw[:a+1],cmd[:a+1],
                        np.diff(t[a:j+1]),cmd[a:j],h,cal)


def target_pose(pos,yaw,a,j,move,angle):
    """Training target or evaluation-only actual pose, in anchor body frame."""
    real = (pos[j]-pos[a])*np.exp(-1j*yaw[a])
    theta = float(yaw[j]-yaw[a])
    return np.array([real.real-move.real,real.imag-move.imag,wrap(theta-angle)])


def train_keys(t):
    # Same history length, nominal stride and target tolerance as V51.
    # Only telemetry is needed to supervise ego motion.
    last = -np.inf
    for a, now in enumerate(t):
        if now < t[0]+3.8-1e-6 or now < last+.5-1e-6:
            continue
        wanted=now-np.array([3.8,1.8,.8,.3,0])
        ids=np.abs(t[:a+1,None]-wanted).argmin(0)
        if np.max(abs(t[ids]-wanted))>.15 or np.any(np.diff(ids)<=0):
            continue
        last=now
        for h in HORIZONS:
            j=int(abs(t-now-h).argmin())
            if j>a and abs(t[j]-now-h)<=.11:
                yield a,j,h


def fit_ridge(samples):
    # Equal total weight per episode; training-only feature normalization.
    ep, x, y = zip(*samples)
    x, y = np.stack(x), np.stack(y)
    _, ids, counts = np.unique(ep, return_inverse=True, return_counts=True)
    weight=1./counts[ids]
    weight/=weight.sum()
    mean=np.sum(x*weight[:,None],axis=0)
    std=np.sqrt(np.sum((x-mean)**2*weight[:,None],axis=0))
    std=np.where(std>1e-5,std,1.)
    z=np.c_[np.ones(len(x)), (x-mean)/std]
    penalty=np.eye(z.shape[1])*RIDGE
    penalty[0,0]=0.
    coef=np.linalg.solve(z.T@(z*weight[:,None])+penalty,z.T@(y*weight[:,None]))
    return mean,std,coef


def predict(model,x):
    mean,std,coef=model
    # Limit extrapolation using training-scale normalization; cap correction.
    q=np.r_[1.,np.clip((x-mean)/std,-5.,5.)]@coef
    xy=float(np.linalg.norm(q[:2]))
    if xy>MAX_XY_M:
        q[:2]*=MAX_XY_M/xy
    q[2]=np.clip(q[2],-MAX_YAW_RAD,MAX_YAW_RAD)
    return q


def fit_motion(train,cal,out):
    groups={h:[] for h in HORIZONS}
    lineage=[]
    for r in train.itertuples(index=False):
        print('Motion train',r.episode,flush=True)
        _,t,pos,yaw,cmd=v.telemetry(r)
        for a,j,h in train_keys(t):
            f,m,theta,_=get_input(t,pos,yaw,cmd,a,j,h,cal)
            groups[h].append((r.sha256,f,target_pose(pos,yaw,a,j,m,theta)))
            lineage.append(dict(episode=r.sha256,anchor=a,target=j,horizon=h))
    models={}
    for h, samples in groups.items():
        if not samples:raise ValueError(f'No training pose windows at {h}s')
        models[h]=fit_ridge(samples)
        print(f'{h:g}s pose training windows {len(samples)} | episodes {len(set(s[0] for s in samples))}',flush=True)
    pd.DataFrame(lineage).to_csv(out/'motion_train_windows.csv',index=False)
    np.savez_compressed(out/'motion_residual.npz',horizons=np.array(HORIZONS),
                        means=np.stack([models[h][0] for h in HORIZONS]),
                        stds=np.stack([models[h][1] for h in HORIZONS]),
                        coefficients=np.stack([models[h][2] for h in HORIZONS]))
    return models


def self_test():
    t=np.arange(100)*.1
    cmd=np.tile([.6,.15],(len(t),1))
    pos=.12*t+1j*.02*t**2
    yaw=.1*t
    cal=np.zeros((6,2));cal[0,0]=.2;cal[1,1]=.3
    a,j,h=40,60,2.
    f,m,r,u=get_input(t,pos,yaw,cmd,a,j,h,cal)
    m0,r0,u0=base_plan(t,cmd,a,j,h,cal)
    assert m==m0 and r==r0 and np.array_equal(u,u0)
    p2=pos.copy();y2=yaw.copy();p2[a+1:]+=1000+33j;y2[a+1:]+=2.
    f2,*_=get_input(t,p2,y2,cmd,a,j,h,cal)
    assert np.array_equal(f,f2),'Future pose leakage'
    assert any(not np.array_equal(x,x2) for x,x2 in [(target_pose(pos,yaw,a,j,m,r),target_pose(p2,y2,a,j,m,r))])
    examples=[(str(k//4),f+np.random.default_rng(k).normal(0,.01,len(f)),np.array([.03,-.02,.05])) for k in range(20)]
    model=fit_ridge(examples)
    assert np.allclose(predict(model,f),[.03,-.02,.05],atol=1e-7)
    q=target_pose(pos,yaw,a,j,m,r)
    ctr=pos[a]+(m+complex(*q[:2]))*np.exp(1j*yaw[a])
    assert abs(ctr-pos[j])<1e-9 and abs(wrap(yaw[a]+r+q[2]-yaw[j]))<1e-9
    assert list(train_keys(t))
    print('Motion feature, ridge, future-pose separation and frame tests passed',flush=True)


def report(rows,poses,out):
    windows=pd.DataFrame(rows)
    windows.to_csv(out/'windows.csv',index=False)
    ep=b.summarize(windows)
    ep.to_csv(out/'seed_episodes.csv',index=False)
    avg=ep.groupby(['episode','horizon','task','region','method'])[b.METRICS].mean().reset_index()
    avg.to_csv(out/'episodes.csv',index=False)
    summary=avg.groupby(['horizon','task','region','method'])[b.METRICS].mean()
    summary.to_csv(out/'summary.csv')
    primary=summary.xs((2.,'perimeter','historical_only'),level=('horizon','task','region'))
    print('\n2s historical-only perimeter: fixed original support, equal episode means, averaged seeds')
    print(primary.round(4).to_string())
    print('\nFull-grid perimeter Dice by horizon')
    print(summary.xs(('perimeter','full'),level=('task','region')).dice.unstack('method').round(4).to_string())
    comparisons=[('learned_full','full'),('oracle_full','full'),
                 ('learned_projected','projected'),('oracle_projected','projected'),
                 ('learned_fourier_1024B','fourier_1024B')]
    pairs=[];rng=np.random.default_rng(6001)
    for (h,task,region),g in avg.groupby(['horizon','task','region']):
        for metric in b.METRICS:
            p=g.pivot(index='episode',columns='method',values=metric)
            for k,ref in comparisons:
                if k not in p or ref not in p:continue
                delta=(p[k]-p[ref]).dropna().to_numpy()*100;n=len(delta)
                if not n:continue
                lo,hi=np.percentile(delta[rng.integers(0,n,(5000,n))].mean(1),[2.5,97.5])
                pairs.append(dict(horizon=h,task=task,region=region,metric=metric,method=k,reference=ref,
                                  episodes=n,wins=int((delta>0).sum()),gain_pp=delta.mean(),low_pp=lo,high_pp=hi))
    paired=pd.DataFrame(pairs)
    paired.to_csv(out/'paired.csv',index=False)
    print('\nPrimary 2s learned_full vs full, historical-only Dice (other rows diagnostic)')
    print(paired[(paired.horizon==2)&(paired.region=='historical_only')&(paired.task=='perimeter')&(paired.metric=='dice')].round(4).to_string(index=False))
    p=pd.DataFrame(poses)
    p.to_csv(out/'pose_windows.csv',index=False)
    cols=['base_xy_cm','learned_xy_cm','base_yaw_deg','learned_yaw_deg']
    pe=p.groupby(['episode','horizon'])[cols].mean()
    pe.to_csv(out/'pose_episodes.csv')
    ps=pe.groupby('horizon').mean()
    ps.to_csv(out/'pose_summary.csv')
    print('\nPose errors (lower is better), equal episode means')
    print(ps.round(4).to_string())
    print('Oracle rows are diagnostic only; historical-support proxy is not proven occlusion.')


def load_run(run,smoke,device):
    cfg=json.loads((run/'args.json').read_text())
    if cfg.get('arch')!='v52' or cfg.get('smoke'):raise ValueError('Complete V56A V52 run required')
    df=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    parent=pd.read_csv(run.parent/'split.csv',dtype=str,keep_default_na=False)
    cols=['sha256','role','group','family','path','status']
    if (set(df.role)!={'train','val'} or set(df.status)!={'native_candidate'} or df.sha256.duplicated().any()
        or df.groupby('group').role.nunique().max()>1
        or not df[cols].sort_values('sha256').reset_index(drop=True).equals(parent[cols].sort_values('sha256').reset_index(drop=True))):
        raise ValueError('Native train/development split mismatch')
    train=df[df.role=='train'];val=df[df.role=='val']
    if set(val.family.str.lower())!={'x'} or set(train.family.str.lower())!={'bypass','doubles','tree'}:
        raise ValueError('Unrecognized training/development families')
    seeds=cfg['seeds']
    if set(seeds)!={56,57,58}:raise ValueError('Expected three V56A seeds')
    if smoke:seeds=seeds[:1];val=val.iloc[:1]
    motion=run.parent.parent/'motion.npy'
    paths=[run/f'seed_{s}'/'matched.pt' for s in seeds]
    protected=[motion,run/'split.csv',run.parent/'split.csv',run/'args.json']+paths+[run/f'seed_{s}'/'windows.csv' for s in seeds]
    hashes={str(p):sha(p) for p in protected}
    expected=None;refs={};nets={}
    for s,p in zip(seeds,paths):
        ref=pd.read_csv(run/f'seed_{s}'/'windows.csv')
        ref=ref[(ref.task=='perimeter')&(ref.method=='history')]
        refs[s]=ref.set_index(['episode','anchor','target','horizon','region'])
        if not refs[s].index.is_unique:raise ValueError('Duplicate frozen reference')
        keys=set(ref[ref.region=='full'][['episode','anchor','target','horizon']].itertuples(index=False,name=None))
        if expected is None:expected=keys
        elif expected!=keys:raise ValueError('Frozen seeds disagree on windows')
        net=b.models(s,'v52',device)['history']
        net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['history'],strict=True)
        net.eval();nets[s]=net
    if {k[0] for k in expected} != set(df.loc[df.role=='val','sha256']):raise ValueError('Reference episode mismatch')
    return train,val,seeds,nets,refs,expected,hashes,np.load(motion,allow_pickle=False)


def evaluate_episode(r,cal,models,nets,refs,expected,device,args,out):
    ep=Path(r.path)
    d,t,pos,yaw,cmd=v.telemetry(r)
    records={v.key(z['image']):z for z in v.load(ep/'world_model/index.json')['records']}
    clouds=w.depth(ep,d,t,records)
    data=b.cache_current(b.a.read(r,cal))
    if args.smoke:data=data[:10]
    if not data:raise ValueError('No development windows')
    b.audit_current(data[:2],device)
    data.sort(key=lambda item:item[4][1])
    packet=persistent.empty();cursor=0
    rows=[];poses=[];seen=set();usage=[];max_drift=0.;max_cells=0
    for start in range(0,len(data),args.batch_size):
        batch=data[start:start+args.batch_size]
        x,xc,u,y,hist,hc=b.batch_inputs(batch,device)
        valid=np.stack([z[2][2]>0 for z in batch]);masks=b.region_masks(x,valid)
        cache={k:[] for k in ('learned_full','oracle_full')}
        if not args.no_compact:cache.update({k:[] for k in ('fourier_1024B','learned_fourier_1024B')})
        for item in batch:
            sig,a,j,horizon=item[4]
            if item[4] in seen or item[4] not in expected:raise ValueError('Unexpected development window')
            seen.add(item[4])
            f,move,angle,plan=get_input(t,pos,yaw,cmd,a,j,horizon,cal)
            if not np.array_equal(item[1],plan):raise ValueError('Original action plan drift')
            q=predict(models[horizon],f)
            # Recompute using only the truncated observations, without future pose.
            center=pos[a]+move*np.exp(1j*yaw[a]);heading=yaw[a]+angle
            learned_center=pos[a]+(move+complex(*q[:2]))*np.exp(1j*yaw[a])
            learned_heading=heading+q[2]
            baseline=w.features(clouds,t,a,center,heading)
            if not np.array_equal(baseline,item[0]):raise ValueError('Original projection drift')
            cache['learned_full'].append(w.features(clouds,t,a,learned_center,learned_heading))
            # Oracle uses future pose only on a separately labelled diagnostic arm.
            cache['oracle_full'].append(w.features(clouds,t,a,pos[j],yaw[j]))
            residual=target_pose(pos,yaw,a,j,move,angle)
            poses.append(dict(episode=sig,anchor=a,target=j,horizon=horizon,
                              base_xy_cm=100*np.linalg.norm(residual[:2]),
                              learned_xy_cm=100*np.linalg.norm(residual[:2]-q[:2]),
                              base_yaw_deg=abs(np.rad2deg(residual[2])),
                              learned_yaw_deg=abs(np.rad2deg(wrap(residual[2]-q[2]))),
                              dx_m=q[0],dy_m=q[1],dyaw_deg=np.rad2deg(q[2])))
            if not args.no_compact:
                while cursor<a:
                    tic=time.perf_counter()
                    packet=codec.update(packet,clouds[cursor],float(t[cursor]),BUDGET,'fourier_residual')
                    if len(packet)>BUDGET:raise ValueError('Packet over budget')
                    usage.append(dict(episode=sig,frame=cursor,bytes=len(packet),update_ms=(time.perf_counter()-tic)*1000))
                    cursor+=1
                if cursor!=a:raise ValueError('Noncausal packet order')
                expanded=codec.expand(packet)
                cache['fourier_1024B'].append(persistent.retrieve(expanded,clouds[a],float(t[a]),center,heading))
                cache['learned_fourier_1024B'].append(persistent.retrieve(expanded,clouds[a],float(t[a]),learned_center,learned_heading))
        inputs={'full':x,**{k:torch.from_numpy(np.stack(q)).to(device) for k,q in cache.items()}}
        with torch.inference_mode():
            for seed,net in nets.items():
                for name,inp in inputs.items():
                    # Same action-plan tensor for every variant; isolates retrieval alignment.
                    logits=net(inp,u).cpu().numpy()
                    if not np.isfinite(logits).all():raise ValueError('Nonfinite forecast')
                    for i,item in enumerate(batch):
                        sig,a,j,hor=item[4]
                        truth,road=item[2][:2]>0
                        meta=dict(seed=seed,episode=sig,anchor=a,target=j,horizon=hor,method=name)
                        for region,mask in masks.items():
                            ct=b.counts(logits[i,0]>=0,truth,mask[i])
                            rows.append(dict(**meta,task='perimeter',region=region,**ct))
                            if name=='full':
                                old=refs[seed].loc[(sig,a,j,hor,region)]
                                if int(old.truth)!=ct['truth'] or int(old.valid_cells)!=ct['valid_cells']:
                                    raise ValueError('Target or fixed support changed')
                                max_cells=max(max_cells,abs(int(old.pred)-ct['pred']),abs(int(old.tp)-ct['tp']))
                                if np.isfinite(old.v55_window_dice) and np.isfinite(ct['v55_window_dice']):
                                    max_drift=max(max_drift,abs(old.v55_window_dice-ct['v55_window_dice']))
                        rows.append(dict(**meta,task='road',region='full',**b.counts(logits[i,1]>=0,road,valid[i])))
                # Projection-only controls: no neural decoder, same original masks.
                for k,name in [('full','projected'),('learned_full','learned_projected'),('oracle_full','oracle_projected')]:
                    grid=inputs[k][:,1].cpu().numpy()>0
                    for i,item in enumerate(batch):
                        sig,a,j,hor=item[4];truth=item[2][0]>0
                        for region,mask in masks.items():
                            rows.append(dict(seed=seed,episode=sig,anchor=a,target=j,horizon=hor,method=name,
                                             task='perimeter',region=region,**b.counts(grid[i],truth,mask[i])))
    return rows,poses,seen,usage,max_drift,max_cells


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--cpu',action='store_true')
    ap.add_argument('--no-compact',action='store_true')
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    self_test()
    if args.self_test:return
    if not args.run or args.batch_size<1:ap.error('--run and positive batch size required')
    device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    if device=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    run=args.run.resolve()
    train,val,seeds,nets,refs,expected,hashes,cal=load_run(run,args.smoke,device)
    out=run/('v60a_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    print('Device',device,'Output',out,'Seeds',seeds,flush=True)
    (out/'protocol.json').write_text(json.dumps(dict(args=vars(args),source_sha256=hashes,seeds=seeds,
        ridge=RIDGE,max_xy_m=MAX_XY_M,max_yaw_rad=MAX_YAW_RAD,history_lags_s=LAGS,
        training='native train telemetry only, equal episode weights, independent horizons',
        future_inputs='logged PWM and sample intervals; actual future pose only target or oracle',
        geometry='frozen V56A, original action vector, fixed original support',packet_budget=BUDGET,
        primary='2s historical-only perimeter Dice learned_full versus full',
        split='development X only',privileged_past_pose=True),default=str,indent=2))
    pd.concat([train,val]).to_csv(out/'split.csv',index=False)
    models=fit_motion(train,cal,out)
    rows=[];poses=[];usage=[];seen=set();drift=0.;cells=0
    for r in val.itertuples(index=False):
        print('Development',r.episode,flush=True)
        rr,pp,ss,uu,dd,cc=evaluate_episode(r,cal,models,nets,refs,expected,device,args,out)
        if seen&ss:raise ValueError('Duplicate windows')
        rows.extend(rr);poses.extend(pp);seen|=ss;usage.extend(uu);drift=max(drift,dd);cells=max(cells,cc)
    if not seen or (not args.smoke and seen!=expected):raise ValueError('Incomplete development reference coverage')
    if {p['episode'] for p in poses}&set(train.sha256):raise ValueError('Training/development overlap')
    if usage:pd.DataFrame(usage).to_csv(out/'packet_updates.csv',index=False)
    report(rows,poses,out)
    (out/'replay.json').write_text(json.dumps(dict(windows=len(seen),max_saved_window_dice_drift=drift,max_saved_count_drift=cells),indent=2))
    print('Replay',len(seen),'windows; max saved Dice drift',drift,'max count drift',cells)
    if drift>1e-7 or cells:print('WARNING: historical replay differs; compare same-run arms.')
    if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Protected input changed')
    print('Frozen checkpoints and split integrity passed. Development only; no test accessed. Saved',out)


if __name__=='__main__':
    main()
