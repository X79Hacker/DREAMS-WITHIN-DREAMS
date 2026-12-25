"""V22B validation-only motion audit. Positive shifts use later commands for diagnosis only.
Recorded pose substitutions are oracle diagnostics. No checkpoint fitting or edits."""
import argparse,json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import dwd_v19a as audit
import dwd_v17_future_warp as warp

def config(run):
    return json.loads((run/'config.json').read_text())

def episode(row,read,meta,source):
    d=audit.session(row.episode,read,row.telemetry_sha256)
    with np.load(source/row.telemetry_sha256/'data.npz',allow_pickle=False) as a:
        if not bool(a['enabled']): return [],'geometry disabled'
        anchors=a['past'][:,-1]
        future=a['future']
    w,h,fx,fy,cx,cy,mf,ml,mh,plane=warp.camera(read)
    with read('depth/image-samples.csv') as f:
        s=pd.read_csv(f,encoding='utf-8-sig',usecols=['image','world_x_m','world_y_m','world_z_m','image_x_continuous_px','image_y_continuous_px'])
    ids=pd.Index(d.image.astype(str)).get_indexer(s.image.astype(str))
    u=s.image_x_continuous_px.to_numpy(float)
    v=s.image_y_continuous_px.to_numpy(float)
    world=s.world_x_m.to_numpy(float)-1j*s.world_z_m.to_numpy(float)
    height=mh-s.world_y_m.to_numpy(float)
    rot=np.exp(1j*np.deg2rad(d.gt_yaw_deg.to_numpy(float)))
    offset=complex(mf,ml)
    cam=d.gt_x_m.to_numpy(float)+1j*d.gt_y_m.to_numpy(float)+offset*rot
    pos,ang=warp.v16.v11.estimated_trajectory(d,meta['calibration_forward'],meta['calibration_turn'])
    cr=np.exp(1j*ang)
    cp=pos+offset*cr
    times=d.sim_time_s.to_numpy(float)
    if not np.isfinite(times).all() or np.any(np.diff(times)<0):
        raise ValueError('Invalid timeline '+row.episode)
    body=cam-offset*rot
    models={0:(pos,cr)}
    for shift in (-2,-1,1,2):
        shifted=d.copy()
        indices=np.clip(np.arange(len(d))+shift,0,len(d)-1)
        for col in ('u_left','u_right'):
            shifted[col]=d[col].to_numpy()[indices]
        p,b=warp.v16.v11.estimated_trajectory(shifted,meta['calibration_forward'],meta['calibration_turn'])
        models[shift]=(p,np.exp(1j*b))
    def project(x,y):
        z=np.maximum(x.real,.05)
        return cx-fx*x.imag/z+1j*(cy+fy*y/z)
    rows=[]
    groups=s.groupby(ids).indices
    for i,anchor in enumerate(anchors):
        ix=groups.get(anchor)
        if ix is None: continue
        hit=world[ix]
        local=(hit-cam[anchor])/rot[anchor]
        x,y=u[ix],v[ix]
        good=(np.isfinite(local)&np.isfinite(height[ix])&(x>=0)&(x<w)&(y>cy)&(y<h)&
              (local.real>.05)&(local.real<100)&(height[ix]>0))
        if not good.any(): continue
        hit,local,x,y,dy=[a[good] for a in (hit,local,x,y,height[ix])]
        ray=1-1j*(x-cx)/fx
        zp=fy*(mh-plane)/(y-cy)
        zd=local.real
        source_error=np.abs(project(local,dy)-(x+1j*y))
        for k,j in enumerate(future[i]):
            actual=(hit-cam[j])/rot[j]
            truth=project(actual,dy)
            keep=((actual.real>.05)&(actual.real<100)&(truth.real>=0)&(truth.real<w)&
                  (truth.imag>=0)&(truth.imag<h)&(zp>.05)&(zp<100))
            if not keep.any(): continue
            observed=(body[j]-body[anchor])/rot[anchor]
            yaw=rot[j]/rot[anchor]
            def error(move,heading):
                dest=(offset+ray[keep]*zp[keep]-move)/heading-offset
                distance=np.abs(project(dest,mh-plane)-truth[keep])
                return np.where(dest.real>.05,np.minimum(distance,np.hypot(w,h)),np.hypot(w,h))
            common=anchor>=2 and j+1<len(d)
            for shift,(positions,angles) in models.items():
                if shift and not common: continue
                move=(positions[j]-positions[anchor])/angles[anchor]
                heading=angles[j]/angles[anchor]
                delta=move-observed
                yaw_error=np.rad2deg(np.angle(heading/yaw))
                raw=error(move,heading)
                rows.append(dict(episode=row.episode,window=i,anchor=int(anchor),future=int(j),
                    horizon=float(warp.HORIZONS[k]),actual_s=times[j]-times[anchor],
                    shift=shift,matched=common,offset_ms=1000*(times[anchor+shift]-times[anchor]),
                    points=len(raw),xy_cm=100*abs(delta),forward_bias_cm=100*delta.real,
                    lateral_bias_cm=100*delta.imag,forward_mae_cm=100*abs(delta.real),
                    lateral_mae_cm=100*abs(delta.imag),yaw_mae_deg=abs(yaw_error),
                    yaw_bias_deg=yaw_error,turn_deg=abs(np.rad2deg(np.angle(yaw))),
                    command_px=raw.mean(),median_point_px=np.median(raw),
                    capped_fraction=np.mean(raw>=np.hypot(w,h)),
                    fix_xy_px=error(observed,heading).mean(),fix_yaw_px=error(move,yaw).mean(),
                    fix_both_px=error(observed,yaw).mean(),source_px=source_error[keep].mean()))
    return rows,'ok' if rows else 'no eligible points'

def report(df,out):
    if not np.isfinite(df.select_dtypes(include='number')).all().all():
        raise ValueError('Nonfinite audit values. Inspect windows.csv')
    base=df[df['shift']==0].copy()
    for axis in ('xy','yaw'):
        base[axis+'_gain_px']=base.command_px-base['fix_'+axis+'_px']
    cols=['actual_s','xy_cm','forward_bias_cm','lateral_bias_cm','forward_mae_cm','lateral_mae_cm',
          'yaw_mae_deg','yaw_bias_deg','command_px','fix_xy_px','fix_yaw_px','fix_both_px',
          'xy_gain_px','yaw_gain_px','median_point_px','capped_fraction','source_px']
    ep=base.groupby(['horizon','episode'])[cols].mean().reset_index()
    ep.to_csv(out/'episodes.csv',index=False)
    summary=ep.groupby('horizon')[cols].mean()
    summary['episodes']=ep.groupby('horizon').size()
    summary['windows']=base.groupby('horizon').size()
    summary.to_csv(out/'summary.csv')
    print('Pose audit | body translation in cm, yaw in degrees, reprojection in pixels')
    print(summary[['episodes','windows','actual_s','xy_cm','yaw_mae_deg','command_px','fix_xy_px',
        'fix_yaw_px','fix_both_px','xy_gain_px','yaw_gain_px']].round(5).to_string())
    expected=np.array([25.95187,57.19309,110.43949])
    reproduced=(len(summary)==3 and (summary.episodes==22).all() and
                np.allclose(summary.command_px.to_numpy(),expected,atol=.0001,rtol=0))
    print('V22A reported means reproduced:',bool(reproduced))
    if not reproduced: print('Check split, coverage and original V22A settings before comparing.')
    base.nlargest(50,'command_px').to_csv(out/'worst_windows.csv',index=False)
    paired=df[df.matched]
    if paired.empty:
        print('No common timing windows'); return
    if not paired.groupby(['episode','window','horizon'])['shift'].nunique().eq(5).all():
        raise ValueError('Unmatched timing comparison')
    metrics=['command_px','xy_cm','yaw_mae_deg','offset_ms']
    timing=paired.groupby(['horizon','shift','episode'])[metrics].mean()
    timing.to_csv(out/'timing_episodes.csv')
    results=[]
    for (h,shift),g in timing.groupby(level=[0,1]):
        g=g.droplevel([0,1])
        ref=timing.xs((h,0),level=(0,1))
        gain=(ref.command_px-g.command_px).to_numpy()
        lo,hi=np.quantile(np.random.default_rng(42).choice(gain,(10000,len(gain))).mean(1),[.025,.975])
        results.append(dict(horizon=h,shift=shift,episodes=len(g),**g.mean().to_dict(),
                            gain_px=gain.mean(),low=lo,high=hi,wins=int((gain>1e-8).sum())))
    table=pd.DataFrame(results)
    table.to_csv(out/'timing.csv',index=False)
    print('Matched timing audit | positive shift uses later commands | positive gain reduces error')
    print(table.round(4).to_string(index=False))
    print('Validation only. Pose substitutions are diagnostic. Timing shifts are exploratory.')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v19c-run',type=Path,default=Path('v19c_20261215_004034_473452'))
    args=ap.parse_args()
    v17=Path(config(args.v19c_run)['source_run'])
    c=config(Path(config(v17)['v16_run']))
    raw=(Path(c['v14'])/'run_metadata.json').read_bytes()
    meta=json.loads(raw)
    ctrl=(Path(c['v15_run'])/'control.pt').read_bytes()
    if warp.digest(ctrl)!=c['control_sha256']: raise ValueError('Changed control checkpoint')
    source=Path(c['cache'])/warp.digest(ctrl+raw+b'v16a')[:16]
    split=pd.read_csv(v17/'episode_split.csv')
    if split.telemetry_sha256.duplicated().any(): raise ValueError('Duplicate signatures')
    val=split[split.split=='validation']
    readers=dict(audit.V.discover([Path(r) for r in meta['training_roots']]))
    out=Path('v22b_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    rows=[]; log=[]
    for i,r in enumerate(val.itertuples(index=False),1):
        print(i,'/',len(val),Path(r.episode).name,flush=True)
        records,status=episode(r,readers[r.episode],meta,source)
        rows.extend(records)
        log.append(dict(episode=r.episode,status=status,rows=len(records)))
        pd.DataFrame(log).to_csv(out/'coverage.csv',index=False)
    if not rows: raise SystemExit('No eligible observations. See '+str(out))
    df=pd.DataFrame(rows)
    df.to_csv(out/'windows.csv',index=False)
    print('Output',out.resolve(),flush=True)
    report(df,out)

if __name__=='__main__':
    main()
