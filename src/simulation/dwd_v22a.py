"""V22A: flat-plane versus simulator-derived depth. Validation geometry diagnostic only."""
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
            for motion,centers,rotation in [('commands',cp,cr),('recorded',cam,rot)]:
                errors=[]
                for z,vertical in [(zp,mh-plane),(zd,zd*(y-cy)/fy)]:
                    dest=(centers[anchor]-centers[j]+rotation[anchor]*ray*z)/rotation[j]
                    err=np.abs(project(dest,vertical)-truth)
                    errors.append(np.where(dest.real>.05,np.minimum(err,np.hypot(w,h)),np.hypot(w,h))[keep])
                a,b=errors
                rows.append(dict(episode=row.episode,window=i,horizon_s=float(warp.HORIZONS[k]),motion=motion,
                    points=len(a),plane_px=a.mean(),depth_px=b.mean(),gain_px=(a-b).mean(),
                    depth_difference_mm=1000*np.abs(zp-zd)[keep].mean(),source_error_px=source_error[keep].mean(),
                    plane_mm=plane*1000))
    return rows,'ok' if rows else 'no eligible points'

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
    out=Path('v22a_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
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
    ep=df.groupby(['motion','horizon_s','episode'])[['plane_px','depth_px','gain_px','depth_difference_mm','source_error_px']].mean().reset_index()
    ep.to_csv(out/'episodes.csv',index=False)
    summary=[]
    for (mode,h),g in ep.groupby(['motion','horizon_s']):
        x=g.gain_px.to_numpy()
        lo,hi=np.quantile(np.random.default_rng(42).choice(x,(10000,len(x))).mean(1),[.025,.975])
        summary.append(dict(motion=mode,horizon=h,episodes=len(g),plane_px=g.plane_px.mean(),
            depth_px=g.depth_px.mean(),gain_px=x.mean(),low=lo,high=hi,wins=int((x>0).sum()),
            depth_diff_mm=g.depth_difference_mm.mean(),source_error_px=g.source_error_px.mean()))
    result=pd.DataFrame(summary)
    result.to_csv(out/'summary.csv',index=False)
    print('Validation only | positive gain favors simulator-derived depth | recorded = pose diagnostic')
    print(result.round(5).to_string(index=False))
    print('Point reprojection only. Static hits, level camera, no occlusion check. Output',out.resolve())
if __name__=='__main__':
    main()
