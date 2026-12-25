"""Validation-only geometric overlap audit. Recorded poses including future are diagnostic only.
Flat static road, no occlusion model. Distances in future HD pixels.
"""
import argparse,json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import dwd_v19a as audit
import dwd_v17_future_warp as warp

def config(run):
    return json.loads((run/'config.json').read_text())
from scipy.spatial import cKDTree

def fractions(dist,tol):
    seen=np.zeros(len(dist[0]),bool)
    result={}
    for key,x in zip(['current','recent_extra','older_only','other_history'],dist):
        hit=x<=tol
        result[key]=100*np.mean(hit & ~seen)
        seen |= hit
    result['unmatched']=100*np.mean(~seen)
    return result

def episode(row,read,meta,source):
    d=audit.session(row.episode,read,row.telemetry_sha256)
    with np.load(source/row.telemetry_sha256/'data.npz',allow_pickle=False) as a:
        if not bool(a['enabled']): return [],'geometry disabled'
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
                rows.append(dict(episode=row.episode,window=i,anchor=anchor,target=j,
                    horizon_s=round(float(warp.HORIZONS[k]),1),tol_px=tol,net_yaw_deg=yaw,
                    turn='sharp' if yaw>=15 else 'other',points=len(ref),**fractions(distances,tol)))
    return rows,f'{eligible}/{len(past)} eligible, {skipped} empty targets, {sum(len(x)==0 for x in world)} empty source clouds'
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
    out=Path('v29a_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    rows=[]; log=[]
    for i,r in enumerate(val.itertuples(index=False),1):
        print(i,'/',len(val),Path(r.episode).name,flush=True)
        records,status=episode(r,readers[r.episode],meta,source)
        rows.extend(records)
        log.append(dict(episode=r.episode,status=status,rows=len(records)))
        print(status,flush=True)
    pd.DataFrame(log).to_csv(out/'audit.csv',index=False)
    if not rows: raise ValueError('No eligible windows. See '+str(out))
    df=pd.DataFrame(rows)
    df.to_csv(out/'windows.csv',index=False)
    cols=['current','recent_extra','older_only','other_history','unmatched']
    for label,keys in [('overall',['tol_px','horizon_s']),('turns',['tol_px','horizon_s','turn'])]:
        ep=df.groupby(keys+['episode'])[cols].mean()
        ep.to_csv(out/(label+'_episodes.csv'))
        tab=ep.groupby(level=keys).mean()
        tab['episodes']=ep.groupby(level=keys).size()
        tab['windows']=df.groupby(keys).size()
        tab.to_csv(out/(label+'.csv'))
        print(label,'| episode-mean percentages | sharp = absolute net yaw >=15 degrees')
        print(tab.round(3).to_string())
    print('Recorded-pose overlap diagnostic only. Output',out.resolve())

if __name__=='__main__': main()
