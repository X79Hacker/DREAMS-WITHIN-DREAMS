"""Zero-shot V10/V11 comparison on an entirely new track.

The V10/V11 checkpoints stay frozen. Command calibration is fitted only from
the original V10 training episodes; new-track telemetry is used only to score
predictions, never for fitting or checkpoint selection. The new root may hold
episode ZIPs or extracted episode folders.

Example (Windows):
  python dwd_v11_new_track_eval.py "C:\\world model" "C:\\world model1" "C:\\world models" --new-root "C:\\world model2" --v10-run "C:\\Dreams-Within-Dreams\\v10_image_outline_20261212_211335" --v11-run "C:\\Dreams-Within-Dreams\\v11_geometry_image_hybrid_20261213_155415"
"""
from pathlib import Path
from datetime import datetime
import argparse, hashlib, json
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset, Subset
import dwd_v10b_image_outline as v10
import dwd_v11_geometry_image_hybrid as v11
import dwd_v11_episode_audit as audit


def load_new_track(root):
    episodes=[];seen=set()
    for n,(label,read) in enumerate(v10.discover([root]),1):
        print(f'New-track episode {n}: {label}',flush=True)
        try:
            ep=v10.load_episode(label,read);ep['read']=read
            values=ep['data'][['sim_time_s','gt_x_m','gt_y_m','gt_yaw_deg']].to_numpy(float)
            sig=hashlib.sha256(values.tobytes()).hexdigest()
            if sig in seen:
                print('  duplicate skipped',flush=True);continue
            seen.add(sig);episodes.append(ep)
            print('  loaded',len(ep['data']),'frames',flush=True)
        except Exception as exc:
            print('  skipped:',exc,flush=True)
    if not episodes:raise SystemExit('No compatible episodes found. Check that each ZIP/folder contains data.csv, commands.csv, images, and visometra/fourier.csv.')
    return episodes


def paired_bootstrap(values,seed=29,n_boot=10000):
    x=np.asarray(values,float)
    if len(x)<2:return [float(x.mean()),float(x.mean())]
    rng=np.random.default_rng(seed)
    means=rng.choice(x,size=(n_boot,len(x)),replace=True).mean(axis=1)
    return [float(np.quantile(means,.025)),float(np.quantile(means,.975))]


def track_camera(ep):
    """Accept any constant flat-plane height and return its scene calibration."""
    d=ep['data'];read=ep['read']
    try:
        side='depth/frames/'+Path(str(d.image.iloc[0])).name+'.json'
        with read(side) as f:cam=json.loads(f.read())['camera']
        if cam.get('width')!=1920 or cam.get('height')!=1080 or any(cam.get('D',[])) or any(cam.get('mount_yaw_pitch_roll_deg',[])):
            return None,'incompatible camera calibration'
        depth=v10.csv_read(read,'depth/image-samples.csv')
        if depth.empty:return None,'depth samples are empty'
        ys=depth.world_y_m.to_numpy(float);plane=float(np.median(ys))
        if not np.isfinite(ys).all() or np.ptp(ys)>.001:
            return None,'road is not a constant flat plane'
        camera=(cam['width'],cam['height'],cam['fx'],cam['fy'],cam['cx'],cam['cy'],
                *cam['mount_body_xyz_m'],plane)
        return camera,None
    except Exception as exc:return None,str(exc)


def project_history_to_plane(ep,past,future,trajectory,camera):
    """V11 geometry prior using the new episode's constant scene plane height."""
    if camera is None:return np.zeros((len(future),v10.MASK_H,v10.MASK_W),np.uint8)
    _,_,fx,fy,cx,cy,mf,ml,height,plane=camera
    h=height-plane;pos,angle=trajectory;rot=np.exp(1j*angle);priors=[]
    for j in future:
        raster=np.zeros((v10.MASK_H,v10.MASK_W),dtype=np.uint8)
        camera_future=pos[j]+(mf+1j*ml)*rot[j];invrot=np.conj(rot[j])
        for i in past:
            yy,xx=np.nonzero(ep['masks'][i])
            if not len(xx):continue
            u=(xx.astype(np.float64)+.5)*(1920/v10.MASK_W)
            v=(yy.astype(np.float64)+.5)*(1080/v10.MASK_H)
            valid=v>cy+1e-5;u=u[valid];v=v[valid]
            if not len(u):continue
            depth=fy*h/(v-cy);good=(depth>.05)&(depth<100.)
            u=u[good];depth=depth[good]
            if not len(u):continue
            body=mf+1j*ml+depth*(1-1j*(u-cx)/fx)
            world=pos[i]+rot[i]*body
            local=(world-camera_future)*invrot;front=local.real>.05;local=local[front]
            if not len(local):continue
            up=cx-fx*local.imag/local.real;vp=cy+fy*h/local.real
            mx=np.rint(up*v10.MASK_W/1920).astype(int);my=np.rint(vp*v10.MASK_H/1080).astype(int)
            ok=(mx>=0)&(mx<v10.MASK_W)&(my>=0)&(my<v10.MASK_H)&(vp>=0)&(vp<1080)
            raster[my[ok],mx[ok]]=255
        priors.append(np.asarray(Image.fromarray(raster).filter(ImageFilter.MaxFilter(3)),dtype=np.uint8))
    return np.stack(priors)


class PlaneCalibratedHybridWindows(Dataset):
    def __init__(self,base,episodes,trajectories,cameras):
        self.base=base;self.priors=[]
        for n,(ei,past,future,ha,fa) in enumerate(base.rows):
            if n%250==0:print(f'Geometry priors {n+1}/{len(base)}',flush=True)
            ep=episodes[ei];name=ep['name']
            self.priors.append(project_history_to_plane(ep,past,future,trajectories[name],cameras[name]))
        print(f'Geometry priors {len(base)}/{len(base)}',flush=True)
    def __len__(self):return len(self.base)
    def __getitem__(self,n):
        rgb,o,ha,fa,target=self.base[n]
        geom=torch.from_numpy(self.priors[n].copy()).float()[:,None]/255.
        return rgb,o,ha,fa,target,geom


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('training_roots',nargs='*',type=Path,default=[Path(r'C:\world model'),Path(r'C:\world model1'),Path(r'C:\world models')])
    ap.add_argument('--new-root',type=Path,required=True,help='Folder containing new-track ZIPs or extracted episode folders')
    ap.add_argument('--v10-run',type=Path,required=True)
    ap.add_argument('--v11-run',type=Path,required=True)
    ap.add_argument('--batch-size',type=int,default=8)
    args=ap.parse_args()

    split=json.loads((args.v10_run/'split.json').read_text(encoding='utf-8'))
    _,old_by_name=audit.load_split(args.training_roots,split)
    old_train=[old_by_name[n] for n in split['train']]
    forward,turn=v11.fit_command_calibration(old_train)
    print('Calibration fitted on original V10 training episodes only:',forward,turn,flush=True)

    new_eps=load_new_track(args.new_root)
    cameras={};trajectories={};coverage={}
    for ep in new_eps:
        cam,reason=track_camera(ep)
        cameras[ep['name']]=cam
        coverage[ep['name']]={'geometry_enabled':cam is not None,
            'plane_y_m':None if cam is None else float(cam[-1]),
            'reason':reason or 'validated level camera and constant plane'}
        if reason:print('Geometry prior disabled for',ep['name'],':',reason,flush=True)
        trajectories[ep['name']]=v11.estimated_trajectory(ep['data'],forward,turn)
    enabled_planes=sorted({round(float(c[-1]),6) for c in cameras.values() if c is not None})
    print(f'Geometry priors enabled: {sum(c is not None for c in cameras.values())}/{len(cameras)}; plane y values (m): {enabled_planes}',flush=True)

    all_ids=set(range(len(new_eps)))
    base=v10.WindowSet(new_eps,all_ids)
    if not len(base):raise SystemExit('New episodes loaded, but no eligible forecast windows were formed.')
    hybrid=PlaneCalibratedHybridWindows(base,new_eps,trajectories,cameras)
    ids_by_name={ep['name']:[i for i,row in enumerate(base.rows) if new_eps[row[0]]['name']==ep['name']]
        for ep in new_eps}
    device='cuda' if torch.cuda.is_available() else 'cpu';print('Device',device,flush=True)
    model10=v10.ImageOutlineNet(False).to(device)
    model10.load_state_dict(torch.load(args.v10_run/'concat_model.pt',map_location=device,weights_only=True));model10.eval()
    model11=v11.HybridNet().to(device)
    model11.load_state_dict(torch.load(args.v11_run/'hybrid_model.pt',map_location=device,weights_only=True));model11.eval()

    records=[];scored=[]
    for ei,ep in enumerate(new_eps,1):
        name=ep['name'];subset=ids_by_name[name]
        if not subset:
            print('No forecast windows, skipped:',name,flush=True);continue
        dl10=DataLoader(Subset(base,subset),batch_size=args.batch_size,shuffle=False,num_workers=0)
        dl11=DataLoader(Subset(hybrid,subset),batch_size=args.batch_size,shuffle=False,num_workers=0)
        m10=audit.per_window_ious(model10,dl10,device,False).groupby('horizon_s').iou.mean()
        m11=audit.per_window_ious(model11,dl11,device,True).groupby('horizon_s').iou.mean()
        scored.append(name)
        for horizon in v10.HORIZONS:
            h=float(horizon);a=float(m10.loc[h]);b=float(m11.loc[h])
            records.append({'episode':name,'horizon_s':h,'v10_iou':a,'v11_iou':b,'gain':b-a,
                'geometry_enabled':coverage[name]['geometry_enabled']})
        print(f'Scored {ei}/{len(new_eps)}: {Path(name).name}',flush=True)
    if not records:raise SystemExit('No new-track windows could be scored.')
    detail=pd.DataFrame(records);summary=[]
    for h,g in detail.groupby('horizon_s'):
        gains=g.gain.to_numpy(float);ci=paired_bootstrap(gains,int(float(h)*1000)+29)
        summary.append({'horizon_s':float(h),'episodes':len(g),'v10_episode_mean_iou':float(g.v10_iou.mean()),
            'v11_episode_mean_iou':float(g.v11_iou.mean()),'mean_paired_gain':float(gains.mean()),
            'episodes_improved':int((gains>0).sum()),'bootstrap_95ci_low':ci[0],'bootstrap_95ci_high':ci[1]})
    episode_macro=detail.groupby('episode').gain.mean();macro_ci=paired_bootstrap(episode_macro.to_numpy(),101)
    out=Path.cwd()/('v11_new_track_eval_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir()
    detail.to_csv(out/'new_track_episode_metrics.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'summary_by_horizon.csv',index=False)
    results={'new_root':str(args.new_root),'v10_run':str(args.v10_run),'v11_run':str(args.v11_run),
        'episodes_loaded':len(new_eps),'episodes_scored':len(scored),'device':device,
        'macro_mean_paired_gain':float(episode_macro.mean()),'macro_gain_bootstrap_95ci':macro_ci,
        'by_horizon':summary,'geometry_coverage':coverage,
        'protocol':'Frozen V10/V11 checkpoints. Motion calibration used only original V10 training episodes. A single constant plane height per new episode was read from depth/image-samples.csv as scene-level geometric calibration; per-frame depth points, poses, and future outlines were not model inputs.',
        'scope_note':'This is plane-calibrated transfer to one new track, not calibration-free transfer across independent track topologies. Episodes are repeated runs on that track.'}
    (out/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print('\nZero-shot new-track comparison')
    print(pd.DataFrame(summary).to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print(f'Macro gain: {episode_macro.mean():+.4f}; episode-bootstrap 95% CI [{macro_ci[0]:+.4f}, {macro_ci[1]:+.4f}]')
    print('Output',out.resolve())


if __name__=='__main__':main()
