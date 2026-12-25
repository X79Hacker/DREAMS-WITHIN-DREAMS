"""Paired, frozen V11 versus V12 depth evaluation on new recorded layouts.

Calibration and checkpoints come from the original V10/V11/V12 runs. New
layout episodes are only scored. The episode's constant road-plane height is
used as geometric scene calibration, matching the previous V11 transfer audit.

Example (Windows CMD):
 python dwd_v12_new_track_eval.py "C:\\world model" "C:\\world model1" "C:\\world models" --new-root "C:\\world model2" --v10-run "C:\\Dreams-Within-Dreams\\v10_image_outline_20261212_211335" --v11-run "C:\\Dreams-Within-Dreams\\v11_geometry_image_hybrid_20261213_155415" --v12-run "C:\\Dreams-Within-Dreams\\v12_depth_20261214_105006"
"""
from pathlib import Path
from datetime import datetime
import argparse, json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import dwd_v10b_image_outline as v10
import dwd_v11_geometry_image_hybrid as v11
import dwd_v11_new_track_eval as audit
import dwd_v12_depth as v12


class NewDepthWindows(Dataset):
    def __init__(self, base, episodes, trajectories, scene_cameras, depth_maps):
        self.base=base; self.geom=[]; self.depth=[]
        for n,(ei,past,future,ha,fa) in enumerate(base.rows):
            if n%250==0: print(f'Paired geometry/depth inputs {n+1}/{len(base)}',flush=True)
            ep=episodes[ei]; name=ep['name']; scene=scene_cameras[name]
            self.geom.append(audit.project_history_to_plane(ep,past,future,trajectories[name],scene))
            self.depth.append(depth_maps[name][past])
    def __len__(self): return len(self.base)
    def __getitem__(self,n):
        rgb,o,ha,fa,target=self.base[n]
        geom=torch.from_numpy(self.geom[n].copy()).float()[:,None]/255.
        depth=torch.from_numpy(self.depth[n].copy()).float()
        return rgb,o,ha,fa,target,geom,depth


def bootstrap(x,seed,n=10000):
    x=np.asarray(x,float)
    if len(x)<2:return [float(x.mean()),float(x.mean())]
    rng=np.random.default_rng(seed)
    z=rng.choice(x,(n,len(x)),replace=True).mean(1)
    return [float(np.quantile(z,.025)),float(np.quantile(z,.975))]


@torch.no_grad()
def score_models(model11,model12,loader,device,episode):
    model11.eval();model12.eval();rows=[]
    for rgb,o,ha,fa,target,geom,depth in loader:
        rgb=rgb.to(device);o=o.to(device);ha=ha.to(device);fa=fa.to(device)
        target=target.to(device);geom=geom.to(device);depth=depth.to(device)
        p11=model11(rgb,o,ha,fa,geom).sigmoid()>.5
        p12=model12(rgb,o,ha,fa,geom,depth).sigmoid()>.5
        truth=target>.5
        for k,h in enumerate(v10.HORIZONS):
            inter11=(p11[:,k]&truth[:,k]).sum((1,2,3)).float()
            union11=(p11[:,k]|truth[:,k]).sum((1,2,3)).float()
            inter12=(p12[:,k]&truth[:,k]).sum((1,2,3)).float()
            union12=(p12[:,k]|truth[:,k]).sum((1,2,3)).float()
            mae11=(p11[:,k].float()-truth[:,k].float()).abs().mean((1,2,3))
            mae12=(p12[:,k].float()-truth[:,k].float()).abs().mean((1,2,3))
            for j in range(len(rgb)):
                rows.append({'episode':episode,'horizon_s':float(h),
                    'v11_iou':float((inter11[j]+1)/(union11[j]+1)),
                    'v12_iou':float((inter12[j]+1)/(union12[j]+1)),
                    'gain':float((inter12[j]+1)/(union12[j]+1)-(inter11[j]+1)/(union11[j]+1)),
                    'v11_pixel_mae':float(mae11[j]),'v12_pixel_mae':float(mae12[j])})
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('training_roots',nargs='*',type=Path,default=[Path(r'C:\world model'),Path(r'C:\world model1'),Path(r'C:\world models')])
    ap.add_argument('--new-root',type=Path,required=True)
    ap.add_argument('--v10-run',type=Path,required=True)
    ap.add_argument('--v11-run',type=Path,required=True)
    ap.add_argument('--v12-run',type=Path,required=True)
    ap.add_argument('--batch-size',type=int,default=8)
    args=ap.parse_args()
    split=json.loads((args.v10_run/'split.json').read_text(encoding='utf-8'))
    _,old_by_name=audit.audit.load_split(args.training_roots,split)
    forward,turn=v11.fit_command_calibration([old_by_name[n] for n in split['train']])
    print('Command calibration uses original V10 train episodes only:',forward,turn,flush=True)
    episodes=audit.load_new_track(args.new_root)
    scene_cameras={}; depth_cameras={}; trajectories={}; depth_maps={};meta={}
    for ep in episodes:
        name=ep['name']; scene,reason=audit.track_camera(ep)
        scene_cameras[name]=scene
        depth_cameras[name]=v12.read_camera(ep)
        trajectories[name]=v11.estimated_trajectory(ep['data'],forward,turn)
        depth_maps[name]=v12.depth_maps_for_episode(ep,trajectories[name],depth_cameras[name])
        meta[name]={'geometry_enabled':scene is not None,'plane_y_m':None if scene is None else float(scene[-1]),
                    'depth_valid_fraction':float(depth_maps[name][:,1].mean()),'reason':reason}
        print(f"Prepared {Path(name).name}; plane={meta[name]['plane_y_m']}; depth valid={meta[name]['depth_valid_fraction']:.5f}",flush=True)
    base=v10.WindowSet(episodes,set(range(len(episodes))))
    if not len(base):raise SystemExit('No eligible forecast windows on the new layouts.')
    ds=NewDepthWindows(base,episodes,trajectories,scene_cameras,depth_maps)
    device='cuda' if torch.cuda.is_available() else 'cpu';print('Device',device,flush=True)
    model11=v11.HybridNet().to(device)
    model11.load_state_dict(torch.load(args.v11_run/'hybrid_model.pt',map_location=device,weights_only=True));model11.eval()
    model12=v12.DepthHybridNet().to(device)
    model12.load_state_dict(torch.load(args.v12_run/'depth_model.pt',map_location=device,weights_only=True));model12.eval()
    records=[]
    for ei,ep in enumerate(episodes):
        ids=[i for i,row in enumerate(base.rows) if row[0]==ei]
        if not ids:continue
        dl=DataLoader(Subset(ds,ids),batch_size=args.batch_size,shuffle=False,num_workers=0)
        records.extend(score_models(model11,model12,dl,device,ep['name']))
        print(f"Scored {ei+1}/{len(episodes)}: {Path(ep['name']).name}",flush=True)
    if not records:raise SystemExit('No windows were scored.')
    detail=pd.DataFrame(records)
    # First average windows within each episode. Bootstrap then treats episodes equally.
    per_episode=detail.groupby(['episode','horizon_s'],as_index=False)[['v11_iou','v12_iou','gain','v11_pixel_mae','v12_pixel_mae']].mean()
    summary=[]
    for h,g in per_episode.groupby('horizon_s'):
        ci=bootstrap(g.gain.to_numpy(),int(h*1000)+31)
        summary.append({'horizon_s':float(h),'episodes':len(g),'v11_episode_mean_iou':float(g.v11_iou.mean()),
            'v12_episode_mean_iou':float(g.v12_iou.mean()),'mean_paired_gain':float(g.gain.mean()),
            'episodes_improved':int((g.gain>0).sum()),'bootstrap_95ci_low':ci[0],'bootstrap_95ci_high':ci[1],
            'v11_pixel_mae':float(g.v11_pixel_mae.mean()),'v12_pixel_mae':float(g.v12_pixel_mae.mean())})
    macro=per_episode.groupby('episode').gain.mean(); macro_ci=bootstrap(macro.to_numpy(),91)
    out=Path.cwd()/('v12_new_track_eval_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir()
    detail.to_csv(out/'per_window.csv',index=False);per_episode.to_csv(out/'per_episode.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'summary_by_horizon.csv',index=False)
    result={'v10_run':str(args.v10_run),'v11_run':str(args.v11_run),'v12_run':str(args.v12_run),
        'new_root':str(args.new_root),'device':device,'episodes_loaded':len(episodes),
        'macro_paired_gain':float(macro.mean()),'macro_bootstrap_95ci':macro_ci,
        'by_horizon':summary,'episode_geometry_depth':meta,
        'protocol':'Frozen V11 and V12 checkpoints. Command calibration fitted only on original V10 training episodes. Each new episode supplies a constant plane height for the geometric prior and its recorded sparse depth samples. Episode-mean paired bootstrap.'}
    (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('\nFrozen V11 vs V12 on new layouts')
    print(pd.DataFrame(summary).to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print(f"Macro paired gain {macro.mean():+.4f}; episode bootstrap 95% CI [{macro_ci[0]:+.4f}, {macro_ci[1]:+.4f}]")
    print('Output',out.resolve())

if __name__=='__main__':main()
