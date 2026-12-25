"""Paired per-episode V10 vs V11 audit on the unchanged V10 test split.

Run beside dwd_v10b_image_outline.py and dwd_v11_geometry_image_hybrid.py:
  python dwd_v11_episode_audit.py "C:\\world model" "C:\\world model1" "C:\\world models" --v10-run "C:\\Dreams-Within-Dreams\\v10_image_outline_20261212_211335" --v11-run "C:\\Dreams-Within-Dreams\\v11_geometry_image_hybrid_20261213_155415"

Reports one IoU per episode and horizon, paired gains, win counts, and episode-
bootstrap confidence intervals. It never uses test labels for model selection.
"""
from pathlib import Path
from datetime import datetime
import argparse, hashlib, json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
import dwd_v10b_image_outline as v10
import dwd_v11_geometry_image_hybrid as v11


def load_split(roots,split):
    roles={r:set(split[r]) for r in ('train','validation','test')}
    wanted=set.union(*roles.values())
    loaded=[];by_name={};seen=set()
    for n,(label,read) in enumerate(v10.discover(roots),1):
        if label not in wanted: continue
        print(f'Load {n}: {label}',flush=True)
        ep=v10.load_episode(label,read);ep['read']=read
        values=ep['data'][['sim_time_s','gt_x_m','gt_y_m','gt_yaw_deg']].to_numpy(float)
        sig=hashlib.sha256(values.tobytes()).hexdigest()
        if sig in seen:
            print('  duplicate skipped',flush=True);continue
        seen.add(sig);loaded.append(ep);by_name[label]=ep
    missing=wanted-set(by_name)
    if missing: raise SystemExit('Could not reload split episodes: '+repr(sorted(missing)[:5]))
    return loaded,by_name


def camera_for(ep):
    d=ep['data'];read=ep['read']
    try:
        side='depth/frames/'+Path(str(d.image.iloc[0])).name+'.json'
        with read(side) as f: cam=json.loads(f.read())['camera']
        if cam.get('width')!=1920 or cam.get('height')!=1080 or any(cam.get('D',[])) or any(cam.get('mount_yaw_pitch_roll_deg',[])):
            return None,'incompatible camera calibration'
        depth=v10.csv_read(read,'depth/image-samples.csv')
        if depth.empty or abs(float(depth.world_y_m.median())-.003)>.0005 or np.ptp(depth.world_y_m.to_numpy(float))>.001:
            return None,'road plane is not configured 3 mm plane'
        return (cam['width'],cam['height'],cam['fx'],cam['fy'],cam['cx'],cam['cy'],*cam['mount_body_xyz_m']),None
    except Exception as exc:
        return None,str(exc)


@torch.no_grad()
def per_window_ious(model,loader,device,hybrid=False):
    """Return unweighted window-level IoUs for each requested horizon."""
    model.eval(); rows=[]
    for batch in loader:
        if hybrid:
            rgb,o,ha,fa,target,geom=batch
            logits=model(rgb.to(device),o.to(device),ha.to(device),fa.to(device),geom.to(device))
        else:
            rgb,o,ha,fa,target=batch
            logits=model(rgb.to(device),o.to(device),ha.to(device),fa.to(device))
        pred=logits.sigmoid()>.5;truth=target.to(device)>.5
        for k,h in enumerate(v10.HORIZONS):
            inter=(pred[:,k]&truth[:,k]).sum((1,2,3)).float()
            union=(pred[:,k]|truth[:,k]).sum((1,2,3)).float()
            vals=((inter+1)/(union+1)).detach().cpu().numpy()
            rows.extend((float(h),float(x)) for x in vals)
    return pd.DataFrame(rows,columns=['horizon_s','iou'])


def bootstrap_mean_ci(values,seed=17,n_boot=10000):
    values=np.asarray(values,dtype=float)
    if len(values)<2:return [float(np.mean(values)),float(np.mean(values))]
    rng=np.random.default_rng(seed)
    samples=rng.choice(values,size=(n_boot,len(values)),replace=True).mean(axis=1)
    return [float(np.quantile(samples,.025)),float(np.quantile(samples,.975))]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('roots',nargs='*',type=Path,default=[Path(r'C:\world model'),Path(r'C:\world model1'),Path(r'C:\world models')])
    ap.add_argument('--v10-run',type=Path,required=True)
    ap.add_argument('--v11-run',type=Path,required=True)
    ap.add_argument('--batch-size',type=int,default=8)
    args=ap.parse_args()
    split=json.loads((args.v10_run/'split.json').read_text(encoding='utf-8'))
    loaded,by_name=load_split(args.roots,split)
    train_eps=[by_name[n] for n in split['train']]
    forward,turn=v11.fit_command_calibration(train_eps)
    trajectories={};cameras={}
    coverage={}
    for name in split['test']:
        ep=by_name[name]
        cam,reason=camera_for(ep);cameras[name]=cam
        coverage[name]={'geometry_enabled':cam is not None,'reason':reason or 'validated camera and 3 mm plane'}
        trajectories[name]=v11.estimated_trajectory(ep['data'],forward,turn)
    index={e['name']:i for i,e in enumerate(loaded)}
    test_base=v10.WindowSet(loaded,{index[n] for n in split['test']})
    test_hybrid=v11.HybridWindows(test_base,loaded,trajectories,cameras,'test')
    ids_by_name={n:[i for i,row in enumerate(test_base.rows) if loaded[row[0]]['name']==n] for n in split['test']}
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print('Device',device,flush=True)
    v10_model=v10.ImageOutlineNet(False).to(device)
    v10_model.load_state_dict(torch.load(args.v10_run/'concat_model.pt',map_location=device,weights_only=True))
    v11_model=v11.HybridNet().to(device)
    v11_model.load_state_dict(torch.load(args.v11_run/'hybrid_model.pt',map_location=device,weights_only=True))
    records=[]
    for epno,name in enumerate(split['test'],1):
        subset=ids_by_name[name]
        dl10=DataLoader(Subset(test_base,subset),batch_size=args.batch_size,shuffle=False,num_workers=0)
        dl11=DataLoader(Subset(test_hybrid,subset),batch_size=args.batch_size,shuffle=False,num_workers=0)
        m10=per_window_ious(v10_model,dl10,device,False).groupby('horizon_s').iou.mean()
        m11=per_window_ious(v11_model,dl11,device,True).groupby('horizon_s').iou.mean()
        for h in v10.HORIZONS:
            h=float(h);a=float(m10.loc[h]);b=float(m11.loc[h])
            records.append({'episode':name,'horizon_s':h,'v10_iou':a,'v11_iou':b,'gain':b-a,
                            'geometry_enabled':coverage[name]['geometry_enabled']})
        print(f'Episode {epno}/{len(split["test"])}: {Path(name).name}',flush=True)
    detail=pd.DataFrame(records)
    summary=[]
    for h,g in detail.groupby('horizon_s'):
        gains=g.gain.to_numpy(float)
        summary.append({'horizon_s':float(h),'episodes':len(g),'v10_episode_mean_iou':float(g.v10_iou.mean()),
            'v11_episode_mean_iou':float(g.v11_iou.mean()),'mean_paired_gain':float(gains.mean()),
            'episodes_improved':int((gains>0).sum()),'bootstrap_95ci_low':bootstrap_mean_ci(gains,seed=int(h*1000)+17)[0],
            'bootstrap_95ci_high':bootstrap_mean_ci(gains,seed=int(h*1000)+17)[1]})
    macro=detail.groupby('episode').gain.mean()
    macro_ci=bootstrap_mean_ci(macro.to_numpy(),seed=101)
    out=Path.cwd()/('v11_episode_audit_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir()
    detail.to_csv(out/'episode_horizon_metrics.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'summary_by_horizon.csv',index=False)
    (out/'audit.json').write_text(json.dumps({'v10_run':str(args.v10_run),'v11_run':str(args.v11_run),
        'test_episode_count':len(split['test']),'macro_mean_paired_gain':float(macro.mean()),
        'macro_gain_bootstrap_95ci':[macro_ci[0],macro_ci[1]],'by_horizon':summary,
        'geometry_coverage':coverage,
        'interpretation_note':'Bootstrap resamples whole episodes, not overlapping forecast windows; this is a descriptive interval for this fixed test set.'},indent=2),encoding='utf-8')
    print('\nPer-horizon paired episode summary')
    print(pd.DataFrame(summary).to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print(f'Macro gain across episodes: {macro.mean():+.4f}; episode-bootstrap 95% CI [{macro_ci[0]:+.4f}, {macro_ci[1]:+.4f}]')
    print('Output',out.resolve())


if __name__=='__main__':main()
