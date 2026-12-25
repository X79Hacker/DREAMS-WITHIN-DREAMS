"""Frozen paired evaluation of V15 and V16 on untouched recordings.

Usage:
  python dwd_v16_new_track_eval.py "C:\\world model5" ^
    --v15-run "C:\\Dreams-Within-Dreams\\v15_shape_20261214_200328_881036" ^
    --v16-run "C:\\Dreams-Within-Dreams\\v16_spatial_20261214_211657_585461"
"""
from pathlib import Path
from datetime import datetime
import argparse, hashlib, json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import dwd_v11_matched as matched
import dwd_v16_spatial as v16

v10, v11, v13 = v16.v10, v16.v11, v16.v13
exp = v16.exp

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('new_root',type=Path)
    ap.add_argument('--v15-run',type=Path,required=True)
    ap.add_argument('--v16-run',type=Path,required=True)
    ap.add_argument('--cache',type=Path,default=Path('dataset_cache/v16_external'))
    ap.add_argument('--batch-size',type=int,default=2)
    args=ap.parse_args()
    control_path=args.v15_run/'control.pt'
    model_path=args.v16_run/'spatial.pt'
    if not control_path.exists() or not model_path.exists():
        ap.error('Both run folders must contain control.pt and spatial.pt respectively')
    config=json.loads((args.v16_run/'config.json').read_text())
    v14=Path(config['v14'])
    meta=json.loads((v14/'run_metadata.json').read_text())
    device='cuda' if torch.cuda.is_available() else 'cpu'
    control=v13.PointHybrid().to(device).eval()
    control.load_state_dict(torch.load(control_path,map_location=device,weights_only=True))
    spatial=v16.Spatial(int(config['width']),not bool(config.get('no_align',False))).to(device).eval()
    spatial.load_state_dict(torch.load(model_path,map_location=device,weights_only=True))
    roots=matched.v10.discover([args.new_root])
    episodes=[];seen={}
    for name,read in roots:
        try:
            ep=v10.load_episode(name,read);ep['read']=read
            sig=exp.signature(ep)
            if sig in seen:
                print('Duplicate skipped:',Path(name).name,flush=True);continue
            seen[sig]=name
            episodes.append((name,read,sig))
            print('Loaded',len(episodes),Path(name).name,'frames',len(ep['data']),flush=True)
        except Exception as e:
            print('Skipped',name,str(e),flush=True)
    if not episodes: raise SystemExit('No usable episodes found in new root')
    output=Path('v16_new_track_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    output.mkdir()
    records=[]; enabled=0
    for ix,(name,read,sig) in enumerate(episodes,1):
        folder=args.cache/hashlib.sha256(sig.encode()).hexdigest()
        hit=(folder/'data.npz').exists() and (folder/'rgb.npy').exists()
        if not hit:
            if 'ep' not in locals() or exp.signature(ep)!=sig:
                ep=v10.load_episode(name,read);ep['read']=read
            # V14 calibration was fit on development training episodes only.
            trajectory,cameras,scenes,points=exp.build_inputs([ep],meta['calibration_forward'],
                                                               meta['calibration_turn'],'external')
            enabled+=int(scenes[name] is not None)
            v16.build(folder,name,read,meta,control,device,args.batch_size,None)
        else:
            with np.load(folder/'data.npz') as z: enabled+=int(z['enabled'])
        ds=v16.Windows();ds.add(folder,name)
        loader=DataLoader(ds,batch_size=args.batch_size,collate_fn=v16.collate)
        detail,summary=v16.evaluate(spatial,loader,device)
        # evaluate() reports control and V16 for the identical frozen inputs.
        for row in detail.to_dict('records'):
            row['episode']=name;records.append(row)
        print(f'Scored {ix}/{len(episodes)}: {Path(name).name}',flush=True)
    detail=pd.DataFrame(records)
    per=detail.groupby(['episode','horizon_s'],as_index=False).mean(numeric_only=True)
    rows=[]
    rng=np.random.default_rng(73)
    for h,g in per.groupby('horizon_s'):
        gains=g.gain.to_numpy(float);boot=rng.choice(gains,(10000,len(gains)),replace=True).mean(axis=1)
        rows.append(dict(horizon_s=h,episodes=len(g),v15_iou=g.control_iou.mean(),
          v16_iou=g.v16_iou.mean(),gain=gains.mean(),episodes_improved=int((gains>0).sum()),
          ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),
          v15_mae=g.control_mae.mean(),v16_mae=g.v16_mae.mean()))
    summary=pd.DataFrame(rows)
    macro=per.groupby('episode').gain.mean().to_numpy()
    boot=rng.choice(macro,(10000,len(macro)),replace=True).mean(axis=1)
    summary.to_csv(output/'by_horizon.csv',index=False);per.to_csv(output/'episodes.csv',index=False)
    (output/'protocol.json').write_text(json.dumps(dict(new_root=str(args.new_root.resolve()),
      episodes=len(episodes),geometry_enabled=enabled,calibration_source=str(v14.resolve()),
      model_selected_epoch=json.loads((args.v16_run/'best.json').read_text()).get('epoch'),
      v15_run=str(args.v15_run.resolve()),v16_run=str(args.v16_run.resolve()),
      note='Frozen paired external evaluation. No fitting or epoch selection on these episodes.',
      macro_gain=float(macro.mean()),macro_ci=[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))]),indent=2))
    print('\nFrozen V15 vs V16 on untouched episodes',flush=True)
    print(summary.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print(f'Macro paired gain {macro.mean():+.4f}; 95% episode-bootstrap CI [{np.quantile(boot,.025):+.4f}, {np.quantile(boot,.975):+.4f}]')
    print('Geometry enabled',enabled,'/',len(episodes),'Output',output.resolve())

if __name__=='__main__':main()
