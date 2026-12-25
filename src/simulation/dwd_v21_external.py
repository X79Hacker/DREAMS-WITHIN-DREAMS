"""Frozen V21 external comparison using the original V19C external cache."""
import dwd_v21 as v21
import argparse, hashlib, json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import dwd_v19a as audit
import dwd_v17_future_warp as warp
import dwd_v19c as v19


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('new_root',type=Path)
    ap.add_argument('--v21-run',type=Path,default=Path('v21_20261215_131828_243803'))
    ap.add_argument('--expected',type=int,default=20)
    ap.add_argument('--batch-size',type=int,default=2)
    ap.add_argument('--cache',type=Path,default=Path('dataset_cache/v19c_external'))
    a=ap.parse_args()
    if not a.new_root.is_dir() or a.batch_size<1: ap.error('Check data folder and batch size')
    config=json.loads((a.v21_run/'config.json').read_text())
    a.v19_run=Path(config['v19c_run'])
    checkpoint=a.v19_run/'last.pt'
    if not checkpoint.is_file():
        ap.error('V19C run must contain last.pt')
    settings=json.loads((a.v19_run/'config.json').read_text())
    if settings.get('primary')!='macro f1_24':
        ap.error('Unexpected V19C configuration')
    v17run=Path(settings['source_run'])
    cfg17=json.loads((v17run/'config.json').read_text())
    v16run=Path(cfg17['v16_run'])
    cfg16=json.loads((v16run/'config.json').read_text())
    meta_path=Path(cfg16['v14'])/'run_metadata.json'
    meta_bytes=meta_path.read_bytes()
    meta=json.loads(meta_bytes)
    ctrl_path=Path(cfg16['v15_run'])/'control.pt'
    ctrl_bytes=ctrl_path.read_bytes()
    if warp.digest(ctrl_bytes)!=cfg16['control_sha256']:
        raise ValueError('V15 control checkpoint changed')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    v16=warp.v16
    control=v16.v13.PointHybrid().to(device).eval()
    control.load_state_dict(torch.load(ctrl_path,map_location=device,weights_only=True))
    spatial=v16.Spatial(int(cfg16['width']),not bool(cfg16.get('no_align',False))).to(device).eval()
    spatial.load_state_dict(torch.load(v16run/'spatial.pt',map_location=device,weights_only=True))
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    baseline=v19.Decoder().to(device).eval()
    baseline.load_state_dict(state['models']['direct320'])
    ck=torch.load(a.v21_run/'last.pt',map_location='cpu',weights_only=True)
    if ck['epoch']!=config['epochs']: raise ValueError('Incomplete V21 checkpoint')
    heads={}
    for key in ('ordered','union'):
        heads[key]=v21.Memory().to(device).eval()
        heads[key].load_state_dict(ck['heads'][key])
    excluded=set(pd.read_csv(v17run/'episode_split.csv').telemetry_sha256)
    seen=set()
    out=Path('v21_external_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Output',out.resolve(),flush=True)
    cache=a.cache/'v19c'/hashlib.sha256(str(v17run.resolve()).encode()).hexdigest()[:12]
    cache.mkdir(parents=True,exist_ok=True)
    dataset=v21.Windows()
    manifest=[]
    for name,read in audit.V.discover([a.new_root]):
        ep=audit.V.load_episode(name,read)
        ep['read']=read
        sig=v16.exp.signature(ep)
        if sig in excluded: raise ValueError('Development overlap: '+name)
        if sig in seen:
            print('Duplicate skipped',name)
            continue
        seen.add(sig)
        print('Preparing',len(seen),name,flush=True)
        folder=a.cache/'v16'/hashlib.sha256(name.encode()).hexdigest()
        folder.mkdir(parents=True,exist_ok=True)
        valid_v16=False
        if (folder/'data.npz').is_file() and (folder/'rgb.npy').is_file():
            try:
                with np.load(folder/'data.npz',allow_pickle=False) as saved:
                    valid_v16=(len(saved['masks'])==len(ep['data']))
                valid_v16=valid_v16 and np.load(folder/'rgb.npy',mmap_mode='r').shape[0]==len(ep['data'])
            except Exception:
                valid_v16=False
        if valid_v16:
            print('Reusing V16 cache',Path(name).name,flush=True)
        else:
            v16.build(folder,name,read,meta,control,device,a.batch_size,None)
        feature_folder=a.cache/'v17'/sig
        if (feature_folder/'inputs.npz').is_file() and (feature_folder/'memory.npy').is_file():
            print('Reusing V17 cache',Path(name).name,flush=True)
        else:
            warp.prepare(feature_folder,folder,name,read,spatial,meta,device,a.batch_size)
        row=SimpleNamespace(episode=name,telemetry_sha256=sig,split='validation')
        dataset.add(row,folder,feature_folder,cache,read,meta,False)
        with np.load(folder/'data.npz',allow_pickle=False) as data:
            manifest.append(dict(episode=name,signature=sig,geometry=bool(data['enabled']),windows=len(data['past'])))
    pd.DataFrame(manifest).to_csv(out/'manifest.csv',index=False)
    if not seen or len(seen)!=a.expected:
        raise ValueError(f'Expected {a.expected} unique episodes, found {len(seen)}. Check manifest.csv.')
    print('External episodes',len(seen),'windows',len(dataset),'device',device,flush=True)
    (out/'protocol.json').write_text(json.dumps(dict(root=str(a.new_root.resolve()),v21=str(a.v21_run.resolve()),
        v19=str(a.v19_run.resolve()),epoch=ck['epoch'],device=device,threshold=0.5),indent=2))
    loader=DataLoader(dataset,batch_size=a.batch_size,shuffle=False)
    scores={}
    for mode,net in [('baseline',None),('union',heads['union']),('ordered',heads['ordered']),('reverse',heads['ordered'])]:
        print('External scoring',mode,flush=True)
        scores[mode]=v21.score(baseline,net,mode,loader,device,out/mode)
        if len(scores[mode])!=3*len(seen): raise ValueError('Incomplete episode/horizon coverage')
    means=pd.concat(scores,names=['method']).groupby(['method','horizon_s']).mean()
    means.to_csv(out/'means.csv')
    print(means.round(5).to_string())
    rows=[]
    for ref in ('baseline','union','reverse'):
        diff=scores['ordered']-scores[ref]
        if diff.isna().any().any(): raise ValueError('Unmatched or missing metrics')
        for h in (*warp.HORIZONS,'macro'):
            g=diff.groupby('episode').mean() if h=='macro' else diff.xs(h,level='horizon_s')
            x=g.f1_24.to_numpy();boots=np.random.default_rng(42).choice(x,(10000,len(x))).mean(1)
            rows.append(dict(reference=ref,horizon=h,episodes=len(g),f1_24_gain=x.mean(),
                ci_low=np.quantile(boots,.025),ci_high=np.quantile(boots,.975),
                wins=int((x>0).sum()),f1_12_gain=g.f1_12.mean(),
                chamfer_reduction_px=-g.chamfer_hd_px.mean(),gap95_change=g.gap95_hd_px.mean()))
    result=pd.DataFrame(rows);result.to_csv(out/'paired.csv',index=False)
    print('External comparison | positive F1 gain favors ordered V21')
    print(result.round(5).to_string(index=False))
    print('Output',out.resolve())

if __name__=='__main__': main()
