"""Frozen V19B external test on recordings not used for V19B training/validation.

Example:
 python dwd_v19b_external.py "C:\\world model5" --v19-run "C:\\Dreams-Within-Dreams\\v19b_20261215_000251_438609"

Uses V19B last.pt exactly as saved. No fitting, epoch selection, or threshold tuning.
"""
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
import dwd_v19b as v19


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('new_root',type=Path)
    ap.add_argument('--v19-run',type=Path,required=True)
    ap.add_argument('--batch-size',type=int,default=2)
    ap.add_argument('--cache',type=Path,default=Path('dataset_cache/v19b_external'))
    a=ap.parse_args()
    checkpoint=a.v19_run/'last.pt'
    if not checkpoint.is_file():
        ap.error('V19B run must contain last.pt')
    settings=json.loads((a.v19_run/'config.json').read_text())
    if settings.get('primary')!='macro f1_24':
        ap.error('Unexpected V19B configuration')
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
    models={}
    for m in v19.METHODS:
        models[m]=v19.Decoder().to(device).eval()
        models[m].load_state_dict(state['models'][m])
    roots=audit.V.discover([a.new_root])
    seen=set(); episodes=[]
    for name,read in roots:
        try:
            ep=audit.V.load_episode(name,read)
            ep['read']=read
            sig=v16.exp.signature(ep)
            if sig in seen:
                print('Duplicate skipped',Path(name).name,flush=True);continue
            seen.add(sig)
            episodes.append((name,read,sig,ep))
            print('Loaded',len(episodes),Path(name).name,'frames',len(ep['data']),flush=True)
        except Exception as exc:
            print('Skipped',Path(name).name,str(exc),flush=True)
    if not episodes:
        raise SystemExit('No valid untouched episodes found')
    out=Path('v19b_external_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir()
    cache=a.cache/'v19'/audit.hashlib.sha256(str(v17run.resolve()).encode()).hexdigest()[:12]
    cache.mkdir(parents=True,exist_ok=True)
    dataset=v19.Windows()
    for ix,(name,read,sig,ep) in enumerate(episodes,1):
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
        print(f'Prepared unseen episode {ix}/{len(episodes)}',flush=True)
    print('Scoring saved checkpoints | device',device,'| episodes',len(dataset.episodes),flush=True)
    loader=DataLoader(dataset,batch_size=a.batch_size,shuffle=False)
    v19.evaluate(models,loader,device,out)
    pairs=pd.read_csv(out/'paired.csv')
    protocol=dict(new_root=str(a.new_root.resolve()),episodes=len(dataset.episodes),
        v19_run=str(a.v19_run.resolve()),checkpoint_epoch=int(state['epoch']),
        selection='fixed final checkpoint; no external fitting or threshold selection',
        metrics='HD-coordinate F1 at 12/24 pixels and symmetric Chamfer; episode-weighted',
        duplicate_count=len(episodes),device=device)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print('Output',out.resolve())


if __name__=='__main__':main()
