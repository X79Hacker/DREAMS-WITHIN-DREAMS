"""Frozen V20 continuity-loss evaluation on new episodes.
 python dwd_v20_external.py "C:\\world model7" --v20-run "C:\\Dreams-Within-Dreams\\V20_RUN"
No training or threshold tuning on these episodes.
"""
import argparse,hashlib,json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from scipy.spatial import cKDTree
import dwd_v19a as audit
import dwd_v17_future_warp as warp
import dwd_v19c as v19
import dwd_v20 as v20


def score(models,loader,device,out):
    for model in models.values():model.eval()
    rows=[]
    with torch.no_grad():
        for step,batch in enumerate(loader,1):
            rgb,ctx=v19.shared(batch,device)
            hist,prior,_=batch[-1]['direct320']
            outputs={name:(model(rgb,ctx,hist.to(device).float(),prior.to(device).float())[:,:,0]>0).cpu().numpy()
                     for name,model in models.items()}
            for b,(ei,i) in enumerate(zip(batch[0].tolist(),batch[1].tolist())):
                d=loader.dataset.episodes[ei]
                for k,j in enumerate(d['future'][i]):
                    ref=d[f'ref{j}']
                    if not len(ref):continue
                    tree=cKDTree(ref)
                    for name,preds in outputs.items():
                        pred=preds[b,k];gt=d['direct320'][j].astype(bool)
                        union=(pred|gt).sum()
                        rows.append(dict(episode=d['name'],window=i,horizon_s=float(warp.HORIZONS[k]),
                            native_iou=(pred & gt).sum()/union if union else 1.,
                            **audit.measure(pred,ref,tree),model=name))
            if step%40==0 or step==len(loader):print(f'External scoring {step}/{len(loader)}',flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False)
    cols=['f1_24','f1_12','precision_24','coverage_24','chamfer_hd_px','gap95_hd_px','native_iou']
    ep=df.groupby(['episode','model','horizon_s'])[cols].mean()
    ep.to_csv(out/'episodes.csv')
    summary=ep.groupby(['model','horizon_s']).mean();summary.to_csv(out/'summary.csv')
    print('Frozen external evaluation | direct320 outputs | no tuning',flush=True)
    print(summary.round(4).to_string())
    a=ep.xs('direct320_v19c',level='model');b=ep.xs('v20',level='model');delta=b-a
    rows=[]
    for h in (*warp.HORIZONS,'macro'):
        q=delta.groupby('episode').mean() if h=='macro' else delta.xs(h,level='horizon_s')
        x=q.f1_24.to_numpy();boot=np.random.default_rng(42).choice(x,(10000,len(x))).mean(1)
        rows.append(dict(horizon=h,episodes=len(q),gain_f1_24=x.mean(),low=np.quantile(boot,.025),
            high=np.quantile(boot,.975),wins=int((x>0).sum()),gain_f1_12=q.f1_12.mean(),
            chamfer_reduction=-q.chamfer_hd_px.mean(),gap95_change=q.gap95_hd_px.mean()))
    result=pd.DataFrame(rows);result.to_csv(out/'paired.csv',index=False)
    print('Positive F1 gain and Chamfer reduction favor V20; positive gap change means worse gaps.')
    print(result.round(5).to_string(index=False))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('new_root',type=Path)
    ap.add_argument('--v20-run',type=Path,required=True)
    ap.add_argument('--batch-size',type=int,default=2)
    ap.add_argument('--cache',type=Path,default=Path('dataset_cache/v20_external'))
    a=ap.parse_args()
    run=a.v20_run
    if not (run/'last.pt').is_file():ap.error('V20 folder must contain last.pt')
    c20=json.loads((run/'config.json').read_text())
    c19=Path(c20['v19c_run']);cfg19=json.loads((c19/'config.json').read_text())
    v17run=Path(cfg19['source_run']);cfg17=json.loads((v17run/'config.json').read_text())
    v16run=Path(cfg17['v16_run']);cfg16=json.loads((v16run/'config.json').read_text())
    metap=(Path(cfg16['v14'])/'run_metadata.json');raw=metap.read_bytes();meta=json.loads(raw)
    ctrlp=Path(cfg16['v15_run'])/'control.pt';ctrl=ctrlp.read_bytes()
    if warp.digest(ctrl)!=cfg16['control_sha256']:raise ValueError('V15 checkpoint changed')
    device='cuda' if torch.cuda.is_available() else 'cpu';v16=warp.v16
    control=v16.v13.PointHybrid().to(device).eval()
    control.load_state_dict(torch.load(ctrlp,map_location=device,weights_only=True))
    spatial=v16.Spatial(int(cfg16['width']),not bool(cfg16.get('no_align',False))).to(device).eval()
    spatial.load_state_dict(torch.load(v16run/'spatial.pt',map_location=device,weights_only=True))
    s19=torch.load(c19/'last.pt',map_location='cpu',weights_only=True)
    s20=torch.load(run/'last.pt',map_location='cpu',weights_only=True)
    base=v19.Decoder().to(device).eval();base.load_state_dict(s19['models']['direct320'])
    model=v19.Decoder().to(device).eval();model.load_state_dict(s20['model'])
    episodes=[];seen=set()
    for name,read in audit.V.discover([a.new_root]):
        try:
            ep=audit.V.load_episode(name,read);ep['read']=read;sig=v16.exp.signature(ep)
            if sig in seen:print('Duplicate skipped',Path(name).name);continue
            seen.add(sig);episodes.append((name,read,sig,ep))
            print('Loaded',len(episodes),Path(name).name,'frames',len(ep['data']),flush=True)
        except Exception as exc:print('Skipped',Path(name).name,str(exc),flush=True)
    if not episodes:raise SystemExit('No valid episodes found')
    out=Path('v20_external_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir()
    cache=a.cache/'v19';cache.mkdir(parents=True,exist_ok=True);dataset=v19.Windows()
    for ix,(name,read,sig,ep) in enumerate(episodes,1):
        folder=a.cache/'v16'/hashlib.sha256(name.encode()).hexdigest();folder.mkdir(parents=True,exist_ok=True)
        valid=False
        if (folder/'data.npz').is_file() and (folder/'rgb.npy').is_file():
            try:
                with np.load(folder/'data.npz',allow_pickle=False) as z:valid=len(z['masks'])==len(ep['data'])
                valid=valid and np.load(folder/'rgb.npy',mmap_mode='r').shape[0]==len(ep['data'])
            except Exception:valid=False
        if not valid:v16.build(folder,name,read,meta,control,device,a.batch_size,None)
        feat=a.cache/'v17'/sig
        if not ((feat/'inputs.npz').is_file() and (feat/'memory.npy').is_file()):
            warp.prepare(feat,folder,name,read,spatial,meta,device,a.batch_size)
        row=SimpleNamespace(episode=name,telemetry_sha256=sig,split='validation')
        dataset.add(row,folder,feat,cache,read,meta,False)
        print(f'Prepared {ix}/{len(episodes)}',flush=True)
    score({'direct320_v19c':base,'v20':model},
          DataLoader(dataset,batch_size=a.batch_size,shuffle=False),device,out)
    (out/'protocol.json').write_text(json.dumps(dict(new_root=str(a.new_root.resolve()),
        episodes=len(dataset.episodes),v20_run=str(run.resolve()),checkpoint_epoch=s20['epoch'],
        note='Frozen paired evaluation; no fitting or threshold selection on these episodes.'),indent=2))
    print('Output',out.resolve())


if __name__=='__main__':main()
