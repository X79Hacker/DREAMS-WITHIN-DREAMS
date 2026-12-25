"""V20C | Apply continuity loss only to 0.5 s and 1.0 s forecasts.
The 0.2 s forecast remains unchanged.
Run beside dwd_v19c.py, dwd_v19a.py and dwd_v17_future_warp.py.
"""
import argparse, json, os
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from scipy.spatial import cKDTree
import dwd_v19a as audit
import dwd_v17_future_warp as warp
import dwd_v19c as v19

DEFAULT_V19C = Path('v19c_20261215_004034_473452')
CONT_WEIGHTS=(0.0,0.03,0.03)


def continuity_loss(logits,target,radius=2):
    """Penalize GT edge pixels lacking a nearby predicted boundary."""
    p=logits.float().sigmoid().flatten(0,1)
    y=target.float().flatten(0,1)
    nearby=F.max_pool2d(p,kernel_size=2*radius+1,stride=1,padding=radius)
    return -(torch.log(nearby.clamp_min(1e-5))*y).sum()/y.sum().clamp_min(1)


def targeted_loss(logits,target):
    terms=[continuity_loss(logits[:,k:k+1],target[:,k:k+1],radius=2) for k in range(3)]
    return sum(w*t for w,t in zip(CONT_WEIGHTS,terms)),[float(t.detach()) for t in terms]


def score(model,loader,device,out):
    model.eval(); rows=[]
    with torch.no_grad():
        for step,batch in enumerate(loader,1):
            rgb,ctx=v19.shared(batch,device)
            hist,prior,target=batch[-1]['direct320']
            z=model(rgb,ctx,hist.to(device).float(),prior.to(device).float())
            pred=(z[:,:,0]>0).cpu().numpy()
            for b,(ei,i) in enumerate(zip(batch[0].tolist(),batch[1].tolist())):
                d=loader.dataset.episodes[ei]
                for k,j in enumerate(d['future'][i]):
                    ref=d[f'ref{j}']
                    if not len(ref): continue
                    tree=cKDTree(ref)
                    mask=d['direct320'][j].astype(bool)
                    union=(pred[b,k]|mask).sum()
                    stats=audit.measure(pred[b,k],ref,tree)
                    rows.append(dict(episode=d['name'],window=i,frame=int(j),
                                     horizon_s=float(warp.HORIZONS[k]),
                                     native_iou=(pred[b,k]&mask).sum()/union if union else 1.,
                                     **stats))
            if step%40==0 or step==len(loader):
                print(f'V20 validation {step}/{len(loader)}',flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False)
    cols=['f1_24','f1_12','precision_24','coverage_24','chamfer_hd_px','gap95_hd_px','native_iou']
    ep=df.groupby(['episode','horizon_s'])[cols].mean()
    ep.to_csv(out/'v20_episodes.csv')
    return ep


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v19c-run',type=Path,default=DEFAULT_V19C)
    ap.add_argument('--epochs',type=int,default=4)
    ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    if args.epochs<1 or args.batch_size<1: ap.error('Use positive epochs and batch size')
    run=args.v19c_run
    if not (run/'last.pt').is_file(): ap.error('V19C folder must contain last.pt')
    cfg=json.loads((run/'config.json').read_text())
    source_run=Path(cfg['source_run'])
    cfg17=json.loads((source_run/'config.json').read_text())
    v16run=Path(cfg17['v16_run']);cfg16=json.loads((v16run/'config.json').read_text())
    meta_path=Path(cfg16['v14'])/'run_metadata.json';raw=meta_path.read_bytes();meta=json.loads(raw)
    ctrl=(Path(cfg16['v15_run'])/'control.pt').read_bytes()
    if warp.digest(ctrl)!=cfg16['control_sha256']: raise ValueError('V15 control changed')
    source=Path(cfg16['cache'])/warp.digest(ctrl+raw+b'v16a')[:16]
    features=Path(cfg17['cache'])/cfg17['feature_key']
    split=pd.read_csv(source_run/'episode_split.csv')
    if set(split.split)!={'train','validation'}: raise ValueError('Expected original development split')
    state=torch.load(run/'last.pt',map_location='cpu',weights_only=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    baseline=v19.Decoder().to(device).eval()
    baseline.load_state_dict(state['models']['direct320'])
    torch.manual_seed(args.seed)
    model=v19.Decoder().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    out=Path('v20c_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    (out/'config.json').write_text(json.dumps(dict(v19c_run=str(run.resolve()),
        source_run=str(source_run.resolve()),feature_key=cfg17['feature_key'],
        experiment='direct320 horizon-targeted continuity loss',radius_grid_cells=2,continuity_weights=CONT_WEIGHTS,
        epochs=args.epochs,batch_size=args.batch_size,seed=args.seed,
        primary='HD F1 at 24 px; also report F1 at 12 px, Chamfer and gap95'),indent=2))
    cache=Path('dataset_cache/v19c_01')/cfg17['feature_key']
    readers=dict(audit.V.discover([Path(r) for r in meta['training_roots']]))
    sets={s:v19.Windows() for s in ('train','validation')}
    for n,r in enumerate(split.itertuples(index=False),1):
        print(f'Loading cached {r.split} {n}/{len(split)} {Path(r.episode).name}',flush=True)
        sets[r.split].add(r,source/r.telemetry_sha256,features/r.telemetry_sha256,
                          cache,readers[r.episode],meta,False)
    if len(sets['train'])!=meta['train_windows'] or len(sets['validation'])!=meta['validation_windows']:
        raise ValueError('Development split size differs from original V14 manifest')
    print('Device',device,'| training windows',len(sets['train']),
          '| validation windows',len(sets['validation']),flush=True)
    history=[]
    for epoch in range(1,args.epochs+1):
        loader=DataLoader(sets['train'],batch_size=args.batch_size,shuffle=True,
                          generator=torch.Generator().manual_seed(args.seed+epoch))
        model.train();losses=[];base_losses=[];cont_losses=[]
        for step,batch in enumerate(loader,1):
            rgb,ctx=v19.shared(batch,device)
            hist,prior,target=batch[-1]['direct320']
            hist=hist.to(device).float();prior=prior.to(device).float();target=target.to(device).float()
            logits=model(rgb,ctx,hist,prior)
            base=v19.warp.v16.v11.hybrid_loss(logits,target.unsqueeze(2))
            cont,_=targeted_loss(logits,target.unsqueeze(2))
            loss=base+cont
            if not torch.isfinite(loss): raise ValueError('Nonfinite V20C loss')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step()
            losses.append(float(loss.detach()));base_losses.append(float(base.detach()));cont_losses.append(float(cont.detach()))
            if step%250==0 or step==len(loader): print(f'Epoch {epoch}/{args.epochs} batch {step}/{len(loader)}',flush=True)
        row=dict(epoch=epoch,loss=float(np.mean(losses)),base_loss=float(np.mean(base_losses)),
                 weighted_continuity_loss=float(np.mean(cont_losses)))
        history.append(row);print(row,flush=True)
        torch.save(dict(epoch=epoch,history=history,model=model.state_dict(),
                        optimizer=optimizer.state_dict()),out/'pending.pt')
        os.replace(out/'pending.pt',out/'last.pt')
        pd.DataFrame(history).to_csv(out/'training.csv',index=False)
    val_loader=DataLoader(sets['validation'],batch_size=args.batch_size,shuffle=False)
    base_ep=score(baseline,val_loader,device,out)
    v20_ep=score(model,val_loader,device,out)
    base_ep.to_csv(out/'v19c_direct320_episodes.csv')
    diff=v20_ep-base_ep
    rows=[]
    for h in (*warp.HORIZONS,'macro'):
        g=diff.groupby('episode').mean() if h=='macro' else diff.xs(h,level='horizon_s')
        x=g.f1_24.to_numpy();boots=np.random.default_rng(42).choice(x,(10000,len(x))).mean(1)
        rows.append(dict(horizon=h,episodes=len(g),f1_24_gain=x.mean(),
            ci_low=np.quantile(boots,.025),ci_high=np.quantile(boots,.975),
            wins=int((x>0).sum()),f1_12_gain=g.f1_12.mean(),
            chamfer_reduction_px=-g.chamfer_hd_px.mean(),gap95_change=g.gap95_hd_px.mean()))
    result=pd.DataFrame(rows);result.to_csv(out/'paired.csv',index=False)
    print('V20C versus frozen V19C direct320 | development only',flush=True)
    print(result.round(5).to_string(index=False));torch.save(dict(epoch=args.epochs,model=model.state_dict(),continuity_weights=CONT_WEIGHTS),out/'last.pt')
    print('Output',out.resolve())


if __name__=='__main__': main()
