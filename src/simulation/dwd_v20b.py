"""V20B | Small continuity-loss sweep on direct320, compared with frozen V19C.
Development split only. Tests weights 0.03 and 0.05 with identical initialization,
data order, decoder, epochs and HD metrics.
"""
import argparse,json,os
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
import dwd_v19a as audit
import dwd_v17_future_warp as warp
import dwd_v19c as v19
import dwd_v20 as v20

DEFAULT=Path('v19c_20261215_004034_473452')
WEIGHTS=(.03,.05)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v19c-run',type=Path,default=DEFAULT)
    ap.add_argument('--epochs',type=int,default=4)
    ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--seed',type=int,default=42)
    a=ap.parse_args()
    run=a.v19c_run
    if not (run/'last.pt').is_file():ap.error('V19C folder must contain last.pt')
    cfg=json.loads((run/'config.json').read_text())
    src=Path(cfg['source_run']);cfg17=json.loads((src/'config.json').read_text())
    v16run=Path(cfg17['v16_run']);cfg16=json.loads((v16run/'config.json').read_text())
    raw=(Path(cfg16['v14'])/'run_metadata.json').read_bytes();meta=json.loads(raw)
    ctrl=(Path(cfg16['v15_run'])/'control.pt').read_bytes()
    if warp.digest(ctrl)!=cfg16['control_sha256']:raise ValueError('V15 checkpoint changed')
    old=Path(cfg16['cache'])/warp.digest(ctrl+raw+b'v16a')[:16]
    features=Path(cfg17['cache'])/cfg17['feature_key']
    split=pd.read_csv(src/'episode_split.csv')
    if set(split.split)!={'train','validation'}:raise ValueError('Expected original development split')
    saved=torch.load(run/'last.pt',map_location='cpu',weights_only=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    baseline=v19.Decoder().to(device).eval();baseline.load_state_dict(saved['models']['direct320'])
    models={};opts={}
    for weight in WEIGHTS:
        torch.manual_seed(a.seed);m=v19.Decoder().to(device);models[weight]=m
        opts[weight]=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
    out=Path('v20b_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    (out/'config.json').write_text(json.dumps(dict(v19c_run=str(run.resolve()),
        source_run=str(src.resolve()),feature_key=cfg17['feature_key'],weights=WEIGHTS,
        epochs=a.epochs,batch_size=a.batch_size,seed=a.seed,
        selection='development macro F1 at 24px; report all metrics'),indent=2))
    cache=Path('dataset_cache/v19c_01')/cfg17['feature_key']
    readers=dict(audit.V.discover([Path(r) for r in meta['training_roots']]))
    sets={s:v19.Windows() for s in ('train','validation')}
    for n,r in enumerate(split.itertuples(index=False),1):
        print(f'Loading cached {r.split} {n}/{len(split)} {Path(r.episode).name}',flush=True)
        sets[r.split].add(r,old/r.telemetry_sha256,features/r.telemetry_sha256,
                          cache,readers[r.episode],meta,False)
    if len(sets['train'])!=meta['train_windows'] or len(sets['validation'])!=meta['validation_windows']:
        raise ValueError('Development split differs from original manifest')
    print('Device',device,'| models',WEIGHTS,'| windows',len(sets['train']),len(sets['validation']),flush=True)
    hist=[]
    for epoch in range(1,a.epochs+1):
        loader=DataLoader(sets['train'],batch_size=a.batch_size,shuffle=True,
                          generator=torch.Generator().manual_seed(a.seed+epoch))
        logs={w:[] for w in WEIGHTS}
        for w,m in models.items():m.train()
        for step,batch in enumerate(loader,1):
            rgb,ctx=v19.shared(batch,device)
            outline,prior,target=batch[-1]['direct320']
            outline=outline.to(device).float();prior=prior.to(device).float();target=target.to(device).float().unsqueeze(2)
            for w,m in models.items():
                z=m(rgb,ctx,outline,prior)
                base=v19.warp.v16.v11.hybrid_loss(z,target)
                cont=v20.continuity_loss(z,target,radius=2)
                loss=base+w*cont
                if not torch.isfinite(loss):raise ValueError(f'Nonfinite loss at weight {w}')
                opts[w].zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),2.);opts[w].step()
                logs[w].append((float(loss.detach()),float(base.detach()),float(cont.detach())))
            if step%250==0 or step==len(loader):print(f'Epoch {epoch}/{a.epochs} batch {step}/{len(loader)}',flush=True)
        row={'epoch':epoch}
        for w in WEIGHTS:
            x=np.asarray(logs[w]);row[f'lambda{w}_loss']=float(x[:,0].mean())
            row[f'lambda{w}_base']=float(x[:,1].mean());row[f'lambda{w}_continuity']=float(x[:,2].mean())
        hist.append(row);print(row,flush=True)
        torch.save(dict(epoch=epoch,history=hist,models={w:m.state_dict() for w,m in models.items()},
                        opts={w:o.state_dict() for w,o in opts.items()}),out/'pending.pt')
        os.replace(out/'pending.pt',out/'last.pt');pd.DataFrame(hist).to_csv(out/'training.csv',index=False)
    val=DataLoader(sets['validation'],batch_size=a.batch_size,shuffle=False)
    scores={}
    for name,model in [('direct320_v19c',baseline),*((f'lambda{w}',models[w]) for w in WEIGHTS)]:
        folder=out/name;folder.mkdir()
        scores[name]=v20.score(model,val,device,folder)
    base=scores['direct320_v19c'];summaries=[];rng=np.random.default_rng(42)
    for w in WEIGHTS:
        diff=scores[f'lambda{w}']-base;rows=[]
        for h in (*warp.HORIZONS,'macro'):
            q=diff.groupby('episode').mean() if h=='macro' else diff.xs(h,level='horizon_s')
            x=q.f1_24.to_numpy();boot=rng.choice(x,(10000,len(x))).mean(1)
            rows.append(dict(weight=w,horizon=h,episodes=len(q),f1_24_gain=x.mean(),
                ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),wins=int((x>0).sum()),
                f1_12_gain=q.f1_12.mean(),chamfer_reduction_px=-q.chamfer_hd_px.mean(),
                gap95_change=q.gap95_hd_px.mean()))
        summaries.extend(rows)
    result=pd.DataFrame(summaries);result.to_csv(out/'paired.csv',index=False)
    macro=result[result.horizon=='macro'].sort_values('f1_24_gain',ascending=False)
    best=float(macro.iloc[0].weight)
    torch.save(dict(epoch=a.epochs,model=models[best].state_dict(),selected_weight=best,
                    baseline_v19c=str(run.resolve()),selection='validation macro f1_24'),
               out/'best_v20b.pt')
    # Keep the selected V20B checkpoint in the location used by the external evaluator.
    torch.save(dict(epoch=a.epochs,model=models[best].state_dict(),selected_weight=best),
               out/'last.pt')
    print('V20B versus frozen V19C direct320 | development only',flush=True)
    print(result.round(5).to_string(index=False))
    print('Selected continuity weight on validation:',best,'| Output',out.resolve())


if __name__=='__main__':main()
