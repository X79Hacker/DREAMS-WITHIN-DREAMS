"""V18A. Validation-only mask threshold study for frozen V17 and both controls.
Run from the same folder as dwd_v17_future_warp.py. No training or external data.
"""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import dwd_v17_future_warp as v17

DEFAULT = 'v17_future_warp_20261214_232312_632935'
CUTS = (.50, .55, .60, .65, .70, .80)
MODELS = ('v16','unwarped','v17')
H = tuple(v17.HORIZONS)
METRICS = ['iou','precision','recall','area_ratio','empty_fraction']
LOGITS = {p:float(np.log(p/(1-p))) for p in CUTS}


def safe_mean(num,den):
    return float(np.divide(num,den,out=np.zeros_like(num,dtype=float),where=den>0).mean())


def measure(z,target,cut):
    # Strict logit > 0 at 0.50 exactly reproduces the V17 rule.
    pred = z > LOGITS[cut]
    n = pred.sum((1,2))
    m = target.sum((1,2))
    hit = (pred & target).sum((1,2))
    keep = (n+m)>0
    return dict(iou=float(((hit+1)/(n+m-hit+1)).mean()),
                precision=safe_mean(hit[keep],n[keep]) if keep.any() else np.nan,
                recall=safe_mean(hit[keep],m[keep]) if keep.any() else np.nan,
                area_ratio=float(n.sum()/m.sum()) if m.sum() else np.nan,
                empty_fraction=float((n==0).mean()))


@torch.inference_mode()
def collect(run,cache,device,bs):
    split = pd.read_csv(run/'episode_split.csv')
    if split.episode.duplicated().any() or split.telemetry_sha256.duplicated().any():
        raise ValueError('Duplicate V17 episode or telemetry signature')
    val = split.loc[split.split=='validation']
    saved = pd.read_csv(run/'validation_episodes.csv')
    if (not len(val) or len(val)<2 or set(saved.episode)!=set(val.episode)
            or saved.duplicated(['episode','horizon_s']).any() or len(saved)!=len(val)*len(H)):
        raise ValueError('Saved validation manifest does not match the split.')
    saved = saved.set_index(['episode','horizon_s'])
    heads = {}
    for key in MODELS[1:]:
        head = v17.Correction()
        head.load_state_dict(torch.load(run/(key+'.pt'),map_location='cpu',weights_only=True))
        heads[key] = head.requires_grad_(False).eval().to(device)
    ds = v17.Features()
    for row in val.itertuples(index=False):
        folder = cache/row.telemetry_sha256
        if not all((folder/f).is_file() for f in ('memory.npy','inputs.npz')):
            raise FileNotFoundError('Missing V17 validation features: '+str(folder)+
                                    '. Use --cache with the original V17 cache root.')
        ds.add(folder,row.episode)
    print(f'{len(ds.names)} validation episodes | {len(ds)} windows | {device}',flush=True)
    loader = DataLoader(ds,batch_size=bs,shuffle=False,num_workers=0)
    groups = {k:[] for k in (*MODELS,'truth','idx')}
    for step,batch in enumerate(loader,1):
        inputs,target,idx = v17.unpack(batch,device)
        z = {'v16':inputs[-1]}
        for key,head in heads.items():
            z[key] = head(*inputs,warp=key=='v17')
        for key,logits in z.items():
            if not torch.isfinite(logits).all():
                raise RuntimeError('Invalid logits in '+key)
            groups[key].append(logits[:,:,0].cpu().numpy())
        groups['truth'].append((target[:,:,0]>.5).cpu().numpy())
        groups['idx'].append(idx.numpy())
        if step%40==0 or step==len(loader):
            print(f'Frozen inference {step}/{len(loader)}',flush=True)
    data = {k:np.concatenate(v) for k,v in groups.items()}
    rows = []
    drift = 0.
    for i,name in enumerate(ds.names):
        ids = np.flatnonzero(data['idx']==i)
        for j,h in enumerate(H):
            gt = data['truth'][ids,j]
            for model in MODELS:
                z = data[model][ids,j]
                for cut in CUTS:
                    result = measure(z,gt,cut)
                    if cut==.5:
                        ref = float(saved.loc[(name,h),model+'_iou'])
                        if not np.isfinite(ref):
                            raise ValueError('Missing reference IoU')
                        drift = max(drift,abs(result['iou']-ref))
                    rows.append(dict(episode=name,model=model,horizon_s=h,
                                     threshold=cut,windows=len(ids),**result))
    print(f'Maximum per-episode baseline IoU drift: {drift:.7f}')
    if drift>.0005:
        raise RuntimeError('Saved scores differ. Check the V17 run and cache before tuning.')
    return pd.DataFrame(rows),drift


def choose(arr,kind):
    # Episodes x horizons x thresholds. Ties prefer the lower threshold.
    if kind=='default':
        return np.zeros(len(H),dtype=int)
    if kind=='shared':
        return np.full(len(H),arr.mean(axis=(0,1)).argmax(),dtype=int)
    return arr.mean(axis=0).argmax(axis=1)


def study(df):
    decisions,folds = {},[]
    for model in MODELS:
        sub = df[df.model==model]
        names = list(sub.episode.unique())
        index = pd.MultiIndex.from_product([names,H,CUTS],names=['episode','horizon_s','threshold'])
        tab = sub.set_index(index.names).reindex(index)
        arr = tab.iou.to_numpy().reshape(len(names),len(H),len(CUTS))
        if not np.isfinite(arr).all():
            raise ValueError('Incomplete threshold table')
        decisions[model] = {}
        for kind in ('default','shared','per_horizon'):
            full = choose(arr,kind)
            decisions[model][kind] = [CUTS[k] for k in full]
            for i,name in enumerate(names):
                selected = choose(np.delete(arr,i,axis=0),kind)
                for j,h in enumerate(H):
                    row = tab.loc[(name,h,CUTS[selected[j]])]
                    base = tab.loc[(name,h,.5)]
                    folds.append(dict(model=model,episode=name,horizon_s=h,rule=kind,
                        threshold=CUTS[selected[j]],gain=row.iou-base.iou,
                        recall_change=row.recall-base.recall,**{k:row[k] for k in METRICS}))
    return decisions,pd.DataFrame(folds)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=Path(DEFAULT))
    ap.add_argument('--cache',type=Path,help='V17 cache root, normally dataset_cache/v17')
    ap.add_argument('--batch-size',type=int,default=4)
    args=ap.parse_args()
    if args.batch_size<1:
        ap.error('Batch size must be positive')
    run=args.run
    if not (run/'config.json').is_file():
        ap.error('Cannot find '+str(run)+' in '+str(Path.cwd())+'. Use --run to select the completed V17 run.')
    config=json.loads((run/'config.json').read_text())
    cache=(args.cache or Path(config['cache']))/config['feature_key']
    df,drift=collect(run,cache,'cuda' if torch.cuda.is_available() else 'cpu',args.batch_size)
    choices,folds=study(df)
    sweep=df.groupby(['model','horizon_s','threshold'],as_index=False)[METRICS].mean()
    by_h=folds.groupby(['model','rule','horizon_s'],as_index=False)[METRICS+['gain','recall_change']].mean()
    by_episode=folds.groupby(['model','rule','episode'],as_index=False)[METRICS+['gain','recall_change']].mean()
    macro=by_episode.groupby(['model','rule'],as_index=False)[METRICS+['gain','recall_change']].mean()
    wins=by_episode.assign(wins=by_episode.gain>1e-10).groupby(['model','rule'],as_index=False).wins.sum()
    macro=macro.merge(wins,on=['model','rule'])
    out=Path('v18a_thresholds_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    for filename,table in [('sweep',sweep),('episode_scores',df),('loo_folds',folds),
                           ('loo_horizons',by_h),('loo_macro',macro)]:
        table.to_csv(out/(filename+'.csv'),index=False)
    report=dict(v17_run=str(run.resolve()),horizons_s=H,candidates=CUTS,
                selected_on_all_validation=choices,max_baseline_drift=drift,
                checkpoint_sha256={k:hashlib.sha256((run/(k+'.pt')).read_bytes()).hexdigest()
                                   for k in MODELS[1:]},
                selection='Maximize episode mean IoU. Shared weights each horizon equally. Ties favor lower threshold.',
                deployment='Use sigmoid(logit) > threshold. Thresholds are ordered by horizons_s. No checkpoint changed.',
                limitations='Development only. Leave-one-episode-out (LOO) applies to threshold selection only. Checkpoints already selected on validation. No external episodes used.',
                metrics='Same +1 smoothed IoU as V17. Precision and recall average frames within each episode, excluding both-empty frames, zero if one mask empty. Area ratio is total predicted / true cells by episode. Empty fraction counts empty predictions.')
    (out/'thresholds.json').write_text(json.dumps(report,indent=2))
    print('\nV17 threshold sweep | validation only')
    print(sweep[sweep.model=='v17'].drop(columns='model').round(4).to_string(index=False))
    print('\nLeave-one-episode-out threshold selection | gains vs own 0.50 baseline')
    print(macro[['model','rule','iou','gain','precision','recall','recall_change','wins']].round(4).to_string(index=False))
    print('\nV17 by horizon | threshold selected on the other episodes')
    print(by_h[by_h.model=='v17'].drop(columns='model').round(4).to_string(index=False))
    print('\nV17 thresholds fitted on all validation episodes in order 0.2, 0.5, 1.0 s')
    print(choices['v17'])
    print('Development only. No training or external evaluation. Output',out.resolve())

if __name__=='__main__':
    main()
