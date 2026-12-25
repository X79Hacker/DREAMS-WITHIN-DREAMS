"""V18B evaluation recovery by default. Pass --new-run only for fresh training."""
import copy
import torch.nn.functional as F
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
CUTS = (.30,.35,.40,.45,.50,.55,.60,.65,.70,.75,.80,.825,.85,.875,.90,.925,.95,.975)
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
    return pd.DataFrame(rows),drift,ds


def summarize(df,folder,budget):
    folder.mkdir(exist_ok=True)
    df.to_csv(folder/'episode_sweep.csv',index=False)
    sweep = df.groupby(['model','horizon_s','threshold'],as_index=False)[METRICS].mean()
    sweep.to_csv(folder/'sweep.csv',index=False)
    # Same absolute recall floor for all variants within each horizon.
    # Each held-out episode is excluded from both floor and threshold selection.
    folds,choices = [],{}
    names = sorted(df.episode.unique())
    models = list(df.model.unique())
    idx = pd.MultiIndex.from_product([models,names,H,CUTS],
                                    names=['model','episode','horizon_s','threshold'])
    arr = df.set_index(idx.names).reindex(idx)[METRICS].to_numpy().reshape(
        len(models),len(names),len(H),len(CUTS),len(METRICS))
    if not np.isfinite(arr[:,:,:,:,:3]).all():
        raise ValueError('Missing IoU, precision or recall in the threshold sweep')
    mid = CUTS.index(.50)
    for omitted in [-1]+list(range(len(names))):
        means = arr[:,np.arange(len(names))!=omitted].mean(axis=1)
        floor = means[models.index('v17'),:,mid,2]-budget
        for i,model in enumerate(models):
            scores = means[i,:,:,0]
            rec = means[i,:,:,2]
            feasible = rec>=floor[:,None]-1e-10
            possible = feasible.any(axis=1)
            guarded = np.where(possible,np.where(feasible,scores,-np.inf).argmax(axis=1),rec.argmax(axis=1))
            policies = {
                'default':np.full(len(H),mid),
                'shared_iou':np.full(len(H),scores.mean(axis=0).argmax()),
                'max_iou':scores.argmax(axis=1),
                'recall_guard':guarded}
            for rule,selected in policies.items():
                if omitted==-1:
                    choices.setdefault(model,{})[rule]=[CUTS[k] for k in selected]
                    if rule=='recall_guard':
                        choices[model]['floor_met']=possible.tolist()
                    continue
                for j,k in enumerate(selected):
                    vals = arr[i,omitted,j,k]
                    folds.append(dict(episode=names[omitted],model=model,rule=rule,
                        horizon_s=H[j],threshold=CUTS[k],fit_recall_floor=floor[j],floor_met=bool(feasible[j,k]),
                        **dict(zip(METRICS,vals))))
    fold = pd.DataFrame(folds)
    count=int(((fold.rule=='recall_guard') & ~fold.floor_met).sum())
    if count:
        print('Recall floor infeasible in',count,'model/fold/horizon combinations. Highest recall used. See loo_episodes.csv.')
    fold.to_csv(folder/'loo_episodes.csv',index=False)
    horizons = fold.groupby(['model','rule','horizon_s'],as_index=False)[METRICS].mean()
    horizons.to_csv(folder/'loo_horizons.csv',index=False)
    macro = horizons.groupby(['model','rule'],as_index=False)[METRICS].mean()
    macro.to_csv(folder/'loo_macro.csv',index=False)
    (folder/'thresholds.json').write_text(json.dumps(dict(horizons=H,thresholds=choices,
        rule='Apply sigmoid(logit) > threshold. Fitted on all development validation episodes.',
        recall_budget=budget,reference='V17 at 0.50, per horizon'),indent=2))
    print('\nThreshold selection on other episodes | development only')
    print(macro.round(4).to_string(index=False))
    print('Thresholds from all validation episodes, ordered 0.2 / 0.5 / 1 s')
    for model in models:
        print(model,'max IoU',choices[model]['max_iou'],'recall guard',choices[model]['recall_guard'])
    print(horizons[(horizons.model.isin(['v17','control','v18b'])) &
                   (horizons.rule.isin(['default','recall_guard']))].round(4).to_string(index=False))
    if 'v18b' in models:
        pivot=fold[fold.rule=='recall_guard'].pivot(index=['episode','horizon_s'],columns='model',values='iou')
        for ref in ('v17','control'):
            gains=(pivot.v18b-pivot[ref]).groupby(level=0).mean()
            print(f'V18B guarded vs {ref} guarded | mean gain {gains.mean():+.5f} | wins {(gains>0).sum()}/{len(gains)}')
    print('Saved',folder.resolve(),flush=True)


def boundary_loss(z,y,dist):
    # Keep V17 Dice term. Reduce the positive BCE cap from 20 to 10.
    axes=(2,3,4)
    positives=y.sum((1,2,3,4),keepdim=True)
    weights=((y[0].numel()-positives)/(positives+1)).clamp(1,10)
    bce=F.binary_cross_entropy_with_logits(z,y,reduction='none')
    bce=(bce*torch.where(y>0,weights,1.)).mean()
    p=z.sigmoid()
    tp=(p*y).sum(axes)
    size=y.sum(axes)
    mass=p.sum(axes)
    dice=1-(2*tp+1)/(size+mass+1)
    # Penalize distant extra probability mass, saturating four grid cells away.
    far=(dist*p*(1-y)).sum(axes)/(size+20)
    # Soft foreground coverage is a proxy for binary mask area.
    excess=F.relu(torch.log((mass+20)/(size+20)))
    missed=(size-tp)/(size+1)
    return bce+(dice+.08*far+.06*excess+.20*missed).mean()


class WithDistance(torch.utils.data.Dataset):
    def __init__(self,ds):
        from scipy.ndimage import distance_transform_edt
        self.ds=ds
        self.dist=[]
        print('Building training distance maps from cached masks',flush=True)
        for d in ds.data:
            maps=np.empty_like(d['target'],dtype=np.float16)
            for i,targets in enumerate(d['target']):
                for k,t in enumerate(targets):
                    fg=t>127
                    maps[i,k]=np.minimum(distance_transform_edt(~fg)/4,1.) if fg.any() else 1.
            self.dist.append(maps)
    def __len__(self):
        return len(self.ds)
    def __getitem__(self,i):
        ei,j=self.ds.rows[i]
        return self.ds[i],self.dist[ei][j]


@torch.inference_mode()
def evaluate(heads,val,device,bs):
    # Match the original calibration pass: one [windows, height, width]
    # array per episode, horizon and model, including singleton episodes.
    for model in heads.values():
        model.eval()
    parts = {key:[] for key in (*heads,'truth','ids')}
    loader = DataLoader(val,batch_size=bs,shuffle=False)
    for step,batch in enumerate(loader,1):
        inputs,target,ids = v17.unpack(batch,device)
        parts['truth'].append((target[:,:,0]>.5).cpu().numpy())
        parts['ids'].append(ids.numpy())
        for label,model in heads.items():
            logits = model(*inputs,warp=True)[:,:,0]
            if not torch.isfinite(logits).all():
                raise ValueError('Invalid predictions from '+label)
            parts[label].append(logits.cpu().numpy())
        if step%40==0 or step==len(loader):
            print(f'Checkpoint evaluation {step}/{len(loader)}',flush=True)
    data = {k:np.concatenate(v,axis=0) for k,v in parts.items()}
    rows = []
    for ei,name in enumerate(val.names):
        ids = np.flatnonzero(data['ids']==ei)
        if not len(ids):
            raise ValueError('No windows in '+name)
        for j,h in enumerate(H):
            truth = data['truth'][ids,j]
            for label in heads:
                z = data[label][ids,j]
                if z.ndim!=3 or z.shape!=truth.shape:
                    raise ValueError('Unexpected prediction shape '+repr(z.shape))
                for cut in CUTS:
                    rows.append(dict(episode=name,model=label,horizon_s=h,
                                     threshold=cut,windows=len(ids),**measure(z,truth,cut)))
    return pd.DataFrame(rows)


def recover(folder):
    required=['control.pt','v18b.pt','protocol.json','training.csv','extended_sweep/episode_sweep.csv']
    missing=[f for f in required if not (folder/f).is_file()]
    if missing:
        raise SystemExit('Missing in '+str(folder.resolve())+': '+', '.join(missing)+
                         '. Use --resume with the completed V18B training directory.')
    protocol=json.loads((folder/'protocol.json').read_text())
    run=Path(protocol['run'])
    cfg=json.loads((run/'config.json').read_text())
    cache=Path(protocol.get('cache') or cfg['cache'])/cfg['feature_key']
    if tuple(protocol['thresholds'])!=CUTS:
        raise ValueError('Original threshold grid differs')
    history=pd.read_csv(folder/'training.csv')
    if int(history.epoch.iloc[-1])!=int(protocol['epochs']):
        raise ValueError('Training did not reach its final epoch')
    original=pd.read_csv(folder/'extended_sweep'/'episode_sweep.csv',float_precision='round_trip')
    split=pd.read_csv(run/'episode_split.csv')
    val=v17.Features()
    for row in split[split.split=='validation'].itertuples(index=False):
        val.add(cache/row.telemetry_sha256,row.episode)
    counts=original.groupby('episode').windows.first().to_dict()
    if counts!={name:len(d['base']) for name,d in zip(val.names,val.data)}:
        raise ValueError('V17 validation windows differ from the saved sweep')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print('Evaluation only | epoch',protocol['epochs'],'|',len(val.names),'episodes |',len(val),'windows |',device,flush=True)
    heads={}
    for label in ('control','v18b'):
        model=v17.Correction()
        model.load_state_dict(torch.load(folder/(label+'.pt'),map_location='cpu',weights_only=True))
        heads[label]=model.requires_grad_(False).to(device).eval()
    trained=evaluate(heads,val,device,int(protocol['batch_size']))
    out=folder/('matched_loss_recovered_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    summarize(pd.concat([original,trained],ignore_index=True),out,float(protocol['recall_budget']))


def train(args,cache,val,device,out):
    split=pd.read_csv(args.run/'episode_split.csv')
    ds=v17.Features()
    for row in split[split.split=='train'].itertuples(index=False):
        ds.add(cache/row.telemetry_sha256,row.episode)
    if not len(ds):
        raise ValueError('Missing training split')
    print('Training windows',len(ds),'| fixed epochs',args.epochs,flush=True)
    torch.manual_seed(42)
    m=v17.Correction()
    m.load_state_dict(torch.load(args.run/'v17.pt',map_location='cpu',weights_only=True))
    heads={'control':copy.deepcopy(m).to(device),'v18b':m.to(device)}
    opts={k:torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=1e-4) for k,net in heads.items()}
    loader=DataLoader(WithDistance(ds),batch_size=args.batch_size,shuffle=True,
                      generator=torch.Generator().manual_seed(42),num_workers=0)
    history=[]
    for epoch in range(1,args.epochs+1):
        for net in heads.values():
            net.train()
        losses={k:[] for k in heads}
        for step,(batch,dist) in enumerate(loader,1):
            inputs,y,_=v17.unpack(batch,device)
            dist=dist.to(device).float().unsqueeze(2)
            for label,net in heads.items():
                opt=opts[label]
                opt.zero_grad(set_to_none=True)
                logits=net(*inputs,warp=True)
                loss=(v17.v16.v11.hybrid_loss(logits,y) if label=='control'
                      else boundary_loss(logits,y,dist))
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss '+label)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                losses[label].append(loss.item())
            if step%300==0:
                print(f'Epoch {epoch}/{args.epochs} batch {step}/{len(loader)}',flush=True)
        for label,net in heads.items():
            torch.save(net.state_dict(),out/(label+'.pt'))
        history.append(dict(epoch=epoch,**{k:np.mean(v) for k,v in losses.items()}))
        pd.DataFrame(history).to_csv(out/'training.csv',index=False)
        print('Completed epoch',epoch,'of',args.epochs,flush=True)
    print('Evaluating both fixed final checkpoints',flush=True)
    return evaluate(heads,val,device,args.batch_size)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=Path(DEFAULT))
    ap.add_argument('--cache',type=Path)
    ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--epochs',type=int,default=4)
    ap.add_argument('--recall-budget',type=float,default=.03)
    ap.add_argument('--sweep-only',action='store_true')
    ap.add_argument('--resume',type=Path,default=Path('v18b_20261214_234759_319050'))
    ap.add_argument('--new-run',action='store_true',help='Start a separate new training run instead of recovery')
    a=ap.parse_args()
    if not a.new_run and not a.sweep_only:
        return recover(a.resume)
    if a.batch_size<1 or a.epochs<1 or not 0<=a.recall_budget<=1:
        ap.error('Positive batch size and epochs required. Recall budget must be in [0,1].')
    config=json.loads((a.run/'config.json').read_text())
    cache=(a.cache or Path(config['cache']))/config['feature_key']
    device='cuda' if torch.cuda.is_available() else 'cpu'
    out=Path('v18b_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Output',out.resolve(),flush=True)
    original,drift,val=collect(a.run,cache,device,a.batch_size)
    protocol=dict(vars(a),thresholds=CUTS,baseline_drift=drift,
        source_sha256=hashlib.sha256((a.run/'v17.pt').read_bytes()).hexdigest(),
        note='Development only. LOO excludes one episode from threshold choice only. Prior V17 checkpoint selection used this validation split. Guard applies to fitted means, not guaranteed on held-out data. Both heads use identical frozen features, initialization, batch order and final epoch. Compare metrics, not raw losses.')
    (out/'protocol.json').write_text(json.dumps(protocol,default=str,indent=2))
    summarize(original,out/'extended_sweep',a.recall_budget)
    if not a.sweep_only:
        trained=train(a,cache,val,device,out)
        summarize(pd.concat([original,trained],ignore_index=True),out/'matched_loss',a.recall_budget)
    print('Output',out.resolve())

if __name__=='__main__':
    main()
