"""V61A: precision-aware compact geometric imagination.
Requires dwd_v60b.py and its unchanged dependencies. Pass completed V60B run.
Preserves V60B motion residual, Fourier packet (1024 B), action vector, labels,
support masks, network architecture and seed weights. Only training loss differs.
Primary: fixed-threshold 2s historical-only Dice, precision vs continued control.
Secondary: train-only logit threshold selection with a 90% recall guard.
No future true pose/geometry as input; logged future controls and simulator past
pose/depth remain privileged. No held-out evaluation or validation threshold tuning.
"""
import argparse, copy, json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import dwd_v60b as prev
a,b=prev.a,prev.b
ALPHA=.70
THRESHOLDS=(0.,.25,.5,.75,1.,1.25,1.5,2.,2.5,3.)
RECALL_GUARD=.90
ARMS=('frozen','control','precision')
REGIONS=('full','current_support','historical_only','unsupported')
PRIMARY=2.

def objective(z,y,alpha):
    base=b.a.objective(z,y)
    if alpha==.5:return base
    target,_,valid,_=y.unbind(1)
    p=z[:,0].sigmoid()*valid
    target=target*valid
    tp=(p*target).sum((1,2))
    fp=(p*(1-target)).sum((1,2))
    fn=((valid-p)*target).sum((1,2))
    # At alpha=.5, this Tversky term exactly equals the original smoothed Dice.
    # The BCE (positive weight 12), road, distance and far-FP losses stay fixed.
    dice=1-(tp+.5)/(tp+.5*fp+.5*fn+.5)
    tversky=1-(tp+.5)/(tp+alpha*fp+(1-alpha)*fn+.5)
    return base+(tversky-dice).mean()

def check_loss():
    z=torch.tensor([[[[0.,2.],[-2.,1.]],[[0.,0.],[0.,0.]],[[0.,0.],[0.,0.]]]],requires_grad=True)
    y=torch.tensor([[[[1.,0.],[0.,0.]],[[1.,1.],[1.,1.]],[[1.,1.],[1.,0.]],[[0.,.5],[.5,1.]]]])
    assert torch.equal(objective(z,y,.5),b.a.objective(z,y))
    q=objective(z,y,ALPHA);q.backward()
    assert torch.isfinite(q) and torch.isfinite(z.grad).all()
    assert z.grad[0,0,0,1]>0 and z.grad[0,0,0,0]<0
    # Invalid pixels should not affect loss or gradient.
    assert torch.count_nonzero(z.grad[:,:,-1,-1])==0
    print('V61A loss, gradient and invalid-cell checks passed',flush=True)

def load_source(run,args,device):
    cfg=json.loads((run/'protocol.json').read_text())
    if cfg['args'].get('smoke') or set(cfg['seeds'])!={56,57,58} or cfg.get('budget')!=1024:
        raise ValueError('Use complete 3-seed V60B output, not smoke')
    train,val,seeds,old,refs,expected,hashes,cal=a.load_run(run.parent,args.smoke,device)
    del old
    cols=['sha256','role','group','family','path','status']
    prior=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    outer=pd.read_csv(run.parent/'split.csv',dtype=str,keep_default_na=False)
    if not prior[cols].sort_values('sha256').reset_index(drop=True).equals(outer[cols].sort_values('sha256').reset_index(drop=True)):
        raise ValueError('V60B and V56A splits differ')
    for p,h in hashes.items():
        if cfg.get('source_sha256',{}).get(p)!=h:
            raise ValueError('V60B parent checkpoint/split changed: '+p)
    files=[run/'protocol.json',run/'split.csv',run/'windows.csv',run/'motion_residual.npz',run/'motion_train_windows.csv']+[run/f'seed_{s}'/'matched.pt' for s in seeds]
    hashes.update({str(p):a.sha(p) for p in files})
    lineage=pd.read_csv(run/'motion_train_windows.csv')
    if set(lineage.episode)!=set(train.sha256):
        raise ValueError('Motion training manifest differs from native training split')
    with np.load(run/'motion_residual.npz',allow_pickle=False) as z:
        hs=z['horizons'];means=z['means'];stds=z['stds'];coefs=z['coefficients']
        if tuple(hs)!=a.HORIZONS or not all(np.isfinite(t).all() for t in (means,stds,coefs)) or np.any(stds<=0):
            raise ValueError('Invalid saved motion coefficients')
        if means.shape!=stds.shape or coefs.shape!=(len(hs),means.shape[1]+1,3):
            raise ValueError('Unexpected motion coefficient dimensions')
        motion={float(h):(means[i],stds[i],coefs[i]) for i,h in enumerate(hs)}
    ref=pd.read_csv(run/'windows.csv')
    ref=ref[(ref.method=='learned_fourier_1024B') & (ref.task=='perimeter') & ref.seed.isin(seeds)]
    ref=ref.set_index(['seed','episode','anchor','target','horizon','region'])
    if not ref.index.is_unique:raise ValueError('Duplicate V60B reference keys')
    for s in seeds:
        r=ref.loc[s].reset_index()
        k=set(r[r.region=='full'][['episode','anchor','target','horizon']].itertuples(index=False,name=None))
        if k!=expected:raise ValueError('V60B reference coverage mismatch')
    return train,val,seeds,motion,cal,expected,ref,hashes

def prepare(split,cal,motion,smoke):
    data=[]
    for r in split.itertuples(index=False):
        print(r.role,r.episode,flush=True)
        # Reuse V60B's exact causal memory preparation, retaining only the
        # corrected compact arm and 2 baseline channels for fixed support.
        temp=prev.prepare(r,cal,motion,smoke)
        for x,u,y,key in temp:
            compact=x[3].copy()
            support=(x[0,:2]>0).copy()
            data.append((compact,u,y,key,support))
        del temp
    if not data:raise ValueError('Empty split')
    return data

def batch(data,ids,device,masks=False):
    selected=[data[i] for i in ids]
    x,u,y=[torch.from_numpy(np.stack([r[k] for r in selected])).to(device) for k in range(3)]
    if not masks:return x,u,y
    valid=np.stack([r[2][2]>0 for r in selected])
    support=torch.from_numpy(np.stack([r[4] for r in selected]))
    return x,u,y,b.region_masks(support,valid)

def audit(data,ref,seeds,bs):
    for start in range(0,len(data),bs):
        ids=range(start,min(start+bs,len(data)))
        _,_,_,masks=batch(data,ids,'cpu',True)
        for i,idx in enumerate(ids):
            sig,anchor,target,h=data[idx][3];truth=data[idx][2][0]>0
            for region,m in masks.items():
                nt=int((truth&m[i]).sum());nc=int(m[i].sum())
                for seed in seeds:
                    old=ref.loc[(seed,sig,anchor,target,h,region)]
                    if nt!=int(old.truth) or nc!=int(old.valid_cells):
                        raise ValueError('Reference truth/support mismatch')
    print('Fixed support and target-count audit passed',flush=True)

def init_nets(run,seed,device):
    torch.manual_seed(seed)
    base=b.models(seed,'v52',device)['history']
    state=torch.load(run/f'seed_{seed}'/'matched.pt',map_location='cpu',weights_only=True)
    base.load_state_dict(state['learned_fourier_1024B'],strict=True)
    return {k:copy.deepcopy(base) for k in ARMS}

def train(data,nets,seed,device,args,out):
    rng=np.random.default_rng(seed)
    opts={k:torch.optim.AdamW(nets[k].parameters(),lr=args.lr) for k in ('control','precision')}
    rows=[]
    for epoch in range(args.epochs):
        total=dict.fromkeys(opts,0.)
        order=rng.permutation(len(data))
        for start in range(0,len(order),args.batch_size):
            x,u,y=batch(data,order[start:start+args.batch_size],device)
            for name,opt in opts.items():
                net=nets[name];net.train()
                opt.zero_grad(set_to_none=True)
                loss=objective(net(x,u),y,ALPHA if name=='precision' else .5)
                if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
                opt.step()
                total[name]+=float(loss.detach())*len(x)
        row=dict(seed=seed,epoch=epoch+1,**{k:v/len(data) for k,v in total.items()})
        rows.append(row);print(row,flush=True)
        pd.DataFrame(rows).to_csv(out/'loss.csv',index=False)
        tmp=out/'pending.pt'
        torch.save({k:nets[k].state_dict() for k in ARMS},tmp)
        tmp.replace(out/'matched.pt')

def pick_threshold(table):
    # Pooled counts per episode, then equal episode means; no dev feedback.
    ep=table.groupby(['threshold','episode','region'])[['tp','pred','truth']].sum().reset_index()
    ep=ep[ep.truth>0].copy()
    ep['dice']=2*ep.tp/(ep.pred+ep.truth)
    ep['recall']=ep.tp/ep.truth
    g=ep.groupby(['threshold','region'])[['dice','recall']].mean().reset_index()
    piv=g.pivot(index='threshold',columns='region',values=['dice','recall'])
    if ('dice','historical_only') not in piv or 0. not in piv.index:
        return 0.,g,'no positive historical training targets'
    baseline=piv.loc[0.]
    keep=piv[('recall','historical_only')]>=RECALL_GUARD*baseline[('recall','historical_only')]-1e-12
    if ('recall','full') in piv:
        keep &= piv[('recall','full')]>=RECALL_GUARD*baseline[('recall','full')]-1e-12
    score=piv.loc[keep,('dice','historical_only')].dropna()
    if score.empty:return 0.,g,'no eligible threshold'
    best=float(score.sort_index().idxmax())
    return best,g,'optimized training historical-only Dice under recall guard'

@torch.inference_mode()
def choose_threshold(data,net,device,bs):
    net.eval();rows=[]
    ids=[i for i,r in enumerate(data) if r[3][3]==PRIMARY]
    if not ids:return 0.,pd.DataFrame(),'no 2s train windows'
    for start in range(0,len(ids),bs):
        ii=ids[start:start+bs];x,u,y,masks=batch(data,ii,device,True)
        logits=net(x,u)[:,0].cpu().numpy()
        if not np.isfinite(logits).all():raise ValueError('Nonfinite logits')
        truth=y[:,0].cpu().numpy()>0
        for k,i in enumerate(ii):
            sig=data[i][3][0]
            for region in ('full','historical_only'):
                m=masks[region][k];t=truth[k]&m
                for threshold in THRESHOLDS:
                    p=(logits[k]>=threshold)&m
                    rows.append(dict(threshold=threshold,episode=sig,region=region,
                                     tp=int((p&t).sum()),pred=int(p.sum()),truth=int(t.sum())))
    return pick_threshold(pd.DataFrame(rows))

@torch.inference_mode()
def evaluate(data,nets,thresholds,seed,device,bs,ref):
    rows=[];drift=0.;cell_drift=0
    for net in nets.values():net.eval()
    for start in range(0,len(data),bs):
        ids=range(start,min(start+bs,len(data)))
        x,u,y,masks=batch(data,ids,device,True)
        yy=y.cpu().numpy();valid=yy[:,2]>0
        for name,net in nets.items():
            z=net(x,u).cpu().numpy()
            if not np.isfinite(z).all():raise ValueError('Nonfinite logits')
            for i,idx in enumerate(ids):
                sig,anchor,target,hor=data[idx][3]
                truth=yy[i,0]>0;road=yy[i,1]>0
                # The same logits are scored at the old and train-selected threshold.
                for suffix,threshold in (('',0.),('_calibrated',thresholds[name])):
                    meta=dict(seed=seed,episode=sig,anchor=anchor,target=target,horizon=hor,method=name+suffix)
                    pred=z[i,0]>=threshold
                    for region,m in masks.items():
                        ct=b.counts(pred,truth,m[i])
                        rows.append(dict(**meta,task='perimeter',region=region,**ct))
                        if name=='frozen' and suffix=='':
                            old=ref.loc[(seed,sig,anchor,target,hor,region)]
                            if int(old.truth)!=ct['truth'] or int(old.valid_cells)!=ct['valid_cells']:
                                raise ValueError('Reference mask/target drift')
                            cell_drift=max(cell_drift,abs(int(old.pred)-ct['pred']),abs(int(old.tp)-ct['tp']))
                            if np.isfinite(old.v55_window_dice) and np.isfinite(ct['v55_window_dice']):
                                drift=max(drift,abs(old.v55_window_dice-ct['v55_window_dice']))
                    rows.append(dict(**meta,task='road',region='full',**b.counts(z[i,1]>=0,road,valid[i])))
    return rows,drift,cell_drift

def report(rows,out):
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False)
    ep=b.summarize(df);ep.to_csv(out/'seed_episodes.csv',index=False)
    metrics=b.METRICS+['fp','pred','truth']
    avg=ep.groupby(['episode','horizon','task','region','method'])[metrics].mean().reset_index()
    avg.to_csv(out/'episodes.csv',index=False)
    summary=avg.groupby(['horizon','task','region','method'])[metrics].mean()
    summary.to_csv(out/'summary.csv')
    primary=summary.xs((2.,'perimeter','historical_only'),level=('horizon','task','region'))
    print('\n2s historical-only perimeter; equal episode means, seed-averaged')
    print(primary.round(4).to_string())
    print('\nFull-grid Dice')
    print(summary.xs(('perimeter','full'),level=('task','region')).dice.unstack('method').round(4).to_string())
    pairs=[('precision','control'),('precision','frozen'),('control','frozen'),
           ('frozen_calibrated','frozen'),('control_calibrated','control'),
           ('precision_calibrated','precision'),('precision_calibrated','control_calibrated'),
           ('precision_calibrated','frozen')]
    rng=np.random.default_rng(6101);comparisons=[]
    for (h,task,region),g in avg.groupby(['horizon','task','region']):
        for metric in b.METRICS+['fp']:
            p=g.pivot(index='episode',columns='method',values=metric)
            for k,ref in pairs:
                delta=(p[ref]-p[k] if metric=='fp' else p[k]-p[ref]).dropna().to_numpy()
                if metric!='fp':delta=delta*100
                n=len(delta)
                if not n:continue
                lo,hi=np.percentile(delta[rng.integers(0,n,(5000,n))].mean(1),[2.5,97.5])
                comparisons.append(dict(horizon=h,task=task,region=region,metric=metric,method=k,reference=ref,
                                        episodes=n,wins=int((delta>0).sum()),gain=delta.mean(),low=lo,high=hi,
                                        units='cells_reduced' if metric=='fp' else 'percentage_points'))
    con=pd.DataFrame(comparisons);con.to_csv(out/'paired.csv',index=False)
    print('\nPRIMARY: 2s historical-only Dice, precision vs control, both threshold 0')
    print(con[(con.horizon==2)&(con.task=='perimeter')&(con.region=='historical_only')&
              (con.metric.isin(['dice','precision','recall','fp']))].round(4).to_string(index=False))
    print('Thresholds selected on TRAIN only. Bootstrap descriptive; development episodes only.')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True,help='Completed V60B run (not V56A)')
    ap.add_argument('--epochs',type=int,default=4);ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--lr',type=float,default=.0003);ap.add_argument('--smoke',action='store_true');ap.add_argument('--cpu',action='store_true')
    args=ap.parse_args()
    if min(args.epochs,args.batch_size)<1 or not 0<args.lr<.1:ap.error('Invalid training settings')
    if args.smoke:args.epochs=1
    a.self_test();check_loss()
    device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    if device=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    run=args.run.resolve()
    tr,va,seeds,motion,cal,expected,ref,hashes=load_source(run,args,device)
    if args.smoke:tr=tr.iloc[:1]
    out=run/('v61a_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    print('Device',device,'Output',out,'Seeds',seeds,flush=True)
    (out/'protocol.json').write_text(json.dumps(dict(args=vars(args),seeds=seeds,source_sha256=hashes,
        primary='2s historical-only Dice precision vs control fixed logit threshold 0',
        loss='replace smoothed Dice with Tversky, FP weight .70; all other terms identical',
        budget=1024,motion='saved V60B residual coefficients, frozen',threshold_grid=THRESHOLDS,
        threshold_selection='training only, 2s historical Dice, recall >=90% of threshold 0 in both full and historical supports',
        data='native training/development only, privileged past pose and future logged controls'),default=str,indent=2))
    pd.concat([tr,va]).to_csv(out/'split.csv',index=False)
    train_data=prepare(tr,cal,motion,args.smoke);val_data=prepare(va,cal,motion,args.smoke)
    tk=[r[3] for r in train_data];vk=[r[3] for r in val_data]
    if len(tk)!=len(set(tk)) or len(vk)!=len(set(vk)) or ({k[0] for k in tk}&{k[0] for k in vk}):
        raise ValueError('Duplicate or overlapping windows')
    if not set(vk)<=expected or (not args.smoke and set(vk)!=expected):raise ValueError('Development coverage mismatch')
    audit(val_data,ref,seeds,args.batch_size)
    print('Windows',len(tk),len(vk),flush=True)
    rows=[];calibration=[];drift=0.;cell_drift=0
    for seed in seeds:
        nets=init_nets(run,seed,device)
        folder=out/f'seed_{seed}';folder.mkdir()
        train(train_data,nets,seed,device,args,folder)
        thresholds={}
        for name,net in nets.items():
            threshold,g,note=choose_threshold(train_data,net,device,args.batch_size)
            thresholds[name]=threshold
            g.to_csv(folder/f'train_threshold_{name}.csv',index=False)
            calibration.append(dict(seed=seed,method=name,logit_threshold=threshold,
                                    sigmoid_threshold=float(1/(1+np.exp(-threshold))),note=note))
        (folder/'thresholds.json').write_text(json.dumps(thresholds,indent=2))
        pd.DataFrame(calibration).to_csv(out/'thresholds.csv',index=False)
        print('Train-only thresholds',seed,thresholds,flush=True)
        rr,dd,cc=evaluate(val_data,nets,thresholds,seed,device,args.batch_size,ref)
        rows.extend(rr);drift=max(drift,dd);cell_drift=max(cell_drift,cc);del nets
    report(rows,out)
    print('Frozen V60B replay max Dice drift',drift,'max count drift',cell_drift)
    if drift>1e-7 or cell_drift:print('WARNING: compare same-run baselines; replay differs.')
    if any(a.sha(p)!=h for p,h in hashes.items()):raise ValueError('Protected source changed')
    print('Integrity passed. Development only. Saved',out)

if __name__=='__main__':main()
