"""DWD V62C: explicitly supervised forward local boundary routing.
Run against a completed V61A directory. Reuses the frozen V60B compact Fourier
backbone, motion model and native train/development split. No test access.
All arms use the same initialization, training batches and reconstruction loss.
Only supervised adds nearest-boundary routing CE on TRAIN targets.
Primary: 2s historical-only Dice, supervised vs routing_control, threshold 0.
Relative logits are centered on the saved V61A frozen calibration threshold.
Valid/target/support masks are NOT passed to the predictor.
"""
import argparse
import copy
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
import torch
from torch import nn
import torch.nn.functional as F

# Each route is a SOURCE -> DESTINATION shift in raster (row, column).
# The BEV grid is 5 cm/cell. Radius 2 cells = 10 cm.
OFFSETS = [(0, 0)] + [(dy, dx) for dy in range(-2, 3)
                      for dx in range(-2, 3)
                      if 0 < dy*dy+dx*dx <= 4]
N = len(OFFSETS)
IGNORE = -100
ARMS = ('residual', 'routing_control', 'supervised')
THRESHOLDS = (-3., -2., -1.5, -1., -.75, -.5, -.25, 0., .25, .5, .75, 1., 1.5, 2.)
GUARD = .90

def shift(t, dy, dx):
    """No wraparound: shift evidence forward by (dy, dx), dropping off-grid."""
    h,w=t.shape[-2:]
    a=F.pad(t,(max(dx,0),max(-dx,0),max(dy,0),max(-dy,0)))
    y=max(-dy,0); x=max(-dx,0)
    return a[...,y:y+h,x:x+w]

def splat(prob,route):
    """Differentiable noisy-OR at the destination, merging duplicate arrivals."""
    terms=[]
    for k,(dy,dx) in enumerate(OFFSETS):
        mass=shift(prob*route[:,k:k+1],dy,dx)
        terms.append(torch.log1p(-mass.clamp(0.,1.-1e-6)))
    return -torch.expm1(torch.stack(terms,0).sum(0))

class Head(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(c,32,3,padding=1),nn.GroupNorm(4,32),
                               nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),
                               nn.Conv2d(32,N+1,3,padding=1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        bias=torch.zeros(1,N,1,1);bias[:,0]=6.
        self.register_buffer('identity_bias',bias)
    def forward(self,x,u,z,threshold,mode):
        a=u.flatten(1)[:,:,None,None].expand(-1,-1,*z.shape[-2:])
        q=self.net(torch.cat([x,z,a],1))
        base=z[:,:1]-threshold
        if mode=='residual':
            # All output channels participate, equal trainable parameter count.
            return base+q.sum(1,keepdim=True)/(N+1)**.5, None
        route_logits=q[:,:N]+self.identity_bias
        source=(base+q[:,N:]).sigmoid()
        p=splat(source,route_logits.softmax(1))
        return torch.logit(p.clamp(1e-6,1.-1e-6)),route_logits

def labels(z,y,threshold):
    """TRAIN-only targets: nearest valid true boundary to a predicted source.
    Non-source or distant source -> IGNORE. This does not use truth at inference.
    EDT ties are deterministic; many-to-one targets are allowed.
    """
    targets=np.full(z.shape[-2:],IGNORE,dtype=np.int8)
    valid=y[2]>0
    truth=(y[0]>0)&valid
    source=(z[0]>=threshold)&valid
    if not truth.any() or not source.any(): return targets
    dist,nearest=ndi.distance_transform_edt(~truth,return_indices=True)
    r,c=np.nonzero(source&(dist<=2.+1e-8))
    dy=nearest[0,r,c]-r; dx=nearest[1,r,c]-c
    for k,(a,b) in enumerate(OFFSETS):
        take=(dy==a)&(dx==b)
        targets[r[take],c[take]]=k
    if np.count_nonzero(targets!=IGNORE)!=len(r):
        raise ValueError('Routing label outside declared radius')
    return targets

def objective(logits,y):
    m=(y[:,2:3]>0).float()
    t=(y[:,:1]>0).float()
    p=logits.sigmoid()
    bce=F.binary_cross_entropy_with_logits(logits,t,reduction='none')
    bce=(bce*(1+7*t)*m).sum()/m.sum().clamp_min(1)
    tp=(p*t*m).sum((1,2,3)); truth=(t*m).sum((1,2,3))
    pred=(p*m).sum((1,2,3))
    dice=1-((2*tp+1)/(pred+truth+1)).mean()
    # Same recall pressure for ALL three arms; not part of the CE ablation.
    recall=torch.where(truth>0,1-tp/truth.clamp_min(1),torch.zeros_like(tp)).mean()
    return bce+dice+.25*recall

def route_loss(logits,target):
    valid=target!=IGNORE
    if not valid.any(): return logits.sum()*0.
    return F.cross_entropy(logits,target,ignore_index=IGNORE,reduction='sum')/valid.sum()

def self_test():
    assert N==13
    a=torch.zeros(1,1,9,9); a[0,0,3,4]=.8
    for k,(dy,dx) in enumerate(OFFSETS):
        r=torch.zeros(1,N,9,9);r[:,k]=1
        p=splat(a,r)
        assert torch.isclose(p[0,0,3+dy,4+dx],torch.tensor(.8))
        assert torch.isclose(p.sum(),torch.tensor(.8))
    a.zero_();a[0,0,0,0]=.9
    assert shift(a,-1,0).sum()==0 and shift(a,0,-1).sum()==0
    z=np.full((1,9,9),-10.,np.float32);z[0,2,3]=5.
    y=np.zeros((4,9,9),np.float32);y[2]=1;y[0,3,4]=1
    t=labels(z,y,.5)
    assert t[2,3]==OFFSETS.index((1,1)) and (t!=IGNORE).sum()==1
    y[2,3,4]=0;assert (labels(z,y,.5)==IGNORE).all()
    # Known two-source merge; noisy-OR produces .75, not a duplicated value >1.
    a.zero_();a[0,0,4,3]=a[0,0,4,5]=.5
    r=torch.zeros(1,N,9,9);r[:,0]=1
    for col,dx in ((3,1),(5,-1)):
        r[0,:,4,col]=0;r[0,OFFSETS.index((0,dx)),4,col]=1
    assert torch.isclose(splat(a,r)[0,0,4,4],torch.tensor(.75))
    x=torch.randn(2,5,12,12);u=torch.randn(2,4);z=torch.randn(2,3,12,12)
    y=torch.zeros(2,4,12,12);y[:,2]=1;y[:,0,4,:]=1;y[:,2,-1]=0
    t=torch.full((2,12,12),IGNORE,dtype=torch.long);t[:,4,3]=OFFSETS.index((0,1))
    for arm in ARMS:
        net=Head(12);p,r=net(x,u,z,.5,arm)
        loss=objective(p,y)
        if arm=='supervised':loss=loss+.15*route_loss(r,t)
        loss.backward()
        assert torch.isfinite(loss) and all(q.grad is not None and torch.isfinite(q.grad).all() for q in net.parameters())
        if arm=='residual':assert torch.equal(p,z[:,:1]-.5)
        else:assert (r.argmax(1)==0).all()
    q=torch.randn(1,1,4,4,requires_grad=True);target=torch.zeros(1,4,4,4)
    target[:,2,:2]=1;objective(q,target).backward();assert torch.count_nonzero(q.grad[:,:,2:])==0
    print('Forward routing, direction, collision merge, labels, gradient and mask tests passed',flush=True)

@torch.no_grad()
def cache_logits(v,data,base,device,bs,threshold,train=False):
    chunks=[]; targets=[]
    for i in range(0,len(data),bs):
        ids=range(i,min(i+bs,len(data)))
        x,u,y=v.batch(data,ids,device)
        z=base(x,u).cpu().numpy()
        if not np.isfinite(z).all():raise ValueError('Nonfinite backbone outputs')
        chunks.append(z)
        if train:
            targets.extend(labels(z[j],data[k][2],threshold) for j,k in enumerate(ids))
    return np.concatenate(chunks),np.stack(targets) if train else None

def fit(v,data,zs,ts,nets,seed,device,args,out,threshold):
    rng=np.random.default_rng(seed)
    opts={k:torch.optim.AdamW(net.parameters(),lr=args.lr) for k,net in nets.items()}
    logs=[]
    for epoch in range(args.epochs):
        order=rng.permutation(len(data));total=dict.fromkeys(ARMS,0.)
        aux=dict.fromkeys(('routing_control','supervised'),0.)
        for start in range(0,len(order),args.batch_size):
            ids=order[start:start+args.batch_size]
            x,u,y=v.batch(data,ids,device)
            z=torch.from_numpy(zs[ids]).to(device)
            target=torch.from_numpy(ts[ids]).long().to(device)
            for k,net in nets.items():
                net.train();opt=opts[k];opt.zero_grad(set_to_none=True)
                p,r=net(x,u,z,threshold,k)
                recon=objective(p,y)
                ce=route_loss(r,target) if r is not None else None
                loss=recon+(args.route_weight*ce if k=='supervised' else 0.)
                if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                total[k]+=recon.item()*len(ids)
                if ce is not None:aux[k]+=ce.item()*len(ids)
        row=dict(seed=seed,epoch=epoch+1,**{k:t/len(data) for k,t in total.items()},
                 **{k+'_route_ce':t/len(data) for k,t in aux.items()})
        print(row,flush=True);logs.append(row)
        pd.DataFrame(logs).to_csv(out/'loss.csv',index=False)
        tmp=out/'pending.pt';torch.save({k:n.state_dict() for k,n in nets.items()},tmp)
        tmp.replace(out/'heads.pt')

@torch.no_grad()
def get_predictions(nets,x,u,z,threshold):
    p={'calibrated':z[:,:1]-threshold}
    routes={}
    for k,net in nets.items():
        net.eval();p[k],r=net(x,u,z,threshold,k)
        if r is not None:routes[k]=r
    return p,routes

@torch.no_grad()
def calibrate(v,data,zs,nets,threshold,device,bs,out):
    """Guard against recall loss using ONLY 2s training episodes."""
    ids=[i for i,r in enumerate(data) if r[3][3]==2.]
    if not ids:raise ValueError('No 2s training windows for threshold audit')
    rows=[]
    for start in range(0,len(ids),bs):
        ii=ids[start:start+bs]
        x,u,y,masks=v.batch(data,ii,device,True)
        z=torch.from_numpy(zs[ii]).to(device)
        pred,_=get_predictions(nets,x,u,z,threshold)
        truth=y[:,0].cpu().numpy()>0
        for k,p in pred.items():
            p=p[:,0].cpu().numpy()
            for t in ((0.,) if k=='calibrated' else THRESHOLDS):
                binary=p>=t
                for j,i in enumerate(ii):
                    for reg in ('full','historical_only'):
                        mask=masks[reg][j];actual=truth[j]&mask;guess=binary[j]&mask
                        rows.append(dict(method=k,threshold=t,episode=data[i][3][0],region=reg,
                                         tp=int((actual&guess).sum()),pred=int(guess.sum()),truth=int(actual.sum())))
    tab=pd.DataFrame(rows)
    ep=tab.groupby(['method','threshold','episode','region'])[['tp','pred','truth']].sum().reset_index()
    ep=ep[ep.truth>0].copy()
    ep['recall']=ep.tp/ep.truth;ep['dice']=2*ep.tp/(ep.pred+ep.truth)
    g=ep.groupby(['method','threshold','region'])[['dice','recall']].mean()
    g.to_csv(out/'train_threshold_grid.csv')
    baseline=g.loc[('calibrated',0.)]
    picked={}; details=[]
    for k in ARMS:
        candidates=[]
        for t in THRESHOLDS:
            try: q=g.loc[(k,t)]
            except KeyError:continue
            if not {'full','historical_only'}<=set(q.index) or not {'full','historical_only'}<=set(baseline.index):continue
            eligible=bool((q.recall.loc[baseline.index]>=GUARD*baseline.recall-1e-9).all())
            margin=float((q.recall.loc[baseline.index]-GUARD*baseline.recall).min())
            score=float(q.loc['historical_only','dice'])
            candidates.append((t,score,margin,eligible))
        eligible=[c for c in candidates if c[3]]
        if eligible:
            choice=max(eligible,key=lambda w:(w[1],-abs(w[0]),-w[0]))
        elif candidates:
            choice=max(candidates,key=lambda w:(w[2],w[1],-abs(w[0])))
        else:
            choice=(0.,float('nan'),float('nan'),False)
        picked[k]=float(choice[0])
        details.append(dict(method=k,relative_logit_threshold=choice[0],train_dice=choice[1],
                            recall_guard_passed=choice[3],recall_margin=choice[2]))
    pd.DataFrame(details).to_csv(out/'thresholds.csv',index=False)
    (out/'thresholds.json').write_text(json.dumps(picked,indent=2))
    print('Train-only recall-guarded thresholds',details,flush=True)
    return picked

@torch.no_grad()
def evaluate(v,data,zs,nets,threshold,picked,seed,device,bs,prior):
    rows=[];route_rows=[];drift=0
    for start in range(0,len(data),bs):
        ids=list(range(start,min(start+bs,len(data))))
        x,u,y,masks=v.batch(data,ids,device,True)
        z=torch.from_numpy(zs[ids]).to(device)
        preds,routes=get_predictions(nets,x,u,z,threshold)
        if not all(torch.isfinite(p).all() for p in preds.values()):raise ValueError('Nonfinite prediction')
        yy=y.cpu().numpy()
        pp={k:p[:,0].cpu().numpy() for k,p in preds.items()}
        rr={k:r.argmax(1).cpu().numpy() for k,r in routes.items()}
        for j,i in enumerate(ids):
            sig,anchor,target,h=data[i][3]
            truth=yy[j,0]>0
            meta=dict(seed=seed,episode=sig,anchor=anchor,target=target,horizon=h,task='perimeter')
            for k,p in pp.items():
                modes=[(k,0.)]
                if k in picked:modes.append((k+'_guarded',picked[k]))
                for name,t in modes:
                    pred=p[j]>=t
                    for reg,m in masks.items():
                        c=v.b.counts(pred,truth,m[j])
                        rows.append(dict(**meta,method=name,region=reg,**c))
                        if name=='calibrated':
                            old=prior.loc[(seed,sig,anchor,target,h,reg)]
                            if int(old.truth)!=c['truth'] or int(old.valid_cells)!=c['valid_cells']:
                                raise ValueError('Frozen calibration truth/support drift')
                            drift=max(drift,abs(int(old.pred)-c['pred']),abs(int(old.tp)-c['tp']))
            # Diagnostic only, after prediction: unseen truth is never in model inputs.
            targets=labels(zs[i],yy[j],threshold)
            valid=targets!=IGNORE
            for k,r in rr.items():
                if valid.any():
                    true_route=targets[valid].astype(int); pred_route=r[j][valid]
                    dis=np.array(OFFSETS)[pred_route]-np.array(OFFSETS)[true_route]
                    route_rows.append(dict(**meta,method=k,n=len(true_route),
                        correct=int((pred_route==true_route).sum()),
                        endpoint_error_cm_sum=float(np.linalg.norm(dis,axis=1).sum()*5),
                        move_targets=int((true_route!=0).sum()),
                        move_correct=int(((pred_route==true_route)&(true_route!=0)).sum())))
    return rows,route_rows,drift

def report(v,rows,route_rows,out):
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False)
    ep=v.b.summarize(df);ep.to_csv(out/'seed_episodes.csv',index=False)
    metrics=v.b.METRICS+['fp','pred','truth']
    avg=ep.groupby(['episode','horizon','task','region','method'])[metrics].mean().reset_index()
    avg.to_csv(out/'episodes.csv',index=False)
    s=avg.groupby(['horizon','task','region','method'])[metrics].mean()
    s.to_csv(out/'summary.csv')
    print('\n2s historical-only; equal episode means, averaged seeds')
    print(s.xs((2.,'perimeter','historical_only'),level=('horizon','task','region')).round(4).to_string())
    print('\nFull-grid Dice')
    print(s.xs(('perimeter','full'),level=('task','region')).dice.unstack('method').round(4).to_string())
    pairs=[('supervised','routing_control'),('supervised','calibrated'),('routing_control','calibrated'),
           ('supervised','residual'),('residual','calibrated'),
           ('supervised_guarded','routing_control_guarded'),('supervised_guarded','calibrated'),
           ('routing_control_guarded','calibrated'),('residual_guarded','calibrated')]
    rng=np.random.default_rng(6203);results=[]
    for (h,task,reg),g in avg.groupby(['horizon','task','region']):
        for metric in metrics:
            p=g.pivot(index='episode',columns='method',values=metric)
            for k,r in pairs:
                d=(p[r]-p[k] if metric=='fp' else p[k]-p[r]).dropna().to_numpy(copy=True)
                if metric in v.b.METRICS:d=d*100
                n=len(d)
                if not n:continue
                lo,hi=np.percentile(d[rng.integers(n,size=(5000,n))].mean(1),[2.5,97.5])
                results.append(dict(horizon=h,task=task,region=reg,metric=metric,method=k,reference=r,
                    episodes=n,wins=int((d>0).sum()),gain=d.mean(),low=lo,high=hi,
                    units='pp' if metric in v.b.METRICS else ('cells_reduced' if metric=='fp' else 'cells')))
    paired=pd.DataFrame(results);paired.to_csv(out/'paired.csv',index=False)
    print('\nPRIMARY: supervised vs routing_control, fixed threshold, 2s historical-only Dice')
    print(paired[(paired.horizon==2)&(paired.region=='historical_only')&
                 (paired.metric=='dice')].round(4).to_string(index=False))
    if route_rows:
        rt=pd.DataFrame(route_rows);rt.to_csv(out/'routing_diagnostic_windows.csv',index=False)
        g=rt.groupby(['seed','episode','horizon','method'])[['n','correct','endpoint_error_cm_sum','move_targets','move_correct']].sum()
        g['route_accuracy']=g.correct/g.n
        g['endpoint_error_cm']=g.endpoint_error_cm_sum/g.n
        g['nonzero_route_accuracy']=g.move_correct/g.move_targets.replace(0,np.nan)
        g.to_csv(out/'routing_diagnostic_episodes.csv')
        z=g.groupby(['episode','horizon','method'])[['route_accuracy','endpoint_error_cm','nonzero_route_accuracy']].mean().groupby(['horizon','method']).mean()
        z.to_csv(out/'routing_diagnostic.csv')
        print('\nRoute diagnostics (truth used for scoring only; NOT deployable labels)')
        print(z.round(4).to_string())

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,help='Completed V61A output')
    ap.add_argument('--smoke',action='store_true');ap.add_argument('--cpu',action='store_true')
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--epochs',type=int,default=8)
    ap.add_argument('--lr',type=float,default=.0003)
    ap.add_argument('--route-weight',type=float,default=.15)
    args=ap.parse_args()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    self_test()
    if args.self_test:return
    if args.run is None or min(args.batch_size,args.epochs)<1 or not 0<args.lr<.1 or not 0<args.route_weight<=2:
        ap.error('Specify completed --run and valid training parameters')
    import dwd_v61a as v
    source=args.run.resolve();run=source.parent
    cfg=json.loads((source/'protocol.json').read_text())
    if cfg['args'].get('smoke') or cfg.get('budget')!=1024 or set(cfg['seeds'])!={56,57,58}:
        raise ValueError('Complete three-seed V61A run required')
    if args.smoke:args.epochs=1
    device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    v.a.self_test()
    tr,va,seeds,motion,cal,expected,ref,hashes=v.load_source(run,args,device)
    cols=['sha256','role','group','family','path','status']
    split=pd.read_csv(source/'split.csv',dtype=str,keep_default_na=False)
    parent=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    if not split[cols].sort_values('sha256').reset_index(drop=True).equals(parent[cols].sort_values('sha256').reset_index(drop=True)):
        raise ValueError('V61A split mismatches V60B')
    if any(cfg.get('source_sha256',{}).get(p)!=h for p,h in hashes.items()):
        raise ValueError('Protected V61A source lineage changed')
    files=[source/'protocol.json',source/'split.csv',source/'windows.csv']+[source/f'seed_{s}'/'thresholds.json' for s in seeds]
    hashes.update({str(p):v.a.sha(p) for p in files})
    prior=pd.read_csv(source/'windows.csv')
    prior=prior[(prior.method=='frozen_calibrated')&(prior.task=='perimeter')&prior.seed.isin(seeds)]
    prior=prior.set_index(['seed','episode','anchor','target','horizon','region'])
    if not prior.index.is_unique:raise ValueError('Duplicate reference keys')
    if args.smoke:tr=tr.iloc[:1]
    out=source/('v62c_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    protocol=dict(args=vars(args),seeds=seeds,budget=1024,source_sha256=hashes,
        primary='2s historical-only Dice: supervised vs routing_control; fixed relative logit threshold 0',
        offsets=OFFSETS,cell_cm=5,route_weight=args.route_weight,
        loss='common weighted BCE + Dice + recall; supervised only adds nearest-target route CE',
        guards='secondary train-only 2s threshold search, >=90% frozen recall on full and historical regions',
        scope='development only; privileged historical simulator pose and logged future commands; not autonomous rollout',
        mask_policy='validity masks only used in training loss, labels, scoring; no target or mask input',
        status='running')
    (out/'protocol.json').write_text(json.dumps(protocol,default=str,indent=2))
    pd.concat([tr,va]).to_csv(out/'split.csv',index=False)
    print('Device',device,'Output',out,'Seeds',seeds,flush=True)
    train=v.prepare(tr,cal,motion,args.smoke);val=v.prepare(va,cal,motion,args.smoke)
    tk=[r[3] for r in train];vk=[r[3] for r in val]
    if len(tk)!=len(set(tk)) or len(vk)!=len(set(vk)) or ({k[0] for k in tk}&{k[0] for k in vk}):
        raise ValueError('Window overlap or duplicate')
    if not set(vk)<=expected or (not args.smoke and set(vk)!=expected):raise ValueError('Development window mismatch')
    v.audit(val,ref,seeds,args.batch_size)
    print('Windows',len(train),len(val),flush=True)
    rows=[];route_rows=[];drift=0
    for seed in seeds:
        torch.manual_seed(seed)
        base=v.init_nets(run,seed,device)['frozen'].eval().requires_grad_(False)
        threshold=float(json.loads((source/f'seed_{seed}'/'thresholds.json').read_text())['frozen'])
        if not np.isfinite(threshold):raise ValueError('Invalid source threshold')
        print('Caching frozen backbone',seed,flush=True)
        tz,targets=cache_logits(v,train,base,device,args.batch_size,threshold,True)
        vz,_=cache_logits(v,val,base,device,args.batch_size,threshold)
        del base
        x,u,y=v.batch(train,[0],device)
        first=Head(x.shape[1]+tz.shape[1]+u.flatten(1).shape[1]).to(device)
        nets={k:copy.deepcopy(first) for k in ARMS};del first
        labels_hist=np.bincount(targets[targets!=IGNORE].astype(np.int64),minlength=N)
        print('Seed',seed,'parameters',{k:sum(p.numel() for p in n.parameters()) for k,n in nets.items()},
              'train route labels',labels_hist.tolist(),flush=True)
        if not labels_hist[1:].sum():raise ValueError('No nonzero training displacements')
        folder=out/f'seed_{seed}';folder.mkdir()
        (folder/'route_labels.json').write_text(json.dumps(dict(offsets=OFFSETS,counts=labels_hist.tolist(),source_threshold=threshold),indent=2))
        fit(v,train,tz,targets,nets,seed,device,args,folder,threshold)
        picked=calibrate(v,train,tz,nets,threshold,device,args.batch_size,folder)
        # Do not condition training, threshold selection, or architecture on these scores.
        rs,ds,d=evaluate(v,val,vz,nets,threshold,picked,seed,device,args.batch_size,prior)
        rows.extend(rs);route_rows.extend(ds);drift=max(drift,d)
        pd.DataFrame(rs).to_csv(folder/'windows.csv',index=False)
        del tz,vz,targets,nets
    report(v,rows,route_rows,out)
    if any(v.a.sha(p)!=h for p,h in hashes.items()):raise ValueError('Protected source changed')
    print('Frozen calibrated replay max count drift',drift)
    if drift:print('WARNING: historical replay differs. Compare same-run arms only.')
    protocol.update(status='complete',frozen_count_drift=drift)
    (out/'protocol.json').write_text(json.dumps(protocol,default=str,indent=2))
    print('Integrity passed. Development only. Saved',out)

if __name__=='__main__':main()
