"""V56A: matched training test of historical geometry.
Requires original dwd_v52.py, dwd_v54a.py, dwd_v51_fix.py.
V55-compatible current-only input and historical-support masks, with both
conditions trained from scratch using identical models, seeds, batches, epochs
and loss. Default architecture is V52; --arch v54 uses V54A's identical
ordered-memory module for both conditions. No old checkpoint is modified.
Historical-only support is a proxy based on past observations, not true occlusion.
Primary: 2 s perimeter Dice on historical-only support, equal episode weighting
of pooled cell counts. V55-compatible target-present window Dice also reported.
Future logged action commands are conditioning inputs, not future geometry.
"""
import argparse, copy, json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import dwd_v54a as a
w=a.w
METHODS=('history','current')
REGIONS=('full','current_support','historical_only','unsupported')
SEEDS=(56,57,58)

def cache_current(items):
    # Cache only the extra distance channel, not another copy of every input.
    out=[]
    for x,u,y,h,key in items:
        q=x[0]>0
        out.append((x,u,y,h,key,np.exp(-w.dist(q)/3).astype('f')))
    return out

def batch_inputs(batch,device):
    x,u,y,h=a.pack(batch,device)
    fresh=torch.from_numpy(np.stack([r[5] for r in batch])).to(device)
    current=(x[:,0]>0).float()
    xc=torch.stack([current,current,current/6,current,fresh],dim=1)
    hc=torch.zeros_like(h)
    hc[:,-1]=F.max_pool2d(current[:,None],2,2)[:,0].to(h.dtype)
    return x,xc,u,y,h,hc

def audit_current(batch,device):
    x,xc,u,y,h,hc=batch_inputs(batch,device)
    q=x[:,0]>0
    assert torch.equal(xc[:,0],q.float()) and torch.equal(xc[:,1],q.float())
    assert torch.equal(xc[:,2],q.float()/6) and torch.equal(xc[:,3],q.float())
    assert torch.count_nonzero(hc[:,:-1]).item()==0
    # Change all historical channels/bands and targets, leaving current fixed.
    altered=[]
    for x0,u0,y0,h0,key,dc in batch:
        newx=x0.copy()
        newx[1:]=1-newx[1:]
        altered.append((newx,u0,1-y0,6-h0,key,dc))
    _,xc2,u2,_,_,hc2=batch_inputs(altered,device)
    if not (torch.equal(xc,xc2) and torch.equal(u,u2) and torch.equal(hc,hc2)):
        raise ValueError('Historical or target leakage through current-only inputs')
    print('Current-only and target-separation audit passed',flush=True)

def models(seed,arch,device):
    torch.manual_seed(seed)
    base=w.Spatial()
    if arch=='v54':base=a.SpatialMemory(base)
    first=base.to(device)
    second=copy.deepcopy(first)
    for (n,p),(m,q) in zip(first.named_parameters(),second.named_parameters()):
        if n!=m or not torch.equal(p,q):raise ValueError('Initial parameters differ')
    return {'history':first,'current':second}

def forward(model,arch,x,u,h):
    return model(x,u) if arch=='v52' else model(x,u,h,True)

def train(data,nets,args,seed,device,out):
    rng=np.random.default_rng(seed)
    opts={k:torch.optim.AdamW(m.parameters(),lr=args.lr) for k,m in nets.items()}
    history=[]
    for epoch in range(args.epochs):
        order=rng.permutation(len(data))
        totals=dict.fromkeys(METHODS,0.)
        for start in range(0,len(order),args.batch_size):
            x,xc,u,y,h,hc=batch_inputs([data[i] for i in order[start:start+args.batch_size]],device)
            for name,m in nets.items():
                m.train()
                opt=opts[name]
                opt.zero_grad(set_to_none=True)
                z=forward(m,args.arch,x if name=='history' else xc,u,h if name=='history' else hc)
                loss=a.objective(z,y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
                opt.step()
                totals[name]+=float(loss.detach())*len(x)
        row={'seed':seed,'epoch':epoch+1,**{k:totals[k]/len(data) for k in METHODS}}
        history.append(row)
        print(row,flush=True)
        pd.DataFrame(history).to_csv(out/'loss.csv',index=False)
        tmp=out/'pending.pt'
        torch.save({k:m.state_dict() for k,m in nets.items()},tmp)
        tmp.replace(out/'matched.pt')

def region_masks(x,valid):
    current=F.max_pool2d((x[:,0:1]>0).float(),5,1,2)[:,0].cpu().numpy()>0
    history=F.max_pool2d((x[:,1:2]>0).float(),5,1,2)[:,0].cpu().numpy()>0
    if np.any(current&~history):raise ValueError('Current support outside cumulative support')
    masks={'full':valid,'current_support':valid&current,
           'historical_only':valid&history&~current,'unsupported':valid&~history&~current}
    if not np.array_equal(masks['current_support']|masks['historical_only']|masks['unsupported'],valid):
        raise ValueError('Support partition mismatch')
    return masks

def counts(p,t,m):
    p=p&m;t=t&m
    npred=int(p.sum());nt=int(t.sum());tp=int((p&t).sum())
    # Tolerant matches stay inside the same evaluation mask.
    near_p=int((p&(w.dist(t)<=2)).sum()) if nt and npred else 0
    near_t=int((t&(w.dist(p)<=2)).sum()) if nt and npred else 0
    return dict(tp=tp,pred=npred,truth=nt,near_p=near_p,near_t=near_t,
                fn=nt-tp,fp=npred-tp,valid_cells=int(m.sum()),
                empty_truth_fp=npred if nt==0 else 0,
                v55_window_dice=2*tp/(npred+nt) if nt else np.nan)

@torch.inference_mode()
def evaluate(data,nets,args,seed,device,out,expected):
    for m in nets.values():m.eval()
    rows=[];seen=set();gallery=[]
    print('Validation',len(data),'windows, seed',seed,flush=True)
    for start in range(0,len(data),args.batch_size):
        batch=data[start:start+args.batch_size]
        x,xc,u,y,h,hc=batch_inputs(batch,device)
        z={k:forward(m,args.arch,x if k=='history' else xc,u,h if k=='history' else hc).cpu().numpy()
           for k,m in nets.items()}
        if not all(np.isfinite(q).all() for q in z.values()):raise ValueError('Nonfinite predictions')
        valid=np.stack([r[2][2]>0 for r in batch])
        masks=region_masks(x,valid)
        for i,r in enumerate(batch):
            _,_,label,_,key,_=r
            sig,anchor,target,horizon=key
            if key in seen or key not in expected:raise ValueError('Validation window mismatch '+str(key))
            seen.add(key)
            meta=dict(seed=seed,episode=sig,anchor=anchor,target=target,horizon=horizon)
            t,road=label[:2].astype(bool)
            for name in METHODS:
                p=z[name][i,0]>=0
                for region,mask in masks.items():
                    rows.append(dict(**meta,task='perimeter',region=region,method=name,**counts(p,t,mask[i])))
                rows.append(dict(**meta,task='road',region='full',method=name,
                                 **counts(z[name][i,1]>=0,road,valid[i])))
            # One example per horizon for the first few episodes, no selection
            # by performance. Full window tables are always saved.
            if args.gallery and sum(horizon==s for s,_ in gallery)<5:
                panels=[('Current projected',r[0][0]>0),('All-history projected',r[0][1]>0),
                        ('Trained current-only',z['current'][i,0]>=0),('Trained with history',z['history'][i,0]>=0),
                        ('Actual perimeter',t)]
                name=w.picture(out,len(gallery),f'Seed {seed} {sig[:10]} frame {anchor} +{horizon:g}s',panels,t,valid[i])
                gallery.append((horizon,name))
    if not seen or (not args.smoke and seen!=expected):raise ValueError('Incomplete validation coverage')
    if gallery:
        page=out/'index.html'
        page.write_text('<!doctype html><meta charset=utf-8><title>V56A</title><style>body{max-width:1280px;margin:auto;font:16px system-ui}img{width:100%}</style><h1>V56A / Matched memory comparison</h1>'+
                        ''.join(f'<h3>{s:g}s</h3><img loading="lazy" src="{p}">' for s,p in sorted(gallery)),encoding='utf-8')
    df=pd.DataFrame(rows)
    df.to_csv(out/'windows.csv',index=False)
    return df

KEYS=['seed','episode','horizon','task','region','method']
SUMS=['tp','pred','truth','near_p','near_t','fn','fp','valid_cells','empty_truth_fp']
METRICS=['dice','recall','precision','f1_10cm','v55_window_dice']
def summarize(windows):
    grouped=windows.groupby(KEYS)
    ep=grouped[SUMS].sum()
    ep['windows']=grouped.size()
    ep['positive_windows']=grouped.v55_window_dice.count()
    ep['v55_window_dice']=grouped.v55_window_dice.mean()
    ep['dice']=2*ep.tp/(ep.pred+ep.truth).replace(0,np.nan)
    ep['recall']=ep.tp/ep.truth.replace(0,np.nan)
    ep['precision']=ep.tp/ep.pred.replace(0,np.nan)
    pr=ep.near_p/ep.pred.replace(0,np.nan)
    rec=ep.near_t/ep.truth.replace(0,np.nan)
    ep['f1_10cm']=np.where(ep.truth>0,np.where((pr.fillna(0)+rec.fillna(0))>0,2*pr.fillna(0)*rec.fillna(0)/(pr.fillna(0)+rec.fillna(0)).replace(0,np.nan),0),np.nan)
    # Both models share the same target; only target-positive episodes enter
    # recall/Dice comparisons. Empty-target false positives remain in counts.
    ep.loc[ep.truth==0,['dice','recall','f1_10cm']]=np.nan
    # No predictions in a target-positive episode means zero precision.
    ep.loc[(ep.pred==0)&(ep.truth>0),'precision']=0.
    return ep.reset_index()

def paired(ep,seed_label,out=None):
    # For multi-seed analysis first average scores over seeds within each
    # episode. The bootstrap resamples independent episode identifiers,
    # never treating seed repeats or overlapping windows as new episodes.
    rng=np.random.default_rng(5601)
    rows=[]
    for (h,task,region),g in ep.groupby(['horizon','task','region']):
        for metric in METRICS:
            p=g.pivot(index='episode',columns='method',values=metric)
            if not set(METHODS)<=set(p.columns):continue
            delta=(p['history']-p['current']).dropna().to_numpy()*100
            n=len(delta)
            if not n:continue
            ci=np.percentile(delta[rng.integers(0,n,(5000,n))].mean(1),[2.5,97.5])
            rows.append(dict(seed=seed_label,horizon=h,task=task,region=region,metric=metric,
                episodes=n,wins=int((delta>0).sum()),gain_pp=delta.mean(),low_pp=ci[0],high_pp=ci[1]))
    return pd.DataFrame(rows)

def report(windows,out):
    ep=summarize(windows)
    ep.to_csv(out/'seed_episodes.csv',index=False)
    perseed=ep.groupby(['seed','horizon','task','region','method'])[METRICS+SUMS+['windows','positive_windows']].mean()
    perseed.to_csv(out/'seed_summary.csv')
    avg=ep.groupby(['episode','horizon','task','region','method'])[METRICS+SUMS+['windows','positive_windows']].mean().reset_index()
    avg.to_csv(out/'episodes.csv',index=False)
    summary=avg.groupby(['horizon','task','region','method'])[METRICS+SUMS].mean()
    summary.to_csv(out/'summary.csv')
    table=pd.concat([paired(g,int(seed)) for seed,g in ep.groupby('seed')]+[paired(avg,'mean_over_seeds')],ignore_index=True)
    table.to_csv(out/'paired.csv',index=False)
    print('Boundary results, equal episode means, averaged over seeds')
    print(summary.xs('perimeter',level='task')[METRICS+['truth','pred']].round(4).to_string())
    primary=table[(table.seed=='mean_over_seeds')&(table.task=='perimeter')&(table.horizon==2)&
                  (table.region.isin(['historical_only','full']))]
    print('Primary 2 s historical-only Dice, secondary full grid and other metrics.')
    print(primary.round(4).to_string(index=False))
    print('Historical support is a proxy, not verified occlusion. Intervals are descriptive and conditional on this layout.')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True,help='Original V52 output directory with split.csv')
    ap.add_argument('--arch',choices=['v52','v54'],default='v52')
    ap.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    ap.add_argument('--epochs',type=int,default=8)
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--lr',type=float,default=.0007)
    ap.add_argument('--cpu',action='store_true')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--gallery',action='store_true')
    args=ap.parse_args()
    if min(args.epochs,args.batch_size)<1 or not 0<args.lr<.1 or len(set(args.seeds))!=len(args.seeds):
        ap.error('Invalid settings or duplicated seeds')
    run=args.run.resolve()
    df=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    if (df.sha256.duplicated().any() or set(df.status)!={'native_candidate'} or
        set(df.role)!={'train','val'} or df.groupby('group').role.nunique().max()>1):
        raise ValueError('Invalid native development split')
    old=pd.read_csv(run/'windows.csv')
    old=old[old.model=='V52 spatial'].set_index(['episode','anchor','target','horizon'])
    if not old.index.is_unique or set(old.index.get_level_values(0))!=set(df.loc[df.role=='val','sha256']):
        raise ValueError('Validation reference/split mismatch')
    expected=set(old.index)
    if args.smoke:
        args.epochs=1;args.seeds=args.seeds[:1]
        df=df.groupby('role').head(1)
    device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    if device=='cpu':torch.set_num_threads(min(torch.get_num_threads(),4))
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    out=run/('v56a_'+args.arch+'_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    (out/'args.json').write_text(json.dumps(vars(args),default=str,indent=2))
    df.to_csv(out/'split.csv',index=False)
    cal=np.load(run.parent/'motion.npy',allow_pickle=False)
    data={'train':[],'val':[]}
    print('Device',device,'Output',out,flush=True)
    for r in df.itertuples(index=False):
        print(r.role,r.episode,flush=True)
        items=a.read(r,cal)
        if not items:raise ValueError('No windows '+r.path)
        data[r.role].extend(cache_current(items[:16] if args.smoke else items))
    print('Windows',{k:len(x) for k,x in data.items()},flush=True)
    if ({r[4][0] for r in data['train']}&{r[4][0] for r in data['val']}) or not all(data.values()):
        raise ValueError('Overlap or empty data')
    audit_current(data['train'][:2],device)
    all_windows=[]
    for seed in args.seeds:
        dest=out/f'seed_{seed}';dest.mkdir()
        nets=models(seed,args.arch,device)
        print('Seed',seed,'parameter counts',{k:sum(p.numel() for p in m.parameters()) for k,m in nets.items()},flush=True)
        train(data['train'],nets,args,seed,device,dest)
        all_windows.append(evaluate(data['val'],nets,args,seed,device,dest,expected))
        report(pd.concat(all_windows,ignore_index=True),out)
    print('Saved',out,flush=True)

if __name__=='__main__':main()
