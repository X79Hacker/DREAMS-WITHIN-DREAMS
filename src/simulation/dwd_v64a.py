"""Matched V52 backbone trainability audit using V60B learned Fourier weights.
Pass completed V61A directory. Development only; no new architecture.
"""
import argparse, copy, json, hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import dwd_v61a as v
ARMS=('decoder','partial','full')
BLOCKS={'decoder':('up3','up2','up1','head'), 'partial':('c','d','plan','up3','up2','up1','head'), 'full':('a','b','c','d','plan','up3','up2','up1','head')}

def configure(m,arm):
    assert set(dict(m.named_children()))==set(BLOCKS['full']), 'Unexpected backbone structure'
    m.requires_grad_(False)
    for k in BLOCKS[arm]:getattr(m,k).requires_grad_(True)
    return m

def mode(m,arm):
    m.train()
    for k,layer in m.named_children():
        if k not in BLOCKS[arm]:layer.eval()

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--epochs',type=int,default=8);p.add_argument('--batch-size',type=int,default=8);p.add_argument('--lr',type=float,default=0.0001);p.add_argument('--smoke',action='store_true');p.add_argument('--cpu',action='store_true');args=p.parse_args()
    if min(args.epochs,args.batch_size)<1 or not 0<args.lr<.1:p.error('Invalid settings')
    if args.smoke:args.epochs=1
    device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    source=args.run.resolve();run=source.parent
    cfg=json.loads((source/'protocol.json').read_text());assert not cfg['args']['smoke'] and cfg['budget']==1024
    tr,va,seeds,motion,cal,expected,ref,hashes=v.load_source(run,args,device)
    if args.smoke:tr=tr.iloc[:1]
    train=v.prepare(tr,cal,motion,args.smoke);val=v.prepare(va,cal,motion,args.smoke)
    tk=[r[3] for r in train];vk=[r[3] for r in val]
    assert len(tk)==len(set(tk)) and len(vk)==len(set(vk)) and not ({k[0] for k in tk}&{k[0] for k in vk})
    assert set(vk)<=expected and (args.smoke or set(vk)==expected)
    v.audit(val,ref,seeds,args.batch_size)
    protected={p:digest(p) for s in seeds for p in (run/f'seed_{s}'/'matched.pt',source/f'seed_{s}'/'thresholds.json')}
    out=source/('v64a_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    (out/'protocol.json').write_text(json.dumps(dict(args=vars(args),seeds=seeds,blocks=BLOCKS,primary='full vs decoder, 2s historical-only Dice at common saved threshold',budget=1024),default=str,indent=2))
    pd.concat([tr,va]).to_csv(out/'split.csv',index=False)
    rows=[];losses=[];params=[]
    print('Device',device,'Windows',len(train),len(val),'Output',out,flush=True)
    for seed in seeds:
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        base=v.init_nets(run,seed,device)['frozen'].eval().requires_grad_(False)
        threshold=float(json.loads((source/f'seed_{seed}'/'thresholds.json').read_text())['frozen'])
        nets={k:configure(copy.deepcopy(base),k) for k in ARMS}
        opts={k:torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=args.lr) for k,m in nets.items()}
        for k,m in nets.items():
            n=sum(p.numel() for p in m.parameters() if p.requires_grad);params.append(dict(seed=seed,arm=k,trainable=n));print(k,'trainable',n,flush=True)
        for epoch in range(args.epochs):
            order=rng.permutation(len(train));total=dict.fromkeys(ARMS,0.)
            for start in range(0,len(order),args.batch_size):
                x,u,y=v.batch(train,order[start:start+args.batch_size],device)
                for k,m in nets.items():
                    mode(m,k);opt=opts[k];opt.zero_grad(set_to_none=True)
                    loss=v.objective(m(x,u),y,.5)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step();total[k]+=loss.item()*len(x)
            row=dict(seed=seed,epoch=epoch+1,**{k:t/len(train) for k,t in total.items()});losses.append(row);print(row,flush=True);pd.DataFrame(losses).to_csv(out/'loss.csv',index=False)
        for k,m in nets.items():
            for name,t in m.state_dict().items():
                if name.split('.')[0] not in BLOCKS[k]:assert torch.equal(t,base.state_dict()[name]),('Frozen state changed',k,name)
        folder=out/f'seed_{seed}';folder.mkdir();torch.save({k:m.state_dict() for k,m in nets.items()},folder/'matched.pt')
        allnets={'frozen':base,**nets};thresholds={k:threshold for k in allnets}
        rr,drift,cells=v.evaluate(val,allnets,thresholds,seed,device,args.batch_size,ref);rows.extend(rr);print('Frozen replay drift',drift,cells,flush=True)
        del nets,opts,allnets,base
    pd.DataFrame(params).to_csv(out/'parameters.csv',index=False)
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False)
    ep=v.b.summarize(df);ep.to_csv(out/'seed_episodes.csv',index=False)
    metrics=v.b.METRICS+['fp','pred','truth'];avg=ep.groupby(['episode','horizon','task','region','method'])[metrics].mean().reset_index();avg.to_csv(out/'episodes.csv',index=False)
    summary=avg.groupby(['horizon','task','region','method'])[metrics].mean();summary.to_csv(out/'summary.csv')
    print(summary.xs((2.,'perimeter','historical_only'),level=('horizon','task','region')).round(4).to_string())
    print(summary.xs(('perimeter','full'),level=('task','region')).dice.unstack('method').round(4).to_string())
    primary=avg[(avg.horizon==2)&(avg.task=='perimeter')&(avg.region=='historical_only')];rng=np.random.default_rng(640);pairs=[]
    for metric in ('dice','recall','precision','f1_10cm'):
        tab=primary.pivot(index='episode',columns='method',values=metric)
        for k,r in [('full','decoder'),('partial','decoder'),('full','partial'),('full','frozen'),('partial','frozen'),('decoder','frozen')]:
            k+='_calibrated';r+='_calibrated';d=(tab[k]-tab[r]).dropna().to_numpy()*100;n=len(d)
            if not n:continue
            lo,hi=np.percentile(d[rng.integers(0,n,(5000,n))].mean(1),[2.5,97.5]);pairs.append(dict(metric=metric,method=k,reference=r,episodes=n,wins=int((d>0).sum()),gain_pp=d.mean(),low_pp=lo,high_pp=hi))
    table=pd.DataFrame(pairs);table.to_csv(out/'paired.csv',index=False);print(table.to_string(index=False))
    assert all(digest(p)==h for p,h in protected.items())
    print('Protected checkpoints unchanged. Development only. Saved',out)
if __name__=='__main__':main()
