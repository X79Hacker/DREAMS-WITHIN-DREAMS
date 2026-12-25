"""V62B: frozen backbone, matched local correction heads; development only."""
import argparse,json,copy
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from scipy import ndimage as ndi
ARMS=('residual','displacement','confidence','joint')
class Head(nn.Module):
    def __init__(self,c):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(c,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,3,3,padding=1));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,u,z,mode):
        a=u.flatten(1)[:,:,None,None].expand(-1,-1,*z.shape[-2:]);q=self.net(torch.cat([x,z,a],1));d=q[:,:2];d=2*d/(1+d.square().sum(1,keepdim=True)).sqrt();g=q[:,2:3];p=z[:,:1]
        if mode=='residual':return p+q.sum(1,keepdim=True),d,g
        if mode=='confidence':return p+g,d,g
        # Backward sampling: destination receives evidence from nearby source.
        h,w=p.shape[-2:];yy,xx=torch.meshgrid(torch.arange(h,device=p.device),torch.arange(w,device=p.device),indexing='ij');grid=torch.stack([(xx+d[:,0])*2/max(w-1,1)-1,(yy+d[:,1])*2/max(h-1,1)-1],-1)
        out=F.grid_sample(p+20,grid,align_corners=True,padding_mode='zeros')-20
        return out+(g if mode=='joint' else 0),d,g

def objective(p,y,d,mode):
    t=y[:,:1];m=y[:,2:3]>0; t=(t>0).float();prob=p.sigmoid();bce=F.binary_cross_entropy_with_logits(p,t,reduction='none');bce=(bce*(1+3*t)*m).sum()/m.sum().clamp_min(1);dice=1-(2*(prob*t*m).sum()+1)/(((prob+t)*m).sum()+1)
    smooth=(d[:,:,1:]-d[:,:,:-1]).abs().mean()+(d[:,:,:,1:]-d[:,:,:,:-1]).abs().mean()
    return bce+dice+(.02*smooth if mode in ('joint','displacement') else 0)

def self_test():
    x=torch.randn(2,5,16,16);u=torch.randn(2,4);z=torch.randn(2,2,16,16);y=torch.zeros(2,3,16,16);y[:,2]=1;y[:,0,5,:]=1
    for k in ARMS:
        net=Head(11);p,d,g=net(x,u,z,k);assert torch.allclose(p,z[:,:1],atol=1e-5);loss=objective(p,y,d,k);loss.backward();assert all(torch.isfinite(q.grad).all() for q in net.parameters());assert d.norm(dim=1).max()<=2
    print('Synthetic identity and gradient tests passed')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path);ap.add_argument('--smoke',action='store_true');ap.add_argument('--cpu',action='store_true');ap.add_argument('--self-test',action='store_true');ap.add_argument('--batch-size',type=int,default=8);ap.add_argument('--epochs',type=int,default=10);ap.add_argument('--lr',type=float,default=.0003);args=ap.parse_args();self_test()
    if args.self_test:return
    import dwd_v61a as v
    assert args.run and args.batch_size>0 and args.epochs>0
    source=args.run.resolve();run=source.parent;cfg=json.loads((source/'protocol.json').read_text());assert not cfg['args']['smoke'] and cfg['budget']==1024
    device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda';torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;v.a.self_test()
    tr,va,seeds,motion,cal,expected,ref,hashes=v.load_source(run,args,device)
    if args.smoke:tr=tr.iloc[:1];args.epochs=1
    train=v.prepare(tr,cal,motion,args.smoke);val=v.prepare(va,cal,motion,args.smoke);keys=[r[3] for r in val];assert len(keys)==len(set(keys)) and set(keys)<=expected and (args.smoke or set(keys)==expected);assert not ({r[3][0] for r in train}&{r[3][0] for r in val});v.audit(val,ref,seeds,args.batch_size)
    out=source/('v62b_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir();rows=[];losses=[]
    for seed in seeds:
        torch.manual_seed(seed);rng=np.random.default_rng(seed);base=v.init_nets(run,seed,device)['frozen'].eval().requires_grad_(False);threshold=float(json.loads((source/f'seed_{seed}'/'thresholds.json').read_text())['frozen']);x,u,y,_=v.batch(train,[0],device,True)
        with torch.no_grad():z=base(x,u)
        first=Head(x.shape[1]+z.shape[1]+u.flatten(1).shape[1]).to(device);nets={k:copy.deepcopy(first) for k in ARMS};opts={k:torch.optim.AdamW(n.parameters(),lr=args.lr) for k,n in nets.items()}
        for epoch in range(args.epochs):
            order=rng.permutation(len(train));tot=dict.fromkeys(ARMS,0.)
            for start in range(0,len(order),args.batch_size):
                ids=order[start:start+args.batch_size];x,u,y,_=v.batch(train,ids,device,True)
                with torch.no_grad():z=base(x,u)
                for k,n in nets.items():
                    opts[k].zero_grad(set_to_none=True);p,d,g=n(x,u,z,k);loss=objective(p,y,d,k);assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(n.parameters(),1,error_if_nonfinite=True);opts[k].step();tot[k]+=loss.item()*len(ids)
            row=dict(seed=seed,epoch=epoch+1,**{k:t/len(train) for k,t in tot.items()});print(row,flush=True);losses.append(row);pd.DataFrame(losses).to_csv(out/'loss.csv',index=False)
        folder=out/f'seed_{seed}';folder.mkdir();torch.save({k:n.state_dict() for k,n in nets.items()},folder/'heads.pt')
        with torch.no_grad():
            for start in range(0,len(val),args.batch_size):
                ids=list(range(start,min(start+args.batch_size,len(val))));x,u,y,masks=v.batch(val,ids,device,True);z=base(x,u);pred={'calibrated':z[:,:1]>=threshold,'frozen':z[:,:1]>=0};pred.update({k:n(x,u,z,k)[0]>=threshold for k,n in nets.items()});yy=y.cpu().numpy()
                for k,p in pred.items():
                    pp=p[:,0].cpu().numpy()
                    for i,idx in enumerate(ids):
                        sig,anchor,target,h=val[idx][3]
                        for region,m in masks.items():rows.append(dict(seed=seed,episode=sig,anchor=anchor,target=target,horizon=h,method=k,task='perimeter',region=region,**v.b.counts(pp[i],yy[i,0]>0,m[i])))
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False);ep=v.b.summarize(df);metrics=v.b.METRICS+['fp','pred','truth'];avg=ep.groupby(['episode','horizon','task','region','method'])[metrics].mean().reset_index();avg.to_csv(out/'episodes.csv',index=False);s=avg.groupby(['horizon','task','region','method'])[metrics].mean();s.to_csv(out/'summary.csv');print(s.xs((2.,'perimeter','historical_only'),level=('horizon','task','region')).round(4));print(s.xs(('perimeter','full'),level=('task','region')).dice.unstack().round(4));pairs=[];rng=np.random.default_rng(6202)
    for (h,task,region),g in avg.groupby(['horizon','task','region']):
        for metric in metrics:
            p=g.pivot(index='episode',columns='method',values=metric)
            for k in ARMS:
                for r in ('calibrated','residual'):
                    if k==r:continue
                    d=(p[k]-p[r]).dropna().to_numpy(copy=True);n=len(d)
                    if not n:continue
                    if metric in v.b.METRICS:d=d*100
                    lo,hi=np.percentile(d[rng.integers(n,size=(5000,n))].mean(1),[2.5,97.5]);pairs.append(dict(horizon=h,region=region,metric=metric,method=k,reference=r,episodes=n,wins=int((d>0).sum()),gain=d.mean(),low=lo,high=hi))
    p=pd.DataFrame(pairs);p.to_csv(out/'paired.csv',index=False);print(p[(p.horizon==2)&(p.region=='historical_only')&(p.metric=='dice')].to_string(index=False));assert all(v.a.sha(p)==h for p,h in hashes.items());(out/'protocol.json').write_text(json.dumps(dict(args=vars(args),seeds=seeds,budget=1024,primary='joint vs residual at 2s historical Dice',source_sha256=hashes),default=str,indent=2));print('Development only. Saved',out)
if __name__=='__main__':main()
