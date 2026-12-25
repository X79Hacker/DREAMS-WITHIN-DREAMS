"""V63B: local vector forecasting, frozen V60B backbone, development only.
Each 8x8 tile predicts two line segments (two vertices each), presence and
continuous coordinates. No future geometry is used as a prediction input.
"""
import argparse,copy,json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
ARMS=('raster','vector','hybrid')
T=8; K=2
class Head(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(c,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU())
        self.tile=nn.Conv2d(32,64,T,stride=T)
        self.raster=nn.Conv2d(64,T*T,1)
        self.vector=nn.Conv2d(64,K*5,1)
    def forward(self,x,u,z,mode):
        a=u.flatten(1)[:,:,None,None].expand(-1,-1,*z.shape[-2:]);f=self.tile(self.encoder(torch.cat((x,z,a),1)))
        r=z[:,:1]+F.pixel_shuffle(self.raster(f),T)
        q=self.vector(f).permute(0,2,3,1).reshape(f.shape[0],f.shape[2],f.shape[3],K,5)
        p=render(q)
        if mode=='raster':return r,q
        if mode=='vector':return p,q
        return .5*(r+p),q

def render(q):
    # Differentiable distance to finite segments, union of occupancy probabilities.
    a=q[...,:2].sigmoid()*(T-1);b=q[...,2:4].sigmoid()*(T-1)
    yy,xx=torch.meshgrid(torch.arange(T,device=q.device,dtype=q.dtype),torch.arange(T,device=q.device,dtype=q.dtype),indexing='ij')
    g=torch.stack((yy,xx),-1);d=b-a;v=g-a[...,None,None,:]
    t=(v*d[...,None,None,:]).sum(-1)/(d.square().sum(-1)[...,None,None]+1e-5)
    dist=(v-t.clamp(0,1)[...,None]*d[...,None,None,:]).square().sum(-1)
    prob=q[...,4].sigmoid()[...,None,None]*torch.exp(-dist/(2*.65**2))
    prob=1-(1-prob).prod(3);prob=prob.permute(0,1,3,2,4).reshape(q.shape[0],1,q.shape[1]*T,q.shape[2]*T)
    return torch.logit(prob.clamp(1e-5,1-1e-5))

def objective(p,y,q,mode):
    t=(y[:,:1]>0).float();m=(y[:,2:3]>0).float();prob=p.sigmoid()
    bce=(F.binary_cross_entropy_with_logits(p,t,reduction='none')*(1+3*t)*m).sum()/m.sum().clamp_min(1)
    dice=1-(2*(prob*t*m).sum()+1)/(((prob+t)*m).sum()+1)
    # Auxiliary tile occupancy: no target coordinates enter the forward pass.
    aux=0
    if mode!='raster':
        occ=F.max_pool2d(t*m,T,T)[:,0];valid=F.max_pool2d(m,T,T)[:,0]
        pp=1-(1-q[...,4].sigmoid()).prod(-1)
        aux=.15*(F.binary_cross_entropy(pp.clamp(1e-5,1-1e-5),occ,reduction='none')*valid).sum()/valid.sum().clamp_min(1)
    return bce+dice+aux

def self_test():
    torch.manual_seed(1);x=torch.randn(2,5,24,24);u=torch.randn(2,4);z=torch.randn(2,2,24,24);y=torch.zeros(2,3,24,24);y[:,2]=1;y[:,0,5,:]=1
    for k in ARMS:
        n=Head(11);p,q=n(x,u,z,k);assert p.shape==(2,1,24,24);loss=objective(p,y,q,k);loss.backward();assert all(torch.isfinite(v.grad).all() for v in n.parameters() if v.grad is not None)
        if k!='raster':assert n.vector.weight.grad.abs().sum()>0
    print('Vector rendering, shape and gradient tests passed')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path);ap.add_argument('--smoke',action='store_true');ap.add_argument('--cpu',action='store_true');ap.add_argument('--self-test',action='store_true');ap.add_argument('--batch-size',type=int,default=8);ap.add_argument('--epochs',type=int,default=12);ap.add_argument('--lr',type=float,default=.0005);args=ap.parse_args();torch.set_num_threads(2);self_test()
    if args.self_test:return
    import dwd_v61a as v
    assert args.run and args.batch_size>0 and args.epochs>0
    source=args.run.resolve();run=source.parent;cfg=json.loads((source/'protocol.json').read_text());assert not cfg['args']['smoke'] and cfg['budget']==1024
    device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda';torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;v.a.self_test()
    tr,va,seeds,motion,cal,expected,ref,hashes=v.load_source(run,args,device)
    if args.smoke:tr=tr.iloc[:1];args.epochs=1
    train=v.prepare(tr,cal,motion,args.smoke);val=v.prepare(va,cal,motion,args.smoke);keys=[r[3] for r in val];assert len(keys)==len(set(keys)) and set(keys)<=expected and (args.smoke or set(keys)==expected);assert not ({r[3][0] for r in train}&{r[3][0] for r in val});v.audit(val,ref,seeds,args.batch_size)
    out=source/('v63b_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir();rows=[];losses=[]
    print('Device',device,'Windows',len(train),len(val),'Output',out,flush=True)
    for seed in seeds:
        torch.manual_seed(seed);rng=np.random.default_rng(seed);base=v.init_nets(run,seed,device)['frozen'].eval().requires_grad_(False);threshold=float(json.loads((source/f'seed_{seed}'/'thresholds.json').read_text())['frozen']);x,u,y,_=v.batch(train,[0],device,True)
        with torch.no_grad():z=base(x,u)
        first=Head(x.shape[1]+z.shape[1]+u.flatten(1).shape[1]).to(device);nets={k:copy.deepcopy(first) for k in ARMS};opts={k:torch.optim.AdamW(n.parameters(),lr=args.lr) for k,n in nets.items()}
        def cache(data):
            parts=[]
            with torch.no_grad():
                for i in range(0,len(data),args.batch_size):
                    x,u,_,_=v.batch(data,list(range(i,min(i+args.batch_size,len(data)))),device,True);parts.append(base(x,u).cpu())
            return torch.cat(parts)
        ztrain=cache(train);zval=cache(val)
        for epoch in range(args.epochs):
            order=rng.permutation(len(train));tot=dict.fromkeys(ARMS,0.)
            for start in range(0,len(order),args.batch_size):
                ids=order[start:start+args.batch_size];x,u,y,_=v.batch(train,ids,device,True);z=ztrain[ids].to(device)
                for k,n in nets.items():
                    n.train();opts[k].zero_grad(set_to_none=True);p,q=n(x,u,z,k);loss=objective(p,y,q,k);assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(n.parameters(),1,error_if_nonfinite=True);opts[k].step();tot[k]+=loss.item()*len(ids)
            row=dict(seed=seed,epoch=epoch+1,**{k:t/len(train) for k,t in tot.items()});print(row,flush=True);losses.append(row);pd.DataFrame(losses).to_csv(out/'loss.csv',index=False)
        folder=out/f'seed_{seed}';folder.mkdir();torch.save({k:n.state_dict() for k,n in nets.items()},folder/'heads.pt')
        # Fixed probability .5 for learned heads; baseline uses its saved calibration.
        with torch.no_grad():
            for n in nets.values():n.eval()
            for start in range(0,len(val),args.batch_size):
                ids=list(range(start,min(start+args.batch_size,len(val))));x,u,y,masks=v.batch(val,ids,device,True);z=zval[ids].to(device);pred={'calibrated':z[:,:1]>=threshold};pred.update({k:n(x,u,z,k)[0]>=0 for k,n in nets.items()});yy=y.cpu().numpy()
                for k,p in pred.items():
                    pp=p[:,0].cpu().numpy()
                    for i,idx in enumerate(ids):
                        sig,anchor,target,h=val[idx][3]
                        for region,m in masks.items():rows.append(dict(seed=seed,episode=sig,anchor=anchor,target=target,horizon=h,method=k,task='perimeter',region=region,**v.b.counts(pp[i],yy[i,0]>0,m[i])))
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False);ep=v.b.summarize(df);metrics=v.b.METRICS+['fp','pred','truth'];avg=ep.groupby(['episode','horizon','task','region','method'])[metrics].mean().reset_index();avg.to_csv(out/'episodes.csv',index=False);s=avg.groupby(['horizon','task','region','method'])[metrics].mean();s.to_csv(out/'summary.csv');print(s.xs((2.,'perimeter','historical_only'),level=('horizon','task','region')).round(4));print(s.xs(('perimeter','full'),level=('task','region')).dice.unstack().round(4));pairs=[];rng=np.random.default_rng(6302)
    for (h,task,region),g in avg.groupby(['horizon','task','region']):
        for metric in metrics:
            p=g.pivot(index='episode',columns='method',values=metric)
            for k in ARMS:
                for r in ('calibrated','raster'):
                    if k==r:continue
                    d=(p[k]-p[r]).dropna().to_numpy(copy=True);n=len(d)
                    if not n:continue
                    if metric in v.b.METRICS:d=d*100
                    lo,hi=np.percentile(d[rng.integers(n,size=(5000,n))].mean(1),[2.5,97.5]);pairs.append(dict(horizon=h,region=region,metric=metric,method=k,reference=r,episodes=n,wins=int((d>0).sum()),gain=d.mean(),low=lo,high=hi))
    p=pd.DataFrame(pairs);p.to_csv(out/'paired.csv',index=False);print('PRIMARY hybrid vs raster, 2s historical Dice');print(p[(p.horizon==2)&(p.region=='historical_only')&(p.metric=='dice')].to_string(index=False));assert all(v.a.sha(p)==h for p,h in hashes.items());(out/'protocol.json').write_text(json.dumps(dict(args=vars(args),seeds=seeds,budget=1024,primary='hybrid vs raster at 2s historical Dice',source_sha256=hashes,note='Shared encoder, different active head parameters; local segments, not connected global curves; output not byte capped'),default=str,indent=2));print('Development only. Saved',out)
if __name__=='__main__':main()
