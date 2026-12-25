"""V65B: matched semantic residual heads, uncompressed auxiliary geometry.
Run beside V65A/V61A. No test access. Past simulator pose and logged controls.
"""
import argparse, json, copy
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
import dwd_v65a as g
import dwd_v61a as s
from dwd_v60b import prepare as prepare_base
a,b=s.a,s.b
ARMS=('raw','corrected','dual')

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(4,24,3,padding=1),nn.ReLU(),nn.Conv2d(24,24,3,padding=2,dilation=2),nn.ReLU(),nn.Conv2d(24,1,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,z,p,arm):
        raw,corr=p[:,0:1],p[:,1:2]
        x,y={'raw':(raw,raw),'corrected':(corr,corr),'dual':(raw,corr)}[arm]
        delta=self.net(torch.cat([z[:,:1],z[:,1:2],x,y],1))
        return torch.cat([z[:,:1]+delta,z[:,1:]],1)

def prepare(split,cal,motion,cm,smoke):
    out=[]
    for r in split.itertuples(index=False):
        print(r.role,r.episode,flush=True)
        t,pos,yaw,cmd,clouds,layers,history=g.load_episode(r,a.v,a.w)
        last=-1
        for x,u,y,key in prepare_base(r,cal,motion,smoke):
            _,i,j,h=key
            if i!=last:p,n=history(i);last=i
            f,move,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,h,cal)
            assert np.array_equal(u,plan)
            q=a.predict(motion[h],f)
            c=pos[i]+(move+complex(*q[:2]))*np.exp(1j*yaw[i]);theta=yaw[i]+angle+q[2]
            aux=np.stack([g.project(a.w,p,n,k,c,theta) for k in (0,cm)]).astype(bool)
            out.append((x[3].copy(),u,y,key,(x[0,:2]>0).copy(),aux))
    return out

def batch(data,ids,device):
    x,u,y,m=s.batch(data,ids,device,True)
    p=torch.from_numpy(np.stack([data[i][5] for i in ids])).to(device,dtype=torch.float32)
    return x,u,y,m,p

@torch.no_grad()
def cache(data,base,device,bs):
    base.eval();out=[]
    for start in range(0,len(data),bs):
        ids=list(range(start,min(start+bs,len(data))))
        x,u,y=s.batch(data,ids,device)
        out.extend(base(x,u).cpu().numpy())
    return np.stack(out)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=g.DEFAULT)
    ap.add_argument('--audit',type=Path,default=None)
    ap.add_argument('--smoke',action='store_true');ap.add_argument('--cpu',action='store_true')
    ap.add_argument('--epochs',type=int,default=6);ap.add_argument('--batch-size',type=int,default=8);ap.add_argument('--lr',type=float,default=.0003)
    args=ap.parse_args();assert args.epochs>0 and args.batch_size>0
    run=args.run.resolve();audit=args.audit or run/'v65a_20261218_003819_134327'
    cfg=json.loads((audit/'protocol.json').read_text());assert not cfg['smoke']
    cm=int(cfg['offset_cm']);assert cm in g.OFFSETS
    for p,h in cfg['hashes'].items():assert a.sha(p)==h,'Audit source changed'
    device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    tr,va,seeds,motion,cal,expected,ref,hashes=s.load_source(run,args,device)
    if args.smoke:tr=tr.iloc[:1];args.epochs=1
    out=run/('v65b_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    (out/'protocol.json').write_text(json.dumps(dict(offset_cm=cm,args=vars(args),seeds=seeds,auxiliary='uncompressed past geometry, same for all arms; compact backbone retained',primary='dual vs raw 2s historical Dice'),default=str,indent=2))
    train=prepare(tr,cal,motion,cm,args.smoke);val=prepare(va,cal,motion,cm,args.smoke)
    tk=[r[3] for r in train];vk=[r[3] for r in val]
    assert len(set(tk))==len(tk) and len(set(vk))==len(vk) and not ({k[0] for k in tk}&{k[0] for k in vk})
    assert set(vk)<=expected and (args.smoke or set(vk)==expected)
    s.audit(val,ref,seeds,args.batch_size)
    rows=[];losses=[];bs=args.batch_size
    for seed in seeds:
        base=s.init_nets(run,seed,device)['frozen'];zt=cache(train,base,device,bs);zv=cache(val,base,device,bs);del base
        torch.manual_seed(seed);head=Head().to(device);nets={k:copy.deepcopy(head) for k in ARMS};opts={k:torch.optim.AdamW(n.parameters(),lr=args.lr) for k,n in nets.items()};rng=np.random.default_rng(seed)
        for epoch in range(args.epochs):
            order=rng.permutation(len(train));tot=dict.fromkeys(ARMS,0.)
            for start in range(0,len(order),bs):
                ids=order[start:start+bs];_,_,y,_,p=batch(train,ids,device);z=torch.from_numpy(zt[ids]).to(device)
                for k,n in nets.items():
                    opts[k].zero_grad(set_to_none=True);loss=b.a.objective(n(z,p,k),y)
                    assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(n.parameters(),1,error_if_nonfinite=True);opts[k].step();tot[k]+=float(loss.detach())*len(ids)
            row=dict(seed=seed,epoch=epoch+1,**{k:v/len(train) for k,v in tot.items()});losses.append(row);print(row,flush=True);pd.DataFrame(losses).to_csv(out/'loss.csv',index=False)
        torch.save({k:n.state_dict() for k,n in nets.items()},out/f'seed_{seed}.pt')
        with torch.no_grad():
            for start in range(0,len(val),bs):
                ids=list(range(start,min(start+bs,len(val))));_,_,y,m,p=batch(val,ids,device);z=torch.from_numpy(zv[ids]).to(device);yy=y.cpu().numpy()
                predictions={'calibrated':z[:,0].cpu().numpy()>=.5}
                predictions.update({k:n(z,p,k)[:,0].cpu().numpy()>=.5 for k,n in nets.items()})
                for k,pr in predictions.items():
                    for i,idx in enumerate(ids):
                        sig,anchor,target,h=val[idx][3]
                        for region,mask in m.items():rows.append(dict(seed=seed,episode=sig,anchor=anchor,target=target,horizon=h,task='perimeter',region=region,method=k,**b.counts(pr[i],yy[i,0]>0,mask[i])))
        del zt,zv,nets,opts
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False);ep=b.summarize(df);ep.to_csv(out/'seed_episodes.csv',index=False)
    metrics=b.METRICS+['fp','pred','truth'];avg=ep.groupby(['episode','horizon','region','method'])[metrics].mean().reset_index();summary=avg.groupby(['horizon','region','method'])[metrics].mean();summary.to_csv(out/'summary.csv')
    print(summary.loc[(2.,'historical_only')].round(4).to_string());print(summary.xs('full',level='region').dice.unstack().round(4))
    p=avg[(avg.horizon==2)&(avg.region=='historical_only')].pivot(index='episode',columns='method',values='dice');rng=np.random.default_rng(65);rr=[]
    for k,refname in [('dual','raw'),('corrected','raw'),('dual','calibrated'),('raw','calibrated')]:
        d=(p[k]-p[refname]).to_numpy()*100;n=len(d);lo,hi=np.percentile(d[rng.integers(0,n,(5000,n))].mean(1),[2.5,97.5]);rr.append(dict(method=k,reference=refname,episodes=n,wins=int((d>0).sum()),gain_pp=d.mean(),low_pp=lo,high_pp=hi))
    report=pd.DataFrame(rr);report.to_csv(out/'paired.csv',index=False);print(report.to_string(index=False));assert all(a.sha(p)==h for p,h in hashes.items());print('Development only. Saved',out)
if __name__=='__main__':main()
