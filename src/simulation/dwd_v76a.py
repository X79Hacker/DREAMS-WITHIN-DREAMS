"""V76A matched progressive geometry residual adapters; 2s development only."""
import argparse, copy, json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import dwd_v75d as codec
from torch import nn
ARMS = ("coarse", "detail")
import dwd_v60a as a
import dwd_v67a as g
b,v,w,p,c=a.b,a.v,a.w,a.persistent,a.codec

def geometry(packet,t,center,heading,refine):
    base,detail=codec.unpack(packet)
    clock,cells=c.decode(base)
    assert clock<t
    # Bilinear splatting retains subpixel positions on the existing 5cm raster.
    out=np.zeros((3,120,120),np.float32)
    for (x,y),(hits,last) in cells.items():
        code=detail.get((x,y),16) if refine else 16
        dx,dy=((code//4+.5)/4,(code%4+.5)/4) if code<16 else (.5,.5)
        z=(complex(x+dx,y+dy)/20-center)*np.exp(-1j*heading)
        rr,cc=59.5-z.real*20,59.5-z.imag*20
        r0,c0=int(np.floor(rr)),int(np.floor(cc))
        for r in (r0,r0+1):
            for col in (c0,c0+1):
                if 0<=r<120 and 0<=col<120:
                    weight=(1-abs(rr-r))*(1-abs(cc-col))
                    out[:,r,col]+=weight*np.array([1,hits/6,np.exp(-(t-last)/2)])
    return np.minimum(out,1)

class Adapter(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.base.requires_grad_(False)
        self.branch=nn.Sequential(nn.Conv2d(8,16,3,padding=1),nn.SiLU(),
            nn.Conv2d(16,16,3,padding=2,dilation=2),nn.SiLU(),
            nn.Conv2d(16,5,1))
        nn.init.zeros_(self.branch[-1].weight)
        nn.init.zeros_(self.branch[-1].bias)
    def forward(self,x,u):
        self.base.eval()
        z=x[:,:5]
        return self.base(z+0.25*torch.tanh(self.branch(x)),u)

def prepare(r,cal,motion,limit=None):
    d,t,pos,yaw,cmd=v.telemetry(r)
    records={v.key(z['image']):z for z in v.load(Path(r.path)/'world_model/index.json')['records']}
    clouds=w.depth(Path(r.path),d,t,records)
    data=sorted([z for z in b.a.read(r,cal) if abs(float(z[4][3])-2)<1e-6],key=lambda z:z[4][1])
    if limit and data:data=[data[i] for i in np.unique(np.linspace(0,len(data)-1,min(limit,len(data)),dtype=int))]
    raw=compact=fine=p.empty();cursor=0;out=[]
    for x,u,y,_,key in data:
        sig,i,j,h=key;assert sig==r.sha256
        while cursor<i:
            q=np.asarray(clouds[cursor],complex);time=float(t[cursor])
            raw=c.update(raw,q,time,1024,'fourier_residual')
            compact=codec.update(compact,q,time,False)
            fine=codec.update(fine,q,time,True)
            assert codec.unpack(compact)[0]==codec.unpack(fine)[0]==raw
            assert len(compact)<=len(raw)<=1024 and len(fine)<=1024
            cursor+=1
        f,m,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,h,cal);assert np.array_equal(u,plan)
        res=a.predict(motion[h],f);center=pos[i]+(m+complex(*res[:2]))*np.exp(1j*yaw[i]);heading=yaw[i]+angle+res[2]
        q=np.asarray(clouds[i],complex)
        coarse=codec.retrieve(compact,q,float(t[i]),center,heading)
        assert np.array_equal(coarse,codec.retrieve(fine,q,float(t[i]),center,heading))
        xs=np.stack([np.concatenate([coarse,geometry(fine,float(t[i]),center,heading,k=='detail')]) for k in ARMS]).astype('f')
        assert np.isfinite(xs).all()
        masks=b.region_masks(torch.from_numpy(x[None]),(y[2]>0)[None])
        out.append((xs,np.asarray(u,dtype='f'),np.asarray(y,dtype='f'),key,{k:m[0].copy() for k,m in masks.items()}))
    return out

def batch(data,ids,device):
    return [torch.from_numpy(np.stack([data[i][k] for i in ids])).to(device) for k in range(3)]

@torch.inference_mode()
def evaluate(data,nets,seed,device,bs,phase):
    rows=[]
    for net in nets.values():net.eval()
    for start in range(0,len(data),bs):
        ids=list(range(start,min(start+bs,len(data))));x,u,y=batch(data,ids,device);yy=y.cpu().numpy()
        for trained,net in nets.items():
            for k,inp in enumerate(ARMS):
                if phase=='frozen' and k>0:continue
                pred=net(x[:,k] if phase!="frozen" else x[:,k,:5],u).cpu().numpy();assert np.isfinite(pred).all()
                for i,idx in enumerate(ids):
                    sig,anchor,target,h=data[idx][3]
                    for reg,mask in data[idx][4].items():
                        rows.append(dict(seed=seed,episode=sig,anchor=anchor,target=target,horizon=h,task='perimeter',region=reg,method=f'{phase}_{trained}_on_{inp}',**b.counts(pred[i,0]>=0,yy[i,0]>0,mask)))
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path);ap.add_argument('--smoke',action='store_true');ap.add_argument('--cpu',action='store_true');ap.add_argument('--epochs',type=int,default=4);ap.add_argument('--batch-size',type=int,default=4);ap.add_argument('--lr',type=float,default=3e-4);args=ap.parse_args()
    if min(args.epochs,args.batch_size)<1 or not 0<args.lr<.1:ap.error('Invalid training settings')
    codec.self_test();device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    run=(args.run or g.DEFAULT).resolve();train,val,seeds,_,refs,expected,hashes,cal=a.load_run(run.parent,False,device)
    split=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    assert set(split.role)=={'train','val'} and set(split[split.role=='train'].sha256)==set(train.sha256) and set(split[split.role=='val'].sha256)==set(val.sha256)
    assert not set(train.sha256)&set(val.sha256) and not any('bev model1' in str(x).lower() for x in split.path)
    files=[run/f for f in ('split.csv','motion_residual.npz','motion_train_windows.csv','windows.csv')]+[run/f'seed_{s}'/'matched.pt' for s in seeds]
    hashes.update({str(f):a.sha(f) for f in files})
    with np.load(files[1],allow_pickle=False) as z:motion={float(h):(z['means'][i],z['stds'][i],z['coefficients'][i]) for i,h in enumerate(z['horizons'])}
    out=run/('v76a_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    if args.smoke:args.epochs=1;seeds=seeds[:1];train=train.iloc[:1];val=val.iloc[:1]
    (out/'protocol.json').write_text(json.dumps(dict(args=vars(args),arms=ARMS,seeds=list(seeds),budget=1024,primary='matched detail adapter vs matched coarse adapter, learned pose, historical_only Dice',train='all eligible 2s windows',dev='all eligible 2s windows',hashes=hashes),default=str,indent=2))
    data={};coverage=[]
    for role,table in [('train',train),('val',val)]:
        data[role]=[]
        for r in table.itertuples(index=False):
            z=prepare(r,cal,motion,4 if args.smoke else None)
            coverage.append(dict(role=role,episode=r.episode,windows=len(z)));print(role,r.episode,len(z),flush=True)
            if role=='val':assert z,'Missing dev episode'
            data[role].extend(z)
        assert data[role],f'Empty {role}'
    pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
    for role in data:
        keys=[z[3] for z in data[role]];assert len(keys)==len(set(keys))
    if not args.smoke:assert {z[3] for z in data['val']}=={k for k in expected if abs(float(k[3])-2)<1e-6}
    for z in data['val']:
        assert z[3] in expected
        for reg,mask in z[4].items():
            old=refs[seeds[0]].loc[(*z[3],reg)];assert int(old.truth)==int(((z[2][0]>0)&mask).sum()) and int(old.valid_cells)==int(mask.sum())
    rows=[];losses=[]
    for seed in seeds:
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        base=b.models(seed,'v52',device)['history'];base.load_state_dict(torch.load(run/f'seed_{seed}'/'matched.pt',map_location='cpu',weights_only=True)['learned_fourier_1024B'])
        rows.extend(evaluate(data['val'],{'raw':base},seed,device,args.batch_size,'frozen'))
        template=Adapter(copy.deepcopy(base)).to(device);nets={k:copy.deepcopy(template) for k in ARMS};opts={k:torch.optim.AdamW(net.branch.parameters(),lr=args.lr) for k,net in nets.items()}
        folder=out/f'seed_{seed}';folder.mkdir()
        for epoch in range(args.epochs):
            order=rng.permutation(len(data['train']));total=dict.fromkeys(ARMS,0.)
            for start in range(0,len(order),args.batch_size):
                x,u,y=batch(data['train'],order[start:start+args.batch_size],device)
                for k,name in enumerate(ARMS):
                    net=nets[name];net.train();opt=opts[name];opt.zero_grad(set_to_none=True)
                    # Same stochastic forward seed for matched arms.
                    torch.manual_seed(seed*1000000+epoch*10000+start)
                    loss=b.a.objective(net(x[:,k],u),y);assert torch.isfinite(loss)
                    loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);opt.step();total[name]+=float(loss.detach())*len(x)
            row=dict(seed=seed,epoch=epoch+1,**{k:t/len(order) for k,t in total.items()});losses.append(row);print(row,flush=True);pd.DataFrame(losses).to_csv(out/'loss.csv',index=False)
            tmp=folder/'pending.pt';torch.save({k:m.state_dict() for k,m in nets.items()},tmp);tmp.replace(folder/'matched.pt')
        rows.extend(evaluate(data['val'],nets,seed,device,args.batch_size,'tuned'));del nets,opts,base
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False);ep=b.summarize(df);ep.to_csv(out/'seed_episodes.csv',index=False)
    avg=ep.groupby(['episode','horizon','task','region','method'])[b.METRICS].mean().reset_index();avg.to_csv(out/'episodes.csv',index=False)
    summary=avg.groupby(['region','method'])[b.METRICS].mean();summary.to_csv(out/'summary.csv');print(summary.xs('historical_only',level='region').round(4))
    rng=np.random.default_rng(73);pairs=[]
    for reg,group in avg.groupby('region'):
        for metric in b.METRICS:
            wide=group.pivot(index='episode',columns='method',values=metric)
            for k in ARMS:
                name=f'tuned_{k}_on_{k}'
                for ref in ['frozen_raw_on_coarse','tuned_coarse_on_coarse']:
                    if name==ref:continue
                    delta=100*(wide[name]-wide[ref]).dropna().to_numpy();n=len(delta)
                    if n:
                        lo,hi=np.quantile(rng.choice(delta,(10000,n),replace=True).mean(1),[.025,.975]);pairs.append(dict(region=reg,metric=metric,method=name,reference=ref,n=n,gain_pp=delta.mean(),wins=int((delta>0).sum()),lo=lo,hi=hi))
    pp=pd.DataFrame(pairs);pp.to_csv(out/'paired.csv',index=False);print(pp[(pp.region=='historical_only')&(pp.metric=='dice')].to_string(index=False))
    assert all(a.sha(f)==h for f,h in hashes.items()),'Protected file changed';print('Protected hashes passed. Saved',out)
if __name__=='__main__':main()
