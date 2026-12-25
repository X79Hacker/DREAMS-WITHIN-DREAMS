"""V71B: matched standalone latent rollouts; frozen V60B is evaluation only.
Run in existing DWD directory. Only native train/dev, no held-out access.
Each window supervises its endpoint; multiple horizons train through all latent steps.
No decoded geometry feedback. Observed packet and anchor cloud remain fixed.
Reset and earlier-retrieval-zero inference ablations; no cross-episode shuffle.
"""
import argparse, copy, json, time
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

ARMS=('direct_latent','recurrent_latent','aligned_latent')
C=8

def warp(z, affine):
    return F.grid_sample(z,F.affine_grid(affine,z.shape,align_corners=False),align_corners=False,padding_mode='zeros')

def transform(old_c,old_y,new_c,new_y):
    d=(new_c-old_c)*np.exp(-1j*old_y); a=new_y-old_y
    co,si=np.cos(a),np.sin(a)
    return np.array([[co,si,-d.imag/3],[-si,co,-d.real/3]],dtype='f')

class Latent(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Conv2d(5,C,5,4,2),nn.GroupNorm(4,C),nn.SiLU(),nn.Conv2d(C,C,3,padding=1),nn.SiLU())
        self.act=nn.Sequential(nn.Linear(20,C),nn.SiLU())
        self.gate=nn.Conv2d(3*C,C,3,padding=1)
        self.delta=nn.Conv2d(3*C,C,3,padding=1)
        self.head=nn.Sequential(nn.Conv2d(C,C,3,padding=1),nn.SiLU(),nn.Conv2d(C,3,1))
        
    def forward(self,x,u,tf,arm,return_states=False):
        z=None; states=[]
        for k in range(x.shape[1]):
            r=self.enc(x[:,k]); ac=self.act(u[:,k])[:,:,None,None].expand_as(r)
            if z is None or arm in ('direct_latent','reset_latent'): z=torch.zeros_like(r)
            elif arm in ('aligned_latent','shuffled_latent'):
                if arm=='shuffled_latent': z=z.roll(1,0)
                z=warp(z,tf[:,k])
            q=torch.cat((z,r,ac),1)
            z=z+torch.sigmoid(self.gate(q))*torch.tanh(self.delta(q))
            states.append(z)
        pred=F.interpolate(self.head(z),size=(120,120),mode='bilinear',align_corners=False)
        return (pred,states) if return_states else pred

def consistency(states,x,tf):
    # Spatial feature consistency on overlapping nonzero retrieval support.
    # Same regularizer for all trainable arms; no future observations or labels.
    if len(states)<2:return states[0].sum()*0
    terms=[]
    for k in range(1,len(states)):
        prev=warp(states[k-1],tf[:,k]);cur=states[k]
        support=F.adaptive_max_pool2d(x[:,k].abs().amax(1,keepdim=True),cur.shape[-2:])>0
        old=F.adaptive_max_pool2d(x[:,k-1].abs().amax(1,keepdim=True),cur.shape[-2:])>0
        mask=support & (warp(old.float(),tf[:,k])>.99)
        terms.append(((cur-prev).square()*mask).sum()/(mask.sum()*cur.shape[1]).clamp_min(1))
    return torch.stack(terms).mean()

def self_test():
    torch.set_num_threads(min(4,torch.get_num_threads()))
    z=torch.zeros(1,1,30,30);z[0,0,15,15]=1
    tf=torch.from_numpy(transform(0j,0,0.2+0j,0))[None]
    assert warp(z,tf)[0,0,16,15]>.999
    tf=torch.from_numpy(transform(0j,0,0j,0))[None]
    assert torch.allclose(warp(z,tf),z,atol=1e-5)
    x=torch.rand(2,3,5,120,120);u=torch.rand(2,3,20);t=tf.repeat(2,3,1,1)
    m=Latent();opt=torch.optim.AdamW(m.parameters())
    for arm in ARMS:
        opt.zero_grad();y,states=m(x,u,t,arm,True);assert y.shape==(2,3,120,120) and torch.isfinite(y).all();(y.square().mean()+consistency(states,x,t)).backward();opt.step()
    print('V71B synthetic shape, warp translation, identity and backward checks passed',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path);ap.add_argument('--smoke',action='store_true');ap.add_argument('--self-test',action='store_true');ap.add_argument('--cpu',action='store_true');ap.add_argument('--epochs',type=int,default=8);ap.add_argument('--batch-size',type=int,default=4);ap.add_argument('--consistency',type=float,default=0.05);ap.add_argument('--lr',type=float,default=3e-4);args=ap.parse_args();self_test()
    if args.self_test:return
    import dwd_v60a as a
    import dwd_v67a as g
    import dwd_v70a as old
    b,v,w,p,c=a.b,a.v,a.w,a.persistent,a.codec
    run=(args.run or g.DEFAULT).resolve();device='cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    assert args.epochs>0 and args.batch_size>0 and args.lr>0
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    train,val,seeds,_,refs,expected,hashes,cal=a.load_run(run.parent,args.smoke,device)
    split=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    assert set(split.role)=={'train','val'} and set(split[split.role=='train'].sha256)==set(train.sha256) and set(split[split.role=='val'].sha256)=={k[0] for k in expected}
    assert not any('bev model1' in str(x).lower() for x in split.path)
    files=[run/f for f in ('split.csv','motion_residual.npz','motion_train_windows.csv','windows.csv')]
    assert set(pd.read_csv(files[2]).episode)==set(train.sha256)
    with np.load(files[1],allow_pickle=False) as zz:motion={float(h):(zz['means'][i],zz['stds'][i],zz['coefficients'][i]) for i,h in enumerate(zz['horizons'])}
    files += [run/f'seed_{s}'/'matched.pt' for s in seeds];hashes.update({str(f):a.sha(f) for f in files})
    out=run/('v71b_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    if args.smoke:train=train.iloc[:1];args.epochs=1
    pd.concat([train,val]).to_csv(out/'split.csv',index=False)
    (out/'protocol.json').write_text(json.dumps(dict(args=vars(args),seeds=seeds,hashes=hashes,arms=ARMS,primary='aligned_latent vs direct_latent 2s historical_only',packet_bytes=1024,latent_bytes_fp32=C*30*30*4,supervision='endpoint loss through rollout plus aligned observed-support latent consistency',base='standalone decoder; frozen V60B evaluation only',pose='frozen anchor-conditioned ridge endpoints',stage_inputs='fixed anchor cloud and Fourier packet, projected to predicted pose'),default=str,indent=2))
    def prepare(r):
        d,t,pos,yaw,cmd=v.telemetry(r);ep=Path(r.path);records={v.key(z['image']):z for z in v.load(ep/'world_model/index.json')['records']};clouds=w.depth(ep,d,t,records)
        data=sorted(b.a.read(r,cal),key=lambda z:z[4][1]);data=data[:10] if args.smoke else data
        packet=p.empty();cursor=0;result=[]
        for x,u,y,_,key in data:
            sig,i,j,h=key
            while cursor<i:
                packet=c.update(packet,clouds[cursor],float(t[cursor]),1024,'fourier_residual');assert len(packet)<=1024;cursor+=1
            expanded=c.expand(packet);dt=np.diff(t[i:j+1]);commands=cmd[i:j];xs=[];us=[];ts=[];prev_c=pos[i];prev_y=yaw[i]
            for k in [k for k in sorted(motion) if k<h]+[h]:
                dd,uu=old.prefix(dt,commands,k/h) if k<h else (dt,commands)
                f,m,angle,plan=a.motion_input(t[:i+1],pos[:i+1],yaw[:i+1],cmd[:i+1],dd,uu,k,cal);q=a.predict(motion[k],f)
                cc=pos[i]+(m+complex(*q[:2]))*np.exp(1j*yaw[i]);hh=yaw[i]+angle+q[2]
                xs.append(p.retrieve(expanded,clouds[i],float(t[i]),cc,hh));us.append(plan);ts.append(transform(prev_c,prev_y,cc,hh));prev_c,prev_y=cc,hh
            assert np.array_equal(us[-1],u)
            masks=b.region_masks(torch.from_numpy(x[None]),(y[2]>0)[None]);masks={k:m[0] for k,m in masks.items()}
            if r.role=='val':
                for reg,mask in masks.items():
                    ref=refs[seeds[0]].loc[(*key,reg)];assert int(ref.truth)==int(((y[0]>0)&mask).sum()) and int(ref.valid_cells)==int(mask.sum())
            # Cache half precision stage inputs to reduce host RAM; frozen baseline uses exact final input.
            result.append((np.asarray(xs,dtype=np.float16),np.asarray(us,dtype='f'),np.asarray(ts,dtype='f'),y.astype(np.float16),key,masks,xs[-1].astype('f')))
        return result
    datasets={}
    for role,df in [('train',train),('val',val)]:
        data=[]
        for r in df.itertuples(index=False):
            print(role,r.episode,flush=True);data.extend(prepare(r))
        keys=[z[4] for z in data];assert keys and len(keys)==len(set(keys));datasets[role]=data
        if role=='val':assert set(keys)<=expected and (args.smoke or set(keys)==expected)
    assert not ({z[4][0] for z in datasets['train']}&{z[4][0] for z in datasets['val']})
    print('Windows',*[len(datasets[k]) for k in ('train','val')],flush=True)
    def batches(data,rng=None):
        groups={}
        for i,z in enumerate(data):groups.setdefault(len(z[0]),[]).append(i)
        blocks=[]
        for ids in groups.values():
            if rng is not None:rng.shuffle(ids)
            blocks.extend([ids[i:i+args.batch_size] for i in range(0,len(ids),args.batch_size)])
        if rng is not None:rng.shuffle(blocks)
        for ids in blocks:
            items=[data[i] for i in ids];yield items,[torch.from_numpy(np.stack([z[k] for z in items])).to(device,dtype=torch.float32) for k in (0,1,2,3,6)]
    rows=[];losses=[]
    for seed in seeds:
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        frozen=b.models(seed,'v52',device)['history'];frozen.load_state_dict(torch.load(run/f'seed_{seed}'/'matched.pt',map_location='cpu',weights_only=True)['learned_fourier_1024B']);frozen.eval().requires_grad_(False)
        init=Latent().to(device);nets={k:copy.deepcopy(init) for k in ARMS};opts={k:torch.optim.AdamW(m.parameters(),lr=args.lr) for k,m in nets.items()};folder=out/f'seed_{seed}';folder.mkdir()
        for epoch in range(args.epochs):
            totals=dict.fromkeys(ARMS,0.)
            for items,(x,u,tf,y,exact) in batches(datasets['train'],rng):
                
                for arm,m in nets.items():
                    m.train();opt=opts[arm];opt.zero_grad(set_to_none=True);pred,states=m(x,u,tf,arm,True);loss=b.a.objective(pred,y)+args.consistency*consistency(states,x,tf);assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step();totals[arm]+=float(loss.detach())*len(items)
            row=dict(seed=seed,epoch=epoch+1,**{k:v/len(datasets['train']) for k,v in totals.items()});losses.append(row);print(row,flush=True);pd.DataFrame(losses).to_csv(out/'loss.csv',index=False)
            torch.save({k:m.state_dict() for k,m in nets.items()},folder/'pending.pt');(folder/'pending.pt').replace(folder/'matched.pt')
        for m in nets.values():m.eval()
        with torch.inference_mode():
            for items,(x,u,tf,y,exact) in batches(datasets['val']):
                base=frozen(exact,u[:,-1]);preds={'frozen_fourier':base,**{k:m(x,u,tf,k) for k,m in nets.items()},'reset_latent':nets['aligned_latent'](x,u,tf,'reset_latent')}
                # Remove earlier retrieval inputs, preserving final retrieval and actions.
                preds['history_zero']=nets['aligned_latent'](torch.cat((torch.zeros_like(x[:,:-1]),x[:,-1:]),1),u,tf,'aligned_latent')
                for arm,zz in preds.items():
                    assert torch.isfinite(zz).all();pred=zz[:,0].cpu().numpy()>=0
                    for i,item in enumerate(items):
                        sig,anchor,target,h=item[4]
                        for reg,mask in item[5].items():rows.append(dict(seed=seed,episode=sig,anchor=anchor,target=target,horizon=h,task='perimeter',region=reg,method=arm,**b.counts(pred[i],item[3][0]>0,mask)))
        del nets,opts,frozen
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False);ep=b.summarize(df);ep.to_csv(out/'seed_episodes.csv',index=False)
    avg=ep.groupby(['episode','horizon','region','method'])[b.METRICS].mean().reset_index();avg.to_csv(out/'episodes.csv',index=False);s=avg.groupby(['horizon','region','method'])[b.METRICS].mean();s.to_csv(out/'summary.csv');print(s.xs('historical_only',level='region').dice.unstack().round(4));print('Full Dice',s.xs('full',level='region').dice.unstack().round(4))
    pairs=[];rng=np.random.default_rng(7101)
    for (h,reg),gg in avg.groupby(['horizon','region']):
        for metric in b.METRICS:
            pivot=gg.pivot(index='episode',columns='method',values=metric)
            for k,ref in [('aligned_latent','direct_latent'),('recurrent_latent','direct_latent'),('aligned_latent','recurrent_latent')]+[(k,'frozen_fourier') for k in ARMS]+[(k,'aligned_latent') for k in ('reset_latent','history_zero')]:
                delta=100*(pivot[k]-pivot[ref]).dropna().to_numpy();n=len(delta)
                if n:
                    lo,hi=np.percentile(delta[rng.integers(n,size=(5000,n))].mean(1),[2.5,97.5]) if n>1 else (np.nan,np.nan)
                    pairs.append(dict(horizon=h,region=reg,metric=metric,method=k,reference=ref,episodes=n,wins=int((delta>0).sum()),gain_pp=delta.mean(),low_pp=lo,high_pp=hi))
    pp=pd.DataFrame(pairs);pp.to_csv(out/'paired.csv',index=False);print(pp[(pp.horizon==2)&(pp.region=='historical_only')&(pp.metric=='dice')].to_string(index=False));assert all(a.sha(f)==h for f,h in hashes.items());print('Protected hashes passed. Latent state bytes FP32:',C*30*30*4,'Saved',out)
if __name__=='__main__':main()
