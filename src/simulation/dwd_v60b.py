"""Matched V60B fine-tuning; uses V60A causal retrieval and V56A objective."""
import argparse, copy, json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import dwd_v60a as a
b,v,w=a.b,a.v,a.w
ARMS=('full','learned_full','fourier_1024B','learned_fourier_1024B')

def prepare(r,cal,motion,smoke):
    ep=Path(r.path)
    d,t,pos,yaw,cmd=v.telemetry(r)
    records={v.key(z['image']):z for z in v.load(ep/'world_model/index.json')['records']}
    clouds=w.depth(ep,d,t,records)
    data=sorted(b.a.read(r,cal),key=lambda z:z[4][1])
    if smoke:data=data[:16]
    packet=a.persistent.empty();cursor=0;out=[]
    for x,u,y,h,key in data:
        sig,i,j,hor=key
        assert sig==r.sha256
        f,move,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,hor,cal)
        assert np.array_equal(u,plan)
        q=a.predict(motion[hor],f)
        center=pos[i]+move*np.exp(1j*yaw[i]);heading=yaw[i]+angle
        lc=pos[i]+(move+complex(*q[:2]))*np.exp(1j*yaw[i]);lh=heading+q[2]
        assert np.array_equal(x,w.features(clouds,t,i,center,heading))
        while cursor<i:
            packet=a.codec.update(packet,clouds[cursor],float(t[cursor]),1024,'fourier_residual')
            assert len(packet)<=1024
            cursor+=1
        assert cursor==i
        expanded=a.codec.expand(packet)
        xs=np.stack([x,w.features(clouds,t,i,lc,lh),a.persistent.retrieve(expanded,clouds[i],float(t[i]),center,heading),a.persistent.retrieve(expanded,clouds[i],float(t[i]),lc,lh)]).astype('f')
        assert np.isfinite(xs).all()
        out.append((xs,np.asarray(u,dtype='f'),np.asarray(y,dtype='f'),key))
    if not out:raise ValueError('Empty episode '+r.path)
    return out

def batch(data,ids,device):
    z=[data[i] for i in ids]
    return tuple(torch.from_numpy(np.stack([r[k] for r in z])).to(device) for k in range(3))

@torch.inference_mode()
def evaluate(data,nets,seed,device,bs,prefix):
    rows=[]
    for m in nets.values():m.eval()
    for start in range(0,len(data),bs):
        ids=list(range(start,min(start+bs,len(data))))
        x,u,y=batch(data,ids,device)
        yy=y.cpu().numpy();valid=yy[:,2]>0
        masks=b.region_masks(x[:,0],valid)
        for k,name in enumerate(ARMS):
            logits=nets[name](x[:,k],u).cpu().numpy()
            assert np.isfinite(logits).all()
            for i,idx in enumerate(ids):
                sig,anchor,target,hor=data[idx][3]
                meta=dict(seed=seed,episode=sig,anchor=anchor,target=target,horizon=hor,method=prefix+name)
                for region,mask in masks.items():
                    rows.append(dict(**meta,task='perimeter',region=region,**b.counts(logits[i,0]>=0,yy[i,0]>0,mask[i])))
                rows.append(dict(**meta,task='road',region='full',**b.counts(logits[i,1]>=0,yy[i,1]>0,valid[i])))
    return rows

def report(rows,out):
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False)
    ep=b.summarize(df);ep.to_csv(out/'seed_episodes.csv',index=False)
    avg=ep.groupby(['episode','horizon','task','region','method'])[b.METRICS].mean().reset_index()
    avg.to_csv(out/'episodes.csv',index=False)
    summary=avg.groupby(['horizon','task','region','method'])[b.METRICS].mean();summary.to_csv(out/'summary.csv')
    print(summary.xs((2.,'perimeter','historical_only'),level=('horizon','task','region')).round(4))
    print(summary.xs(('perimeter','full'),level=('task','region')).dice.unstack('method').round(4))
    pairs=[('learned_full','full'),('learned_fourier_1024B','fourier_1024B')]+[(k,'frozen_'+k) for k in ARMS]
    rng=np.random.default_rng(6002);rows=[]
    for (hor,task,region),g in avg.groupby(['horizon','task','region']):
        for metric in b.METRICS:
            p=g.pivot(index='episode',columns='method',values=metric)
            for k,ref in pairs:
                delta=(p[k]-p[ref]).dropna().to_numpy()*100;n=len(delta)
                if not n:continue
                lo,hi=np.percentile(delta[rng.integers(0,n,(5000,n))].mean(1),[2.5,97.5])
                rows.append(dict(horizon=hor,task=task,region=region,metric=metric,method=k,reference=ref,episodes=n,wins=int((delta>0).sum()),gain_pp=delta.mean(),low_pp=lo,high_pp=hi))
    p=pd.DataFrame(rows);p.to_csv(out/'paired.csv',index=False)
    print('Primary: learned_full vs full; compressed comparison secondary. Descriptive episode bootstrap.')
    print(p[(p.horizon==2)&(p.task=='perimeter')&(p.region=='historical_only')&(p.metric=='dice')].to_string(index=False))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True,help='Completed V56A directory')
    ap.add_argument('--epochs',type=int,default=4);ap.add_argument('--batch-size',type=int,default=8);ap.add_argument('--lr',type=float,default=0.0003)
    ap.add_argument('--smoke',action='store_true');ap.add_argument('--cpu',action='store_true');args=ap.parse_args()
    if min(args.epochs,args.batch_size)<1 or not 0<args.lr<.1:ap.error('Invalid training settings')
    a.self_test();device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    if device=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    run=args.run.resolve();train,val,seeds,frozen,refs,expected,hashes,cal=a.load_run(run,args.smoke,device)
    out=run/('v60b_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    if args.smoke:args.epochs=1
    (out/'protocol.json').write_text(json.dumps(dict(args=vars(args),seeds=seeds,source_sha256=hashes,primary='2s historical_only perimeter Dice learned_full vs full',motion='refit V60A on native train only',budget=1024),default=str,indent=2))
    motion=a.fit_motion(train,cal,out)
    if args.smoke:train=train.iloc[:1]
    pd.concat([train,val]).to_csv(out/'split.csv',index=False)
    data={}
    for role,split in [('train',train),('val',val)]:
        data[role]=[]
        for r in split.itertuples(index=False):
            print(role,r.episode,flush=True);data[role].extend(prepare(r,cal,motion,args.smoke))
    tk=[z[3] for z in data['train']];vk=[z[3] for z in data['val']]
    assert len(set(tk))==len(tk) and len(set(vk))==len(vk)
    assert not ({k[0] for k in tk}&{k[0] for k in vk})
    assert set(vk)<=expected and (args.smoke or set(vk)==expected)
    # Verify fixed masks and targets against saved reference counts before training.
    for z in data['val']:
        sig,i,j,h=z[3];valid=z[2][2]>0
        masks=b.region_masks(torch.from_numpy(z[0][0:1]),valid[None])
        for region,mask in masks.items():
            old=refs[seeds[0]].loc[(sig,i,j,h,region)]
            assert int(old.truth)==int(((z[2][0]>0)&mask[0]).sum()) and int(old.valid_cells)==int(mask.sum())
    print('Windows',len(tk),len(vk),'fixed support audit passed',flush=True)
    rows=[];losses=[]
    for seed in seeds:
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        nets={k:copy.deepcopy(frozen[seed]) for k in ARMS}
        rows.extend(evaluate(data['val'],nets,seed,device,args.batch_size,'frozen_'))
        opts={k:torch.optim.AdamW(m.parameters(),lr=args.lr) for k,m in nets.items()}
        folder=out/f'seed_{seed}';folder.mkdir()
        for epoch in range(args.epochs):
            order=rng.permutation(len(tk));total=dict.fromkeys(ARMS,0.)
            for start in range(0,len(order),args.batch_size):
                x,u,y=batch(data['train'],order[start:start+args.batch_size],device)
                for k,name in enumerate(ARMS):
                    m=nets[name];m.train();opt=opts[name];opt.zero_grad(set_to_none=True)
                    loss=b.a.objective(m(x[:,k],u),y)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
                    total[name]+=float(loss.detach())*len(x)
            row=dict(seed=seed,epoch=epoch+1,**{k:v/len(tk) for k,v in total.items()});losses.append(row);print(row,flush=True)
            pd.DataFrame(losses).to_csv(out/'loss.csv',index=False)
            tmp=folder/'pending.pt';torch.save({k:m.state_dict() for k,m in nets.items()},tmp);tmp.replace(folder/'matched.pt')
        rows.extend(evaluate(data['val'],nets,seed,device,args.batch_size,''))
        del nets,opts
    report(rows,out)
    if any(a.sha(p)!=h for p,h in hashes.items()):raise ValueError('Protected input changed')
    print('Integrity passed. Development only. Saved',out)

if __name__=='__main__':main()
