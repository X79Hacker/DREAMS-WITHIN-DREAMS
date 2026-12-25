"""Matched V73D fine-tuning on all eligible 2s training windows; dev only."""
import argparse, copy, json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import dwd_v73b as correction
from dwd_v73c import ARMS
import dwd_v60a as a
import dwd_v67a as g
b,v,w,p,c=a.b,a.v,a.w,a.persistent,a.codec

def prepare(r,cal,motion,limit=None):
    d,t,pos,yaw,cmd=v.telemetry(r)
    records={v.key(z['image']):z for z in v.load(Path(r.path)/'world_model/index.json')['records']}
    clouds=w.depth(Path(r.path),d,t,records)
    data=sorted([z for z in b.a.read(r,cal) if abs(float(z[4][3])-2)<1e-6],key=lambda z:z[4][1])
    if limit and data:data=[data[i] for i in np.unique(np.linspace(0,len(data)-1,min(limit,len(data)),dtype=int))]
    packets={k:p.empty() for k in ARMS};cursor=0;out=[]
    def corrected(i):
        q=np.asarray(clouds[i],complex);n,conf=correction.normals(q,pos[i])
        return {k:correction.correct(q,n,conf,*spec) for k,spec in ARMS.items()}
    for x,u,y,_,key in data:
        sig,i,j,h=key;assert sig==r.sha256
        while cursor<i:
            for k,q in corrected(cursor).items():
                packets[k]=c.update(packets[k],q,float(t[cursor]),1024,'fourier_residual');assert len(packets[k])<=1024
            cursor+=1
        f,m,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,h,cal);assert np.array_equal(u,plan)
        res=a.predict(motion[h],f);center=pos[i]+(m+complex(*res[:2]))*np.exp(1j*yaw[i]);heading=yaw[i]+angle+res[2]
        xs=np.stack([p.retrieve(c.expand(packets[k]),q,float(t[i]),center,heading) for k,q in corrected(i).items()]).astype('f')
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
                pred=net(x[:,k],u).cpu().numpy();assert np.isfinite(pred).all()
                for i,idx in enumerate(ids):
                    sig,anchor,target,h=data[idx][3]
                    for reg,mask in data[idx][4].items():
                        rows.append(dict(seed=seed,episode=sig,anchor=anchor,target=target,horizon=h,task='perimeter',region=reg,method=f'{phase}_{trained}_on_{inp}',**b.counts(pred[i,0]>=0,yy[i,0]>0,mask)))
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path);ap.add_argument('--smoke',action='store_true');ap.add_argument('--cpu',action='store_true');ap.add_argument('--epochs',type=int,default=4);ap.add_argument('--batch-size',type=int,default=4);ap.add_argument('--lr',type=float,default=3e-4);args=ap.parse_args()
    if min(args.epochs,args.batch_size)<1 or not 0<args.lr<.1:ap.error('Invalid training settings')
    correction.self_test();device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    run=(args.run or g.DEFAULT).resolve();train,val,seeds,_,refs,expected,hashes,cal=a.load_run(run.parent,False,device)
    split=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    assert set(split.role)=={'train','val'} and set(split[split.role=='train'].sha256)==set(train.sha256) and set(split[split.role=='val'].sha256)==set(val.sha256)
    assert not set(train.sha256)&set(val.sha256) and not any('bev model1' in str(x).lower() for x in split.path)
    files=[run/f for f in ('split.csv','motion_residual.npz','motion_train_windows.csv','windows.csv')]+[run/f'seed_{s}'/'matched.pt' for s in seeds]
    hashes.update({str(f):a.sha(f) for f in files})
    with np.load(files[1],allow_pickle=False) as z:motion={float(h):(z['means'][i],z['stds'][i],z['coefficients'][i]) for i,h in enumerate(z['horizons'])}
    out=run/('v73d_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    if args.smoke:args.epochs=1;seeds=seeds[:1];train=train.iloc[:1];val=val.iloc[:1]
    (out/'protocol.json').write_text(json.dumps(dict(args=vars(args),arms=ARMS,seeds=list(seeds),budget=1024,primary='matched fine-tuned adaptive vs matched fine-tuned raw, learned pose, historical_only Dice',train='all eligible 2s windows',dev='four V73C windows per episode',hashes=hashes),default=str,indent=2))
    data={};coverage=[]
    for role,table in [('train',train),('val',val)]:
        data[role]=[]
        for r in table.itertuples(index=False):
            z=prepare(r,cal,motion,4 if role=='val' or args.smoke else None)
            coverage.append(dict(role=role,episode=r.episode,windows=len(z)));print(role,r.episode,len(z),flush=True)
            if role=='val':assert z,'Missing dev episode'
            data[role].extend(z)
        assert data[role],f'Empty {role}'
    pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
    for role in data:
        keys=[z[3] for z in data[role]];assert len(keys)==len(set(keys))
    for z in data['val']:
        assert z[3] in expected
        for reg,mask in z[4].items():
            old=refs[seeds[0]].loc[(*z[3],reg)];assert int(old.truth)==int(((z[2][0]>0)&mask).sum()) and int(old.valid_cells)==int(mask.sum())
    rows=[];losses=[]
    for seed in seeds:
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        base=b.models(seed,'v52',device)['history'];base.load_state_dict(torch.load(run/f'seed_{seed}'/'matched.pt',map_location='cpu',weights_only=True)['learned_fourier_1024B'])
        rows.extend(evaluate(data['val'],{'raw':base},seed,device,args.batch_size,'frozen'))
        nets={k:copy.deepcopy(base) for k in ARMS};opts={k:torch.optim.AdamW(net.parameters(),lr=args.lr) for k,net in nets.items()}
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
                for ref in ['frozen_raw_on_raw','tuned_raw_on_raw']:
                    if name==ref:continue
                    delta=100*(wide[name]-wide[ref]).dropna().to_numpy();n=len(delta)
                    if n:
                        lo,hi=np.quantile(rng.choice(delta,(10000,n),replace=True).mean(1),[.025,.975]);pairs.append(dict(region=reg,metric=metric,method=name,reference=ref,n=n,gain_pp=delta.mean(),wins=int((delta>0).sum()),lo=lo,hi=hi))
    pp=pd.DataFrame(pairs);pp.to_csv(out/'paired.csv',index=False);print(pp[(pp.region=='historical_only')&(pp.metric=='dice')].to_string(index=False))
    assert all(a.sha(f)==h for f,h in hashes.items()),'Protected file changed';print('Protected hashes passed. Saved',out)
if __name__=='__main__':main()
