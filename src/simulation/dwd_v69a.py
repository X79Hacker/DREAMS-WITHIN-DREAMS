"""V69A: bounded age-tiered Fourier memory, frozen matched decoder.
No new motion training. Past simulator pose/depth and planned commands supplied.
STM/MTM/LTM are age tiers, not neural modules. All persistent state is bytes.
"""
import argparse, json, time
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import dwd_v60a as a
import dwd_v67a as g
c,p,b,v,w=a.codec,a.persistent,a.b,a.v,a.w
BUDGET=1024
ARMS=('current','unrestricted','fourier','tiered')

def tiered_update(packet,points,t,budget=BUDGET):
    clock,cells=c.decode(packet)
    if not np.isfinite(t) or t<=clock:raise ValueError('Nonmonotonic clock')
    q=np.asarray(points,complex);xy=np.floor(np.c_[q.real,q.imag]*20)
    if not np.isfinite(xy).all() or np.any(abs(xy)>32767):raise ValueError('Invalid points')
    for k in map(tuple,np.unique(xy.astype(int),axis=0)):
        cells[k]=(min(6,cells.get(k,(0,0))[0]+1),t)
    tiers=[{}, {}, {}]
    for k,m in cells.items():
        age=t-m[1];tiers[0 if age<=.5 else 1 if age<=3 else 2][k]=m
    queues=[]
    for tier in tiers:
        groups=list(c.fixed.chains(tier));groups.sort(key=lambda z:(-max(tier[k][0] for k in z),-max(tier[k][1] for k in z),z[0]))
        tiles={}
        for z in groups:tiles.setdefault((z[0][0]//10,z[0][1]//10),[]).append(z)
        queues.append([c.encode_group(gs[i],tier,t,'fourier_residual') for i in range(max(map(len,tiles.values()),default=0)) for gs in tiles.values() if i<len(gs)])
    header=len(c.MAGIC)+c.H.size; available=budget-header
    if available<0:raise ValueError('Budget too small')
    selected=[];used=0;remaining=[]
    for queue,fraction in zip(queues,(.25,.35,.40)):
        n=0;rest=[]
        for rec in queue:
            if n+len(rec)<=int(available*fraction):selected.append(rec);n+=len(rec)
            else:rest.append(rec)
        used+=n;remaining.append(rest)
    # Reclaim unused capacity across tiers, without duplicating records.
    for i in range(max(map(len,remaining),default=0)):
        for queue in remaining:
            if i<len(queue) and used+len(queue[i])<=available:
                selected.append(queue[i]);used+=len(queue[i])
    result=c.MAGIC+c.H.pack(t,len(selected))+b''.join(selected)
    assert len(result)<=budget
    return result

def self_test():
    s=p.empty()
    for i in range(30):
        q=np.arange(40)*.05+1j*i*.05;s=tiered_update(s,q,i*.2)
        clock,cells=c.decode(s);assert clock==i*.2 and len(s)<=BUDGET and cells
    assert tiered_update(p.empty(),np.array([0j]),0)==tiered_update(p.empty(),np.array([0j]),0)
    try:tiered_update(s,np.array([0j]),clock)
    except ValueError:pass
    else:raise AssertionError('Clock guard')
    print('V69A packet budget, deterministic update and clock tests passed')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path,default=g.DEFAULT);ap.add_argument('--smoke',action='store_true');ap.add_argument('--self-test',action='store_true');ap.add_argument('--cpu',action='store_true');args=ap.parse_args();self_test()
    if args.self_test:return
    run=args.run.resolve();device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    train,val,seeds,_,refs,expected,hashes,cal=a.load_run(run.parent,args.smoke,device)
    split=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    assert set(split.role)=={'train','val'} and set(split[split.role=='train'].sha256)==set(train.sha256) and set(split[split.role=='val'].sha256)=={k[0] for k in expected}
    assert not any('bev model1' in str(x).lower() for x in split.path)
    files=[run/f for f in ('split.csv','motion_residual.npz','motion_train_windows.csv','windows.csv')]
    assert set(pd.read_csv(files[2]).episode)==set(train.sha256)
    with np.load(files[1],allow_pickle=False) as z:motion={float(h):(z['means'][i],z['stds'][i],z['coefficients'][i]) for i,h in enumerate(z['horizons'])}
    nets={}
    for seed in seeds:
        path=run/f'seed_{seed}'/'matched.pt';files.append(path)
        net=b.models(seed,'v52',device)['history'];net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['learned_fourier_1024B']);net.eval();nets[seed]=net
    hashes.update({str(f):a.sha(f) for f in files})
    out=run/('v69a_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    (out/'protocol.json').write_text(json.dumps(dict(budget=BUDGET,age_tiers_s=[.5,3],fractions=[.25,.35,.4],primary='tiered vs fourier 2s historical_only',decoder='same frozen V60B learned_fourier_1024B for all arms',hashes=hashes,smoke=args.smoke),indent=2))
    rows=[];usage=[];seen=set()
    for r in val.itertuples(index=False):
        print('Development',r.episode,flush=True)
        d,t,pos,yaw,cmd=v.telemetry(r);records={v.key(z['image']):z for z in v.load(Path(r.path)/'world_model/index.json')['records']};clouds=w.depth(Path(r.path),d,t,records)
        data=sorted(b.a.read(r,cal),key=lambda z:z[4][1]);data=data[:10] if args.smoke else data
        packets={k:p.empty() for k in ARMS[1:]};cursor=0
        for x,u,y,_,key in data:
            sig,i,j,h=key;assert key in expected and key not in seen;seen.add(key)
            while cursor<i:
                for k,fn in [('unrestricted',lambda s,q,t:p.update(s,q,t)),('fourier',lambda s,q,t:c.update(s,q,t,BUDGET,'fourier_residual')),('tiered',tiered_update)]:
                    start=time.perf_counter();packets[k]=fn(packets[k],clouds[cursor],float(t[cursor]));ms=(time.perf_counter()-start)*1000
                    usage.append(dict(episode=sig,frame=cursor,method=k,bytes=len(packets[k]),update_ms=ms,**(c.packet_stats(packets[k]) if k!='unrestricted' else {})))
                cursor+=1
            assert cursor==i
            f,m,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,h,cal);assert np.array_equal(u,plan)
            q=a.predict(motion[h],f);center=pos[i]+(m+complex(*q[:2]))*np.exp(1j*yaw[i]);heading=yaw[i]+angle+q[2]
            inputs=[p.retrieve(p.empty(),clouds[i],t[i],center,heading),p.retrieve(packets['unrestricted'],clouds[i],t[i],center,heading)]+[p.retrieve(c.expand(packets[k]),clouds[i],t[i],center,heading) for k in ('fourier','tiered')]
            valid=y[2]>0;masks=b.region_masks(torch.from_numpy(x[None]),valid[None]);truth=y[0]>0
            for reg,mask in masks.items():
                old=refs[seeds[0]].loc[(*key,reg)];assert int(old.truth)==int((truth&mask[0]).sum()) and int(old.valid_cells)==int(mask.sum())
            xx=torch.from_numpy(np.stack(inputs)).to(device);uu=torch.from_numpy(np.repeat(u[None],len(ARMS),axis=0).astype('f')).to(device)
            with torch.inference_mode():
                for seed,net in nets.items():
                    logits=net(xx,uu).cpu().numpy();assert np.isfinite(logits).all()
                    for k,pred in zip(ARMS,logits):
                        for reg,mask in masks.items():rows.append(dict(seed=seed,episode=sig,anchor=i,target=j,horizon=h,task='perimeter',region=reg,method=k,**b.counts(pred[0]>=0,truth,mask[0])))
        print('Windows',len(seen),flush=True)
    assert seen and (args.smoke or seen==expected)
    assert all(a.sha(f)==h for f,h in hashes.items())
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False);ep=b.summarize(df);ep.to_csv(out/'seed_episodes.csv',index=False)
    avg=ep.groupby(['episode','horizon','region','method'])[b.METRICS].mean().reset_index();avg.to_csv(out/'episodes.csv',index=False)
    s=avg.groupby(['horizon','region','method'])[b.METRICS].mean();s.to_csv(out/'summary.csv');print(s.xs('historical_only',level='region').round(4));print('Full Dice',s.xs('full',level='region').dice.unstack().round(4))
    rng=np.random.default_rng(6901);pairs=[]
    for (h,reg),gg in avg.groupby(['horizon','region']):
        for metric in b.METRICS:
            pivot=gg.pivot(index='episode',columns='method',values=metric)
            for k,ref in [('tiered','fourier'),('tiered','current'),('fourier','current'),('tiered','unrestricted')]:
                delta=100*(pivot[k]-pivot[ref]).dropna().to_numpy();n=len(delta)
                if n:
                    lo,hi=np.percentile(delta[rng.integers(n,size=(5000,n))].mean(1),[2.5,97.5]);pairs.append(dict(horizon=h,region=reg,metric=metric,method=k,reference=ref,episodes=n,wins=int((delta>0).sum()),gain_pp=delta.mean(),low_pp=lo,high_pp=hi))
    pp=pd.DataFrame(pairs);pp.to_csv(out/'paired.csv',index=False);print(pp[(pp.horizon==2)&(pp.region=='historical_only')&(pp.metric=='dice')].to_string(index=False))
    us=pd.DataFrame(usage);us.to_csv(out/'packet_updates.csv',index=False);print(us.groupby('method').bytes.agg(['mean','max']));print('Saved',out)
if __name__=='__main__':main()
