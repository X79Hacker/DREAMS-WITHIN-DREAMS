"""V70A: frozen Fourier memory with recursive geometry feedback and action branches.
Anchor-conditioned pose at every stage; no future observed geometry in forecast.
Counterfactual branches are unvalidated sensitivity diagnostics.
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

# V70A: anchored branching imagination, observed packet never modified by dreams.
ARMS=('current','unrestricted','fourier','recursive','recursive_no_memory')

def world_points(mask,center,heading):
    r,col=np.nonzero(mask)
    return center+((59.5-r)+1j*(59.5-col))/20*np.exp(1j*heading)

def prefix(dt,commands,fraction):
    end=float(np.sum(dt))*fraction
    used=np.minimum(dt,np.maximum(0,end-np.r_[0.,np.cumsum(dt)[:-1]]))
    keep=used>1e-10
    return used[keep],commands[keep]

def forecast(net,packet,observed,pt,pp,py,pc,dt,commands,h,cal,motion,device,recursive=False):
    # Only anchor-time history, packet, and supplied action plan enter this function.
    current=observed
    stages=[k for k in sorted(motion) if k<h] + [h] if recursive else [h]
    for k in stages:
        d,u=prefix(dt,commands,k/h) if k<h else (dt,commands)
        f,m,angle,plan=a.motion_input(pt,pp,py,pc,d,u,k,cal)
        q=a.predict(motion[k],f)
        center=pp[-1]+(m+complex(*q[:2]))*np.exp(1j*py[-1]);heading=py[-1]+angle+q[2]
        # Frozen observed packet; synthetic output is a separate transient input.
        x=p.retrieve(packet,current,float(pt[-1]),center,heading)
        with torch.inference_mode():
            logits=net(torch.from_numpy(x[None]).to(device),torch.from_numpy(plan[None]).to(device)).cpu().numpy()[0,0]
        assert np.isfinite(logits).all()
        mask=logits>=0
        current=world_points(mask,center,heading)
    return mask,center,heading

def self_test():
    mask=np.zeros((120,120),bool);mask[2,4]=True;mask[80,90]=True
    r,col,_=p.grid_indices(world_points(mask,2+3j,.7),2+3j,.7)
    assert set(zip(r,col))=={(2,4),(80,90)}
    d,u=prefix(np.array([.2,.3,.5]),np.ones((3,2)),.4)
    assert np.isclose(d.sum(),.4) and len(u)==2
    print('V70A grid inverse and causal command prefix tests passed')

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
    out=run/('v70a_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    (out/'protocol.json').write_text(json.dumps(dict(budget=BUDGET,primary='recursive vs fourier 2s historical_only', feedback='transient predicted boundary; no synthetic writes to observed packet', pose='same anchor-conditioned endpoint pose for all arms',decoder='same frozen V60B learned_fourier_1024B for all arms',hashes=hashes,smoke=args.smoke),indent=2))
    rows=[];usage=[];seen=set();branches=[]
    for r in val.itertuples(index=False):
        print('Development',r.episode,flush=True)
        d,t,pos,yaw,cmd=v.telemetry(r);records={v.key(z['image']):z for z in v.load(Path(r.path)/'world_model/index.json')['records']};clouds=w.depth(Path(r.path),d,t,records)
        data=sorted(b.a.read(r,cal),key=lambda z:z[4][1]);data=data[:10] if args.smoke else data
        packets={k:p.empty() for k in ('unrestricted','fourier')};cursor=0
        for x,u,y,_,key in data:
            sig,i,j,h=key;assert key in expected and key not in seen;seen.add(key)
            while cursor<i:
                for k,fn in [('unrestricted',lambda s,q,t:p.update(s,q,t)),('fourier',lambda s,q,t:c.update(s,q,t,BUDGET,'fourier_residual'))]:
                    start=time.perf_counter();packets[k]=fn(packets[k],clouds[cursor],float(t[cursor]));ms=(time.perf_counter()-start)*1000
                    usage.append(dict(episode=sig,frame=cursor,method=k,bytes=len(packets[k]),update_ms=ms,**(c.packet_stats(packets[k]) if k!='unrestricted' else {})))
                cursor+=1
            assert cursor==i
            f,m,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,h,cal);assert np.array_equal(u,plan)
            q=a.predict(motion[h],f);center=pos[i]+(m+complex(*q[:2]))*np.exp(1j*yaw[i]);heading=yaw[i]+angle+q[2]
            valid=y[2]>0;masks=b.region_masks(torch.from_numpy(x[None]),valid[None]);truth=y[0]>0
            for reg,mask in masks.items():
                old=refs[seeds[0]].loc[(*key,reg)];assert int(old.truth)==int((truth&mask[0]).sum()) and int(old.valid_cells)==int(mask.sum())
            observed=c.expand(packets['fourier']);before=packets['fourier']
            dt=np.diff(t[i:j+1]);commands=cmd[i:j]
            for seed,net in nets.items():
                for k,packet,rec in [('current',p.empty(),False),('unrestricted',packets['unrestricted'],False),('fourier',observed,False),('recursive',observed,True),('recursive_no_memory',p.empty(),True)]:
                    pred,cc,hh=forecast(net,packet,clouds[i],t[:i+1],pos[:i+1],yaw[:i+1],cmd[:i+1],dt,commands,h,cal,motion,device,rec)
                    assert abs(cc-center)<1e-8 and abs(hh-heading)<1e-8
                    for reg,mask in masks.items():rows.append(dict(seed=seed,episode=sig,anchor=i,target=j,horizon=h,task='perimeter',region=reg,method=k,**b.counts(pred,truth,mask[0])))
                # Alternate action branches are sensitivity diagnostics, not accuracy tests.
                if seed==seeds[0]:
                    for name,alt in [('stop',np.zeros_like(commands)),('reverse',-commands)]:
                        altmask,cc,hh=forecast(net,observed,clouds[i],t[:i+1],pos[:i+1],yaw[:i+1],cmd[:i+1],dt,alt,h,cal,motion,device,True)
                        branches.append(dict(episode=sig,anchor=i,target=j,horizon=h,branch=name,x=float(cc.real),y=float(cc.imag),yaw=float(hh),pred_cells=int(altmask.sum()),shift_m=float(abs(cc-center))))
            assert packets['fourier']==before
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
            for k,ref in [('recursive','fourier'),('recursive','recursive_no_memory'),('fourier','current'),('recursive','unrestricted')]:
                delta=100*(pivot[k]-pivot[ref]).dropna().to_numpy();n=len(delta)
                if n:
                    lo,hi=np.percentile(delta[rng.integers(n,size=(5000,n))].mean(1),[2.5,97.5]);pairs.append(dict(horizon=h,region=reg,metric=metric,method=k,reference=ref,episodes=n,wins=int((delta>0).sum()),gain_pp=delta.mean(),low_pp=lo,high_pp=hi))
    pp=pd.DataFrame(pairs);pp.to_csv(out/'paired.csv',index=False);print(pp[(pp.horizon==2)&(pp.region=='historical_only')&(pp.metric=='dice')].to_string(index=False))
    pd.DataFrame(branches).to_csv(out/'counterfactual_branches.csv',index=False);us=pd.DataFrame(usage);us.to_csv(out/'packet_updates.csv',index=False);print(us.groupby('method').bytes.agg(['mean','max']));print('Saved',out)
if __name__=='__main__':main()
