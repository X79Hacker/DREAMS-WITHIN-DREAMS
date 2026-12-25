"""Frozen multi-horizon agreement diagnostic. No training or held-out access."""
import argparse, json, time
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates, maximum_filter
from scipy.special import expit

R,C=np.indices((120,120),dtype=float)
GRID=((59.5-R)+1j*(59.5-C))/20
ARMS=('calibrated','threshold_only','consensus','conservative')

def warp(z,source_center,source_yaw,target_center,target_yaw):
    q=(target_center+GRID*np.exp(1j*target_yaw)-source_center)*np.exp(-1j*source_yaw)
    rr=59.5-20*q.real;cc=59.5-20*q.imag
    valid=(rr>=-1e-7)&(rr<=119+1e-7)&(cc>=-1e-7)&(cc<=119+1e-7)
    return map_coordinates(z,[rr.clip(0,119),cc.clip(0,119)],order=1,mode='nearest'),valid

def refine(logits,earlier,center,yaw,threshold):
    prob=expit(logits-threshold); total=np.zeros_like(prob); count=np.zeros_like(prob)
    for z,c,h in earlier:
        # One-cell tolerance for registration error; exclude edge coverage.
        q,v=warp(maximum_filter(expit(z-threshold),size=3),c,h,center,yaw)
        total+=q*v;count+=v
    agreement=np.divide(total,count,out=np.full_like(total,.5),where=count>0)
    base=logits>=threshold
    return dict(calibrated=base,threshold_only=logits>=threshold+.25,
                consensus=(logits-threshold+.75*(2*agreement-1))>=0,
                conservative=base & ((count==0)|(agreement>=.35)|(prob>=.75)))

def self_test():
    z=np.zeros((120,120));z[60,60]=1
    q,v=warp(z,0j,0,0j,0);assert np.allclose(q,z) and v.all()
    q,v=warp(z,0j,0,.05+0j,0);assert np.unravel_index(q.argmax(),q.shape)==(61,60) and not v[0].all()
    z=np.ones((120,120));p=refine(z,[],0j,0,.5);assert np.array_equal(p['calibrated'],p['consensus']) and np.array_equal(p['calibrated'],p['conservative'])
    print('V72A identity, translation, coverage and no-evidence tests passed')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path);ap.add_argument('--smoke',action='store_true');ap.add_argument('--self-test',action='store_true');ap.add_argument('--cpu',action='store_true');args=ap.parse_args();self_test()
    if args.self_test:return
    import torch
    import dwd_v61a as s
    import dwd_v70a as old
    import dwd_v67a as g
    a,b=s.a,s.b;v,w=a.v,a.w;p=a.persistent
    run=(args.run or g.DEFAULT).resolve();device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    # Load full manifest even for smoke; restrict evaluation afterwards.
    from types import SimpleNamespace
    tr,va,seeds,motion,cal,expected,ref,hashes=s.load_source(run,SimpleNamespace(smoke=False),device)
    if any('bev model1' in x.lower() for x in list(tr.path)+list(va.path)):raise ValueError('Excluded dataset')
    if args.smoke:va=va.iloc[:1];seeds=seeds[:1]
    nets={}
    for seed in seeds:
        net=b.models(seed,'v52',device)['history'];net.load_state_dict(torch.load(run/f'seed_{seed}'/'matched.pt',map_location='cpu',weights_only=True)['learned_fourier_1024B'],strict=True);net.eval();nets[seed]=net
    out=run/('v72a_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    (out/'protocol.json').write_text(json.dumps(dict(threshold=.5,arms=ARMS,primary='2s historical_only Dice',budget=1024,weights='frozen V60B',earlier='same anchor, command prefix only, no recursive feedback',hashes=hashes,smoke=args.smoke),indent=2))
    rows=[];seen=set();usage=[];drift=0
    for r in va.itertuples(index=False):
        d,t,pos,yaw,cmd=v.telemetry(r);records={v.key(z['image']):z for z in v.load(Path(r.path)/'world_model/index.json')['records']};clouds=w.depth(Path(r.path),d,t,records)
        data=sorted(b.a.read(r,cal),key=lambda z:z[4][1]);data=data[:10] if args.smoke else data
        packet=p.empty();cursor=0
        for x,u,y,_,key in data:
            sig,i,j,h=key;assert key in expected and key not in seen;seen.add(key)
            while cursor<i:
                packet=a.codec.update(packet,clouds[cursor],float(t[cursor]),1024,'fourier_residual');assert len(packet)<=1024;usage.append(len(packet));cursor+=1
            expanded=a.codec.expand(packet);dt=np.diff(t[i:j+1]);commands=cmd[i:j];truth=y[0]>0;masks=b.region_masks(torch.from_numpy(x[None]),(y[2]>0)[None]);before=packet
            stages=[]
            for k in sorted(motion):
                if k>h:continue
                dd,uu=old.prefix(dt,commands,k/h) if k<h else (dt,commands)
                f,m,angle,plan=a.motion_input(t[:i+1],pos[:i+1],yaw[:i+1],cmd[:i+1],dd,uu,k,cal);q=a.predict(motion[k],f)
                center=pos[i]+(m+complex(*q[:2]))*np.exp(1j*yaw[i]);heading=yaw[i]+angle+q[2]
                features=p.retrieve(expanded,clouds[i],float(t[i]),center,heading)
                if k==h:assert np.array_equal(u,plan)
                stages.append((features,plan,center,heading))
            for seed,net in nets.items():
                preds=[]
                with torch.inference_mode():
                    for features,plan,center,heading in stages:
                        z=net(torch.from_numpy(features[None]).to(device),torch.from_numpy(plan[None]).to(device)).cpu().numpy()[0,0];assert np.isfinite(z).all();preds.append((z,center,heading))
                z,center,heading=preds[-1]
                for region,mask in masks.items():
                    m=mask[0];reference=ref.loc[(seed,*key,region)];ct=b.counts(z>=0,truth,m)
                    assert ct['truth']==int(reference.truth) and ct['valid_cells']==int(reference.valid_cells)
                    drift=max(drift,abs(ct['tp']-int(reference.tp)),abs(ct['pred']-int(reference.pred)))
                    for name,pred in refine(z,preds[:-1],center,heading,.5).items():
                        rows.append(dict(seed=seed,episode=sig,anchor=i,target=j,horizon=h,task='perimeter',region=region,method=name,**b.counts(pred,truth,m)))
            assert packet==before
        print('Development',r.episode,'windows',len(seen),flush=True)
    assert seen and (args.smoke or seen==expected);assert all(a.sha(f)==h for f,h in hashes.items())
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False);ep=b.summarize(df);ep.to_csv(out/'seed_episodes.csv',index=False)
    metrics=b.METRICS+['fp','pred','truth'];avg=ep.groupby(['episode','horizon','region','method'])[metrics].mean().reset_index();avg.to_csv(out/'episodes.csv',index=False)
    summary=avg.groupby(['horizon','region','method'])[metrics].mean();summary.to_csv(out/'summary.csv');print(summary.xs((2.,'historical_only'),level=('horizon','region')).round(4) if 2. in avg.horizon.values else summary.round(4))
    rng=np.random.default_rng(7201);pairs=[]
    for (h,reg),gg in avg.groupby(['horizon','region']):
        for metric in b.METRICS:
            pivot=gg.pivot(index='episode',columns='method',values=metric)
            for name in ARMS[1:]:
                delta=100*(pivot[name]-pivot.calibrated).dropna().to_numpy();n=len(delta)
                if n:
                    lo,hi=np.percentile(delta[rng.integers(n,size=(5000,n))].mean(1),[2.5,97.5]);pairs.append(dict(horizon=h,region=reg,metric=metric,method=name,episodes=n,wins=int((delta>0).sum()),gain_pp=delta.mean(),low_pp=lo,high_pp=hi))
    pairs=pd.DataFrame(pairs);pairs.to_csv(out/'paired.csv',index=False);print(pairs[(pairs.horizon==2)&(pairs.region=='historical_only')&(pairs.metric=='dice')].to_string(index=False));print('Uncalibrated replay max count drift',drift,'packet mean/max',np.mean(usage),max(usage,default=0));print('Protected hashes passed. Saved',out)
    if drift:print('WARNING: replay differs; compare within-run baselines only.')
if __name__=='__main__':main()
