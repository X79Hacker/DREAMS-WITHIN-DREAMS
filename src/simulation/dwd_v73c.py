"""Frozen V60B decoder, V73B locked corrections, matched development windows."""
import argparse,json
from pathlib import Path
from datetime import datetime
import numpy as np

ARMS={'raw':(0,False),'fixed_6':(6,False),'adaptive_8':(8,True)}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path);ap.add_argument('--smoke',action='store_true');ap.add_argument('--cpu',action='store_true');ap.add_argument('--self-test',action='store_true');args=ap.parse_args()
    import torch,pandas as pd
    import dwd_v73b as correction
    import dwd_v60a as a,dwd_v67a as g
    correction.self_test()
    if args.self_test:return
    b,v,w,p,c=a.b,a.v,a.w,a.persistent,a.codec
    run=(args.run or g.DEFAULT).resolve();device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    train,val,seeds,_,refs,expected,hashes,cal=a.load_run(run.parent,False,device)
    split=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    assert set(split.role)=={'train','val'} and set(split[split.role=='val'].sha256)=={k[0] for k in expected}
    assert set(split[split.role=='train'].sha256)==set(train.sha256)
    assert not any('bev model1' in str(x).lower() for x in split.path)
    files=[run/f for f in ('split.csv','motion_residual.npz','motion_train_windows.csv','windows.csv')]
    with np.load(files[1],allow_pickle=False) as z:motion={float(h):(z['means'][i],z['stds'][i],z['coefficients'][i]) for i,h in enumerate(z['horizons'])}
    nets={}
    for seed in seeds:
        path=run/f'seed_{seed}'/'matched.pt';files.append(path)
        net=b.models(seed,'v52',device)['history'];net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['learned_fourier_1024B']);net.eval();nets[seed]=net
    hashes.update({str(f):a.sha(f) for f in files})
    out=run/('v73c_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    (out/'protocol.json').write_text(json.dumps(dict(arms=ARMS,budget=1024,selection='locked from completed V73B training calibration',primary='learned pose, frozen decoder, historical_only, 2s',oracle='diagnostic only',smoke=args.smoke,hashes=hashes,windows='same four per episode as V73B; smoke one'),indent=2))
    rows=[];seen=set();usage=[]
    for r in (val.iloc[:1] if args.smoke else val).itertuples(index=False):
        d,t,pos,yaw,cmd=v.telemetry(r);records={v.key(z['image']):z for z in v.load(Path(r.path)/'world_model/index.json')['records']};clouds=w.depth(Path(r.path),d,t,records)
        data=sorted([z for z in b.a.read(r,cal) if abs(float(z[4][3])-2)<1e-6],key=lambda z:z[4][1]);assert data,r.episode
        ids=np.unique(np.linspace(0,len(data)-1,min(len(data),1 if args.smoke else 4),dtype=int));packets={k:p.empty() for k in ARMS};cursor=0
        for idx in ids:
            x,u,y,_,key=data[idx];sig,i,j,h=key;assert key in expected and key not in seen;seen.add(key)
            while cursor<i:
                q=np.asarray(clouds[cursor],complex);n,conf=correction.normals(q,pos[cursor])
                for k,(cm,adaptive) in ARMS.items():
                    packets[k]=c.update(packets[k],correction.correct(q,n,conf,cm,adaptive),float(t[cursor]),1024,'fourier_residual');assert len(packets[k])<=1024
                    usage.append(dict(episode=sig,frame=cursor,arm=k,bytes=len(packets[k])))
                cursor+=1
            q=np.asarray(clouds[i],complex);n,conf=correction.normals(q,pos[i]);f,m,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,h,cal);assert np.array_equal(u,plan)
            res=a.predict(motion[h],f);center=pos[i]+(m+complex(*res[:2]))*np.exp(1j*yaw[i]);heading=yaw[i]+angle+res[2]
            truth=y[0]>0;masks=b.region_masks(torch.from_numpy(x[None]),(y[2]>0)[None])
            for reg,mask in masks.items():
                old=refs[seeds[0]].loc[(*key,reg)];assert int(old.truth)==int((truth&mask[0]).sum()) and int(old.valid_cells)==int(mask.sum())
            for k,(cm,adaptive) in ARMS.items():
                current=correction.correct(q,n,conf,cm,adaptive);packet=c.expand(packets[k])
                for pose,pc,ph in [('learned',center,heading),('oracle_pose',pos[j],yaw[j])]:
                    inp=p.retrieve(packet,current,float(t[i]),pc,ph)
                    for seed,net in nets.items():
                        with torch.inference_mode():logits=net(torch.from_numpy(inp[None]).to(device),torch.from_numpy(plan[None]).to(device)).cpu().numpy()[0,0]
                        assert np.isfinite(logits).all()
                        for reg,mask in masks.items():
                            for stage,pred in [('retrieval',inp[1]>0),('decoder',logits>=0)]:
                                rows.append(dict(seed=seed,episode=sig,anchor=i,target=j,horizon=h,task='perimeter',region=reg,method=k,pose=pose,stage=stage,**b.counts(pred,truth,mask[0])))
            print('Audited',r.episode,i,j,flush=True)
    assert seen and (args.smoke or {k[0] for k in seen}==set(val.sha256))
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False)
    parts=[]
    for (pose,stage),group in df.groupby(['pose','stage']):
        ep=b.summarize(group);ep['pose']=pose;ep['stage']=stage;parts.append(ep)
    ep=pd.concat(parts,ignore_index=True);ep.to_csv(out/'seed_episodes.csv',index=False)
    avg=ep.groupby(['episode','horizon','region','method','pose','stage'])[b.METRICS].mean().reset_index();avg.to_csv(out/'episodes.csv',index=False)
    summary=avg.groupby(['pose','stage','region','method'])[b.METRICS].mean();summary.to_csv(out/'summary.csv');print(summary.xs('historical_only',level='region').round(4))
    rng=np.random.default_rng(73);pairs=[]
    for (pose,stage,reg),group in avg.groupby(['pose','stage','region']):
        for metric in b.METRICS:
            wide=group.pivot(index='episode',columns='method',values=metric)
            for k in ('fixed_6','adaptive_8'):
                delta=100*(wide[k]-wide.raw).dropna().to_numpy();n=len(delta)
                if n:
                    lo,hi=np.quantile(rng.choice(delta,(10000,n),replace=True).mean(1),[.025,.975]);pairs.append(dict(pose=pose,stage=stage,region=reg,metric=metric,arm=k,n=n,gain_pp=delta.mean(),wins=int((delta>0).sum()),lo=lo,hi=hi))
    pp=pd.DataFrame(pairs);pp.to_csv(out/'paired.csv',index=False);print(pp[(pp.region=='historical_only')&(pp.metric=='dice')].to_string(index=False))
    pd.DataFrame(usage).to_csv(out/'packet_updates.csv',index=False)
    assert all(a.sha(f)==h for f,h in hashes.items()),'Protected file changed';print('Protected hashes passed. Saved',out)
if __name__=='__main__':main()
