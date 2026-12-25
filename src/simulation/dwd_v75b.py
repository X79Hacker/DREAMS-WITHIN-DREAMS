"""V75B: matched multi-budget Fourier codec at three coordinate scales. Frozen decoder; no training."""
import argparse,json
from pathlib import Path
from datetime import datetime
import numpy as np

SCALES={'world_5cm':1, 'world_2.5cm':2, 'world_1.25cm':4}

BUDGETS=(512,1024,2048,4096)
ARMS={f"{name}_{budget}B":scale for name,scale in SCALES.items() for budget in BUDGETS}
ARM_BUDGETS={k:int(k.rsplit("_",1)[1][:-1]) for k in ARMS}
REFERENCE="world_5cm_1024B"

def retrieve(p,packet,current,t,center,heading,scale):
    if scale==1:return p.retrieve(packet,current,t,center,heading)
    from scipy.ndimage import distance_transform_edt as edt
    clock,a=p.unpack(packet)
    if clock>=t:raise ValueError('Noncausal packet')
    cur=np.zeros((120,120),bool);hits=np.zeros((120,120),np.int32);age=np.zeros((120,120),np.float32)
    r,c,_=p.grid_indices(current,center,heading);cur[r,c]=True
    q=(a['x'].astype(float)+.5+1j*(a['y'].astype(float)+.5))/(20*scale)
    r,c,ok=p.grid_indices(q,center,heading)
    np.add.at(hits,(r,c),a['hits'][ok]);np.maximum.at(age,(r,c),np.exp(-(t-a['last'][ok])/2))
    hits+=cur;age[cur]=1;mem=hits>0
    dist=edt(~mem) if mem.any() else np.full(mem.shape,170.)
    return np.stack([cur,mem,np.minimum(hits/6,1),age,np.exp(-dist/3)]).astype('f')

def tests(p,c):
    for k,scale in ARMS.items():
        q=np.array([.011+.012j,.061+.012j,.111+.012j]);packet=c.update(p.empty(),q*scale,0.,ARM_BUDGETS[k],'fourier_residual')
        assert len(packet)<=ARM_BUDGETS[k]
        expanded=c.expand(packet);out=retrieve(p,expanded,q,1.,0.,0.,scale)
        assert out.shape==(5,120,120) and np.isfinite(out).all() and out[1].sum()>0
        if scale==1:assert np.array_equal(out,p.retrieve(expanded,q,1.,0.,0.))
    print('V75B codec and retrieval smoke checks passed')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path);ap.add_argument('--smoke',action='store_true');ap.add_argument('--cpu',action='store_true');ap.add_argument('--self-test',action='store_true');args=ap.parse_args()
    import torch,pandas as pd
    import dwd_v60a as a,dwd_v67a as g
    b,v,w,p,c=a.b,a.v,a.w,a.persistent,a.codec
    tests(p,c)
    if args.self_test:return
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
    out=run/('v75b_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    (out/'protocol.json').write_text(json.dumps(dict(arms=ARMS,budget=ARM_BUDGETS,selection='fixed scales; codec tile and chain physical scales also change; not a pure quantization ablation',primary='learned pose, frozen decoder, historical_only, 2s',oracle='diagnostic only',smoke=args.smoke,hashes=hashes,windows='all eligible 2s development windows; smoke one'),indent=2))
    rows=[];seen=set();usage=[]
    for r in (val.iloc[:1] if args.smoke else val).itertuples(index=False):
        d,t,pos,yaw,cmd=v.telemetry(r);records={v.key(z['image']):z for z in v.load(Path(r.path)/'world_model/index.json')['records']};clouds=w.depth(Path(r.path),d,t,records)
        data=sorted([z for z in b.a.read(r,cal) if abs(float(z[4][3])-2)<1e-6],key=lambda z:z[4][1]);assert data,r.episode
        ids=np.unique(np.linspace(0,len(data)-1,min(len(data),1 if args.smoke else len(data)),dtype=int));packets={k:p.empty() for k in ARMS};cursor=0
        for idx in ids:
            x,u,y,_,key=data[idx];sig,i,j,h=key;assert key in expected and key not in seen;seen.add(key)
            while cursor<i:
                q=np.asarray(clouds[cursor],complex)
                for k,scale in ARMS.items():
                    packets[k]=c.update(packets[k],q*scale,float(t[cursor]),ARM_BUDGETS[k],'fourier_residual');assert len(packets[k])<=ARM_BUDGETS[k]
                    usage.append(dict(episode=sig,frame=cursor,arm=k,bytes=len(packets[k]),decoded_cells=len(p.unpack(c.expand(packets[k]))[1])))
                cursor+=1
            q=np.asarray(clouds[i],complex);f,m,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,h,cal);assert np.array_equal(u,plan)
            res=a.predict(motion[h],f);center=pos[i]+(m+complex(*res[:2]))*np.exp(1j*yaw[i]);heading=yaw[i]+angle+res[2]
            truth=y[0]>0;masks=b.region_masks(torch.from_numpy(x[None]),(y[2]>0)[None])
            for reg,mask in masks.items():
                old=refs[seeds[0]].loc[(*key,reg)];assert int(old.truth)==int((truth&mask[0]).sum()) and int(old.valid_cells)==int(mask.sum())
            for k,scale in ARMS.items():
                current=q;packet=c.expand(packets[k])
                for pose,pc,ph in [('learned',center,heading),('oracle_pose',pos[j],yaw[j])]:
                    inp=retrieve(p,packet,current,float(t[i]),pc,ph,scale)
                    for seed,net in nets.items():
                        with torch.inference_mode():logits=net(torch.from_numpy(inp[None]).to(device),torch.from_numpy(plan[None]).to(device)).cpu().numpy()[0,0]
                        assert np.isfinite(logits).all()
                        for reg,mask in masks.items():
                            for stage,pred in [('retrieval',inp[1]>0),('decoder',logits>=0)]:
                                rows.append(dict(seed=seed,episode=sig,anchor=i,target=j,horizon=h,task='perimeter',region=reg,method=k,pose=pose,stage=stage,**b.counts(pred,truth,mask[0])))
            print('Audited',r.episode,i,j,flush=True)
    assert seen and (args.smoke or seen=={k for k in expected if abs(float(k[3])-2)<1e-6})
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
            for k in ARMS:
                if k==REFERENCE:continue
                delta=100*(wide[k]-wide[REFERENCE]).dropna().to_numpy();n=len(delta)
                if n:
                    lo,hi=np.quantile(rng.choice(delta,(10000,n),replace=True).mean(1),[.025,.975]);pairs.append(dict(pose=pose,stage=stage,region=reg,metric=metric,arm=k,n=n,gain_pp=delta.mean(),wins=int((delta>0).sum()),lo=lo,hi=hi))
    pp=pd.DataFrame(pairs);pp.to_csv(out/'paired.csv',index=False);print(pp[(pp.region=='historical_only')&(pp.metric=='dice')].to_string(index=False))
    usage_df=pd.DataFrame(usage)
    usage_df['budget']=usage_df.arm.map(ARM_BUDGETS)
    usage_df['utilization']=usage_df.bytes/usage_df.budget
    assert (usage_df.bytes<=usage_df.budget).all()
    usage_df.to_csv(out/'packet_updates.csv',index=False)
    report=usage_df.groupby('arm').agg(mean_bytes=('bytes','mean'),max_bytes=('bytes','max'),mean_decoded_cells=('decoded_cells','mean'),mean_utilization=('utilization','mean'))
    report.to_csv(out/'packet_summary.csv')
    print(report.round(4).to_string())
    assert all(a.sha(f)==h for f,h in hashes.items()),'Protected file changed';print('Protected hashes passed. Saved',out)
if __name__=='__main__':main()
