"""V73B: train-selected outward correction before bounded Fourier encoding.
Requires the existing V73A/V61A/V67A project. No neural training or test access.
"""
import argparse,json
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from dwd_v73a import xy,centers,raster,local,self_test as grid_test

OFFSETS=(0,2,4,6,8,10,12)

def normals(q,origin):
    q=np.asarray(q,complex); n=np.zeros(len(q),complex); conf=np.zeros(len(q))
    if len(q)<5:return n,conf
    pts=xy(q); tree=cKDTree(pts); _,ids=tree.query(pts,k=min(24,len(q)),distance_upper_bound=.15)
    good=ids<len(q); neighbors=pts[np.minimum(ids,len(q)-1)]; count=good.sum(1)
    mean=(neighbors*good[...,None]).sum(1)/np.maximum(count,1)[:,None]
    delta=(neighbors-mean[:,None,:])*good[...,None]
    cov=np.einsum('nki,nkj->nij',delta,delta)/np.maximum(count,1)[:,None,None]
    eig,vec=np.linalg.eigh(cov); n=vec[:,0,0]+1j*vec[:,1,0]
    radial=q-origin; dot=(n*np.conj(radial)).real; n=np.where(dot<0,-n,n)
    conf=(eig[:,1]-eig[:,0])/np.maximum(eig[:,1]+eig[:,0],1e-12)
    ok=(count>=5)&(eig[:,1]>1e-6)&(np.abs(dot)>.2*np.abs(radial))
    return np.where(ok,n,0),np.where(ok,conf,0)

def correct(q,n,conf,cm,adaptive=False):
    return q+n*(cm/100)*(np.where(conf>=.65,conf,0) if adaptive else 1)

def self_test():
    grid_test();q=np.linspace(-1,1,101)+1j*.5;n,c=normals(q,0j)
    assert np.all(n.imag>.99);assert np.allclose(correct(q,n,c,6).imag,.56)
    assert np.array_equal(correct(q,n,c,0),q)
    assert len(normals(np.array([],complex),0j)[0])==0
    print('V73B outward normal and zero-offset tests passed')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path);ap.add_argument('--smoke',action='store_true');ap.add_argument('--self-test',action='store_true');args=ap.parse_args();self_test()
    if args.self_test:return
    import torch,pandas as pd
    import dwd_v61a as s,dwd_v67a as g
    a,b=s.a,s.b;v,w=a.v,a.w;p=a.persistent
    run=(args.run or g.DEFAULT).resolve();tr,va,seeds,motion,cal,expected,ref,hashes=s.load_source(run,SimpleNamespace(smoke=False),'cpu')
    assert not any('bev model1' in x.lower() for x in list(tr.path)+list(va.path))
    tr=tr[tr.path.map(lambda x:(Path(x)/'world_model/index.json').is_file())]
    assert not set(tr.path)&set(va.path)
    out=run/('v73b_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir();rows=[];coverage=[]
    def audit(split,table,arms):
      for r in table.itertuples(index=False):
        d,t,pos,yaw,cmd=v.telemetry(r);records={v.key(z['image']):z for z in v.load(Path(r.path)/'world_model/index.json')['records']};clouds=w.depth(Path(r.path),d,t,records)
        data=sorted([z for z in b.a.read(r,cal) if abs(float(z[4][3])-2)<1e-6],key=lambda z:z[4][1])
        coverage.append(dict(split=split,episode=r.episode,eligible=len(data)))
        if not data:print('Skipping',r.episode,flush=True);continue
        ids=np.unique(np.linspace(0,len(data)-1,min(len(data),1 if args.smoke else 4),dtype=int));packets={k:p.empty() for k in arms};cursor=0
        for idx in ids:
          x,u,y,_,key=data[idx];sig,i,j,h=key;assert split=='train' or key in expected
          while cursor<i:
            q=np.asarray(clouds[cursor],complex);n,conf=normals(q,pos[cursor])
            for k,(cm,adaptive) in arms.items():
                packets[k]=a.codec.update(packets[k],correct(q,n,conf,cm,adaptive),float(t[cursor]),1024,'fourier_residual');assert len(packets[k])<=1024
            cursor+=1
          q=np.asarray(clouds[i],complex);n,conf=normals(q,pos[i]);f,move,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,h,cal);assert np.array_equal(u,plan);res=a.predict(motion[h],f)
          c=pos[i]+(move+complex(*res[:2]))*np.exp(1j*yaw[i]);heading=yaw[i]+angle+res[2]
          truth=y[0]>0;masks=b.region_masks(torch.from_numpy(x[None]),(y[2]>0)[None])
          poses=[('learned',c,heading)] if split=='train' else [('learned',c,heading),('oracle_pose',pos[j],yaw[j])]
          for k,(cm,adaptive) in arms.items():
            expanded=a.codec.expand(packets[k]);current=correct(q,n,conf,cm,adaptive)
            for pose,pc,ph in poses:
              pred=p.retrieve(expanded,current,float(t[i]),pc,ph)[1]>0
              for region,mask in masks.items():
                rows.append(dict(split=split,episode=sig,anchor=i,target=j,arm=k,pose=pose,region=region,packet_bytes=len(packets[k]),**b.counts(pred,truth,mask[0])))
          print('Audited',split,r.episode,i,j,flush=True)
    def episodes():
        df=pd.DataFrame(rows);ep=df.groupby(['split','episode','arm','pose','region'])[['tp','pred','truth']].sum().reset_index();ep['dice']=2*ep.tp/(ep.pred+ep.truth).replace(0,np.nan);ep['precision']=ep.tp/ep.pred.replace(0,np.nan);ep['recall']=ep.tp/ep.truth.replace(0,np.nan);return df,ep
    arms={'raw':(0,False)};arms.update({f'{kind}_{cm}':(cm,kind=='adaptive') for kind in ('fixed','adaptive') for cm in OFFSETS if cm})
    audit('train',tr.iloc[:1] if args.smoke else tr,arms)
    if not rows:raise RuntimeError('No eligible training windows')
    _,ep=episodes();scores=ep[ep.region=='historical_only'].groupby('arm').dice.mean();print('Training selection:',scores.sort_values(ascending=False),flush=True)
    chosen={kind:max(['raw']+[k for k in arms if k.startswith(kind+'_')],key=lambda k:(scores.get(k,-np.inf),-arms[k][0])) for kind in ('fixed','adaptive')}
    locked={'raw':arms['raw'],**{kind+'_selected':arms[k] for kind,k in chosen.items()}}
    (out/'protocol.json').write_text(json.dumps(dict(smoke=args.smoke,selected=locked,selection='training historical-only Dice under learned pose; tie favors smaller offset',budget_bytes=1024,limitations='Outward normal assumes rover inside road; adaptive scales by PCA confidence, not measured paint width. No neural decoder evaluated. Logged future controls and past simulator pose supplied. Oracle pose diagnostic only. Four windows per episode.'),indent=2))
    audit('dev',va.iloc[:1] if args.smoke else va,locked)
    df,ep=episodes();df.to_csv(out/'windows.csv',index=False);ep.to_csv(out/'episodes.csv',index=False);pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
    summary=ep.groupby(['split','pose','region','arm'])[['dice','precision','recall']].mean();summary.to_csv(out/'summary.csv');print(summary.xs('historical_only',level='region').round(4))
    dev=ep[(ep.split=='dev')&(ep.region=='historical_only')];pairs=[];rng=np.random.default_rng(73)
    for pose,group in dev.groupby('pose'):
      wide=group.pivot(index='episode',columns='arm',values='dice')
      for k in locked:
        if k=='raw':continue
        delta=(wide[k]-wide.raw).dropna().to_numpy()*100
        if len(delta):
          boot=rng.choice(delta,(10000,len(delta)),replace=True).mean(1);pairs.append(dict(pose=pose,arm=k,n=len(delta),gain_pp=delta.mean(),wins=int((delta>0).sum()),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
    pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False);print(pd.DataFrame(pairs).to_string(index=False));assert all(a.sha(f)==h for f,h in hashes.items()),'Protected file changed';print('Protected hashes passed. Saved',out)
if __name__=='__main__':main()
