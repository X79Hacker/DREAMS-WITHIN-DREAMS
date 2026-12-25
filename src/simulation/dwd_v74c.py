"""Read-only spatial resolution audit. Oracle pose, fixed native targets and masks."""
import argparse,json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from dwd_registration_audit import raster,local,centers,self_test

RES=(.10,.05,.025,.0125)
def quant(q,s):
    return np.unique((np.floor(q.real/s)+.5)*s+1j*(np.floor(q.imag/s)+.5)*s)
def crop(q,m):
    r=np.floor(60-q.real*20).astype(int);c=np.floor(60-q.imag*20).astype(int)
    ok=(r>=0)&(r<120)&(c>=0)&(c<120);q=q[ok];return q[m[r[ok],c[ok]]]
def xy(q):return np.column_stack((q.real,q.imag))
def score(q,t):
    # Common 1.25 cm sampling lattice for prediction density; target remains native 5 cm.
    q=quant(q,.0125);t=np.unique(t)
    d=cKDTree(xy(t)).query(xy(q))[0] if len(t) and len(q) else np.full(len(q),np.inf)
    e=cKDTree(xy(q)).query(xy(t))[0] if len(q) and len(t) else np.full(len(t),np.inf)
    out=dict(pred_n=len(q),truth_n=len(t),pred_mean_cm=100*d.mean() if len(d) else np.nan,truth_mean_cm=100*e.mean() if len(e) else np.nan)
    for cm in (5,10,20):
        out[f'pred_hit_{cm}']=int(np.sum(d<=cm/100));out[f'truth_hit_{cm}']=int(np.sum(e<=cm/100))
    return out

def tests():
    self_test();q=np.array([.012+.023j,-.014-.034j]);
    for s in RES:
        z=(np.floor(q.real/s)+.5)*s+1j*(np.floor(q.imag/s)+.5)*s
        assert np.max(abs(q-z))<=s/np.sqrt(2)+1e-12
    assert score(q,q)['pred_hit_5']==2
    assert score(q,np.array([],complex))['pred_hit_10']==0
    assert len(crop(q,np.ones((120,120),bool)))==2
    print('V74C quantization, crop and tolerance tests passed')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path);ap.add_argument('--smoke',action='store_true');ap.add_argument('--include-train',action='store_true');ap.add_argument('--self-test',action='store_true');args=ap.parse_args();tests()
    if args.self_test:return
    import torch
    import dwd_v60a as a,dwd_v67a as g
    from dwd_v73a import read_mask
    b,v,w,p=a.b,a.v,a.w,a.persistent
    run=(args.run or g.DEFAULT).resolve();tr,va,seeds,_,refs,expected,hashes,cal=a.load_run(run.parent,False,'cpu')
    split=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    assert set(split.role)=={'train','val'} and set(split[split.role=='train'].sha256)==set(tr.sha256) and set(split[split.role=='val'].sha256)==set(va.sha256)
    assert not set(tr.sha256)&set(va.sha256) and not any('bev model1' in str(x).lower() for x in split.path)
    protected=[run/f for f in ('split.csv','motion_residual.npz','motion_train_windows.csv','windows.csv')]+[run/f'seed_{s}'/'matched.pt' for s in seeds];hashes=dict(hashes);hashes.update({f:a.sha(f) for f in protected})
    out=run/('v74c_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir();rows=[];coverage=[]
    tables=[('val',va.iloc[:1] if args.smoke else va)]
    if args.include_train and not args.smoke:tables.insert(0,('train',tr))
    for role,table in tables:
      for r in table.itertuples(index=False):
        ep=Path(r.path)
        if not (ep/'world_model/index.json').is_file():coverage.append(dict(role=role,episode=r.episode,status='no native export'));continue
        d,t,pos,yaw,cmd=v.telemetry(r);records={v.key(z['image']):z for z in v.load(ep/'world_model/index.json')['records']};clouds=w.depth(ep,d,t,records)
        data=sorted([z for z in b.a.read(r,cal) if abs(float(z[4][3])-2)<1e-6],key=lambda z:z[4][1]);coverage.append(dict(role=role,episode=r.episode,status='audited' if data else 'no windows',eligible=len(data)))
        ids=np.unique(np.linspace(0,len(data)-1,min(len(data),1 if args.smoke else 4),dtype=int)) if data else [];packet=p.empty();cursor=0
        for idx in ids:
          x,u,y,_,key=data[idx];sig,i,j,h=key;assert role=='train' or key in expected
          while cursor<i:packet=p.update(packet,clouds[cursor],float(t[cursor]));cursor+=1
          raw=np.concatenate([np.asarray(z,complex) for z in clouds[:i]]) if i else np.array([],complex)
          _,cells=p.unpack(packet);native=(cells['x'].astype(float)+.5+1j*(cells['y'].astype(float)+.5))/20
          cc,hh=pos[j],yaw[j];q=local(raw,cc,hh);arms={'raw':q,'native_packet_5cm':local(native,cc,hh)}
          for s in RES:
            arms[f'world_{s*100:g}cm']=local(quant(raw,s),cc,hh);arms[f'ego_{s*100:g}cm']=quant(q,s)
          rec=records[v.key(str(d.iloc[j]['image']))];truth=read_mask(ep/rec['ego_prefix']/'boundary.pgm');paint=read_mask(ep/rec['ego_prefix']/'paint.pgm');valid=y[2]>0;assert np.array_equal(truth[valid],(y[0]>0)[valid]);masks=b.region_masks(torch.from_numpy(x[None]),valid[None])
          for region,mask in masks.items():
            m=mask[0]
            for label,target in [('paint',paint),('perimeter',truth)]:
              tt=centers(target&m)
              for arm,z in arms.items():
                zz=crop(z,m);rows.append(dict(role=role,episode=r.episode,anchor=i,target=j,region=region,label=label,arm=arm,stored_points=len(z),**b.counts(raster(z),target,m),**score(zz,tt)))
        print('Audited',role,r.episode,flush=True)
    assert all(a.sha(f)==h for f,h in hashes.items()),'Protected file changed'
    pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
    if not rows:raise RuntimeError('No eligible windows; see coverage.csv')
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False)
    cols=['tp','pred','truth','pred_n','truth_n']+[f'{k}_hit_{cm}' for k in ('pred','truth') for cm in (5,10,20)]
    e=df.groupby(['role','episode','region','label','arm'])[cols].sum();e['dice']=2*e.tp/(e.pred+e.truth).replace(0,np.nan)
    for cm in (5,10,20):
        pr=e[f'pred_hit_{cm}']/e.pred_n.replace(0,np.nan);re=e[f'truth_hit_{cm}']/e.truth_n.replace(0,np.nan);e[f'f1_{cm}cm']=2*pr*re/(pr+re).replace(0,np.nan);e.loc[(e.truth_n>0)&((e.pred_n==0)|((pr==0)&(re==0))),f'f1_{cm}cm']=0
    e.to_csv(out/'episodes.csv');metrics=['dice','f1_5cm','f1_10cm','f1_20cm'];summary=e.groupby(['role','region','label','arm'])[metrics].mean();summary.to_csv(out/'summary.csv');print(summary.xs('historical_only',level='region').round(4))
    paired=[];rng=np.random.default_rng(74)
    for (role,region,label),z in e.reset_index().groupby(['role','region','label']):
      for metric in metrics:
        pivot=z.pivot(index='episode',columns='arm',values=metric)
        for arm in pivot.columns:
          if arm=='world_5cm':continue
          delta=(pivot[arm]-pivot['world_5cm']).dropna().to_numpy()*100;n=len(delta)
          if n:
            lo,hi=np.percentile(rng.choice(delta,(10000,n),replace=True).mean(1),[2.5,97.5]);paired.append(dict(role=role,region=region,label=label,metric=metric,arm=arm,reference='world_5cm',n=n,gain_pp=delta.mean(),wins=int((delta>0).sum()),lo=lo,hi=hi))
    pd.DataFrame(paired).to_csv(out/'paired.csv',index=False)
    (out/'protocol.json').write_text(json.dumps(dict(oracle_future_pose=True,smoke=args.smoke,limitations='Native 5cm target and masks fixed for all arms. Dice always measured on native 5cm raster. Tolerance F1 uses prediction points deduplicated on common 1.25cm lattice and native target centers; not continuous ground truth or uniform curve-length sampling. World/ego arms use unlimited raw history, not matched byte budgets; native packet is separate reference. No training or test evaluation. Episode bootstrap descriptive, especially n=1.'),indent=2));print('Protected hashes passed. Saved',out)
if __name__=='__main__':main()
