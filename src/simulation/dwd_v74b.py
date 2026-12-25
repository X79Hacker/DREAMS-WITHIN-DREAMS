"""Read-only actual loader audit, train/dev only. No model training or test access."""
import argparse,json,inspect
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from dwd_registration_audit import raster,local,centers,self_test

def xy(q): return np.column_stack((q.real,q.imag))
def compare(q,z):
    if not len(q) or not len(z): return dict(mean_cm=np.nan,p95_cm=np.nan,max_cm=np.nan,within_1mm=np.nan)
    d=cKDTree(xy(z)).query(xy(q))[0]*100
    return dict(mean_cm=d.mean(),p95_cm=np.percentile(d,95),max_cm=d.max(),within_1mm=np.mean(d<=.1))
def quant(q): return (np.floor(q.real*20)+.5+1j*(np.floor(q.imag*20)+.5))/20

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path);ap.add_argument('--smoke',action='store_true');ap.add_argument('--include-train',action='store_true');ap.add_argument('--self-test',action='store_true');args=ap.parse_args();self_test()
    q=np.array([.012+.023j,-.014-.034j]);assert compare(q,q)['max_cm']==0;assert max(abs(quant(q)-q))<=np.sqrt(2)*.025
    if args.self_test:return
    import torch
    import dwd_v60a as a,dwd_v67a as g
    from dwd_v73a import read_mask
    b,v,w,p,c=a.b,a.v,a.w,a.persistent,a.codec
    run=(args.run or g.DEFAULT).resolve();tr,va,seeds,_,refs,expected,hashes,cal=a.load_run(run.parent,False,'cpu')
    split=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    assert set(split.role)=={'train','val'} and set(split[split.role=='train'].sha256)==set(tr.sha256) and set(split[split.role=='val'].sha256)==set(va.sha256)
    assert not set(tr.sha256)&set(va.sha256) and not any('bev model1' in str(x).lower() for x in split.path)
    protected=[run/f for f in ('split.csv','motion_residual.npz','motion_train_windows.csv','windows.csv')]+[run/f'seed_{s}'/'matched.pt' for s in seeds];hashes=dict(hashes);hashes.update({f:a.sha(f) for f in protected})
    out=run/('v74b_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir();rows=[];windows=[];coverage=[]
    (out/'loader_source.txt').write_text(inspect.getsource(w.depth)+'\n\n'+inspect.getsource(b.a.read)+'\n\n'+inspect.getsource(p.retrieve),encoding='utf8')
    tables=[('val',va.iloc[:1] if args.smoke else va)]
    if args.include_train and not args.smoke:tables.insert(0,('train',tr))
    for role,table in tables:
      for r in table.itertuples(index=False):
        ep=Path(r.path)
        if not (ep/'world_model/index.json').is_file():coverage.append(dict(episode=r.episode,status='no native export'));continue
        d,t,pos,yaw,cmd=v.telemetry(r);records={v.key(z['image']):z for z in v.load(ep/'world_model/index.json')['records']};clouds=w.depth(ep,d,t,records)
        f=pd.read_csv(ep/'depth/image-samples.csv',low_memory=False);f=f[f.rgb_pixel_aligned.astype(str).str.lower().isin(['1','true','1.0'])];f=f[(f.z_depth_m>.03)&(f.z_depth_m<12)&f.u.between(0,1)&f.v.between(0,1)];f=f[(f.surface.fillna('').astype(str)+' '+f.region_label.fillna('').astype(str)).str.contains('boundary|curb|edge|perimeter',case=False)];groups=f.groupby(f.image.map(v.key)).indices
        for i,name in enumerate(d.image):
          key=v.key(name);obs=f.iloc[groups.get(key,[])];q=np.asarray(clouds[i],complex);meta=dict(role=role,episode=r.episode,frame=i,loader_n=len(q),export_n=len(obs));rec=records.get(key)
          if rec is None:rows.append(dict(**meta,stage='missing_record'));continue
          if not len(obs) or not len(q):rows.append(dict(**meta,stage='empty'));continue
          # Three.js horizontal world axes x,-z correspond to exported planar x,y.
          z=obs.world_x_m.to_numpy()-1j*obs.world_z_m.to_numpy();time_ms=1000*np.max(abs(obs.image_capture_sim_s.to_numpy()-t[i]));
          for label,zz in [('expected_x_minus_z',z),('alternative_x_plus_z',z.conj()),('alternative_swap',z.imag+1j*z.real)]:
            for direction,qq,tt in [('loader_to_export',q,zz),('export_to_loader',zz,q)]:rows.append(dict(**meta,stage=label,direction=direction,time_ms=time_ms,**compare(qq,tt)))
          if len(q)==len(z):rows.append(dict(**meta,stage='ordered_expected',direction='rowwise',time_ms=time_ms,mean_cm=100*np.mean(abs(q-z)),p95_cm=100*np.percentile(abs(q-z),95),max_cm=100*np.max(abs(q-z)),within_1mm=np.mean(abs(q-z)<=.001)))
          rows.append(dict(**meta,stage='world_quantization',direction='rowwise',mean_cm=100*np.mean(abs(q-quant(q))),p95_cm=100*np.percentile(abs(q-quant(q)),95),max_cm=100*np.max(abs(q-quant(q))),within_1mm=np.mean(abs(q-quant(q))<=.001)))
        data=sorted([z for z in b.a.read(r,cal) if abs(float(z[4][3])-2)<1e-6],key=lambda z:z[4][1]);coverage.append(dict(episode=r.episode,status='audited',frames=len(d),eligible_windows=len(data)))
        ids=np.unique(np.linspace(0,len(data)-1,min(len(data),1 if args.smoke else 4),dtype=int)) if data else [];packet=p.empty();cursor=0
        for idx in ids:
          x,u,y,_,key=data[idx];sig,i,j,h=key;assert role=='train' or key in expected
          while cursor<i:packet=p.update(packet,clouds[cursor],float(t[cursor]));cursor+=1
          raw=np.concatenate([np.asarray(z,complex) for z in clouds[:i]]) if i else np.array([],complex);_,cells=p.unpack(packet);z=(cells['x'].astype(float)+.5+1j*(cells['y'].astype(float)+.5))/20
          current=np.asarray(clouds[i],complex);cc,hh=pos[j],yaw[j];grids={'raw_history':raster(local(raw,cc,hh)),'world_grid':raster(local(z,cc,hh)),'current':raster(local(current,cc,hh))};actual=p.retrieve(packet,current,float(t[i]),cc,hh);rec=records[v.key(str(d.iloc[j]['image']))];truth=read_mask(ep/rec['ego_prefix']/'boundary.pgm');paint=read_mask(ep/rec['ego_prefix']/'paint.pgm');valid=y[2]>0;masks=b.region_masks(torch.from_numpy(x[None]),valid[None]);meta=dict(role=role,episode=r.episode,anchor=i,target=j,target_mismatch=int(np.sum((truth!=(y[0]>0))&valid)),retrieval_mismatch=int(np.sum((actual[1]>0)!=(grids['world_grid']|grids['current']))),current_mismatch=int(np.sum((actual[0]>0)!=grids['current'])))
          for region,mask in masks.items():
            for label,target in [('paint',paint),('perimeter',truth)]:
              for stage,grid in grids.items():windows.append(dict(**meta,region=region,label=label,stage=stage,**b.counts(grid,target,mask[0])))
        print('Audited',role,r.episode,flush=True)
    assert all(a.sha(f)==h for f,h in hashes.items()),'Protected file changed'
    df=pd.DataFrame(rows);df.to_csv(out/'frames.csv',index=False);pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False);pd.DataFrame(windows).to_csv(out/'windows.csv',index=False)
    if len(df):
      summary=df.groupby(['stage','direction'],dropna=False)[['mean_cm','p95_cm','max_cm','within_1mm']].agg({'mean_cm':'mean','p95_cm':'max','max_cm':'max','within_1mm':'mean'});summary.to_csv(out/'summary.csv');print(summary.round(5))
    if windows:
      ww=pd.DataFrame(windows);print('Max raster mismatches:',ww[['target_mismatch','retrieval_mismatch','current_mismatch']].max().to_dict());ee=ww.groupby(['role','episode','region','label','stage'])[['tp','pred','truth']].sum();ee['dice']=2*ee.tp/(ee.pred+ee.truth).replace(0,np.nan);ee.to_csv(out/'episode_metrics.csv');print(ee.groupby(['role','region','label','stage']).dice.mean().round(4))
    (out/'protocol.json').write_text(json.dumps(dict(smoke=args.smoke,oracle_future_pose=True,limitations='Export reference is simulator internal truth. Nearest neighbor is not row correspondence. Filter replicated from V67C, verify loader_source.txt. Frame means equally weighted. No independent resize pipeline audit; no Fourier audit in this stage. No tuning.'),indent=2));print('Protected hashes passed. Saved',out)
if __name__=='__main__':main()
