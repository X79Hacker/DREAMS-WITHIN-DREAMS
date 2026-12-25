"""Matched registration audit; no training. Oracle future pose is diagnostic only."""
import argparse,json
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt

def local(points,c,h):
    return (np.asarray(points,dtype=complex)-c)*np.exp(-1j*h)
def raster(q):
    r=np.floor(60-q.real*20).astype(int);c=np.floor(60-q.imag*20).astype(int)
    ok=(r>=0)&(r<120)&(c>=0)&(c<120);m=np.zeros((120,120),bool);m[r[ok],c[ok]]=True;return m

def centers(m):
    r,c=np.nonzero(m);return ((59.5-r)+1j*(59.5-c))/20

def xy(q):return np.column_stack((q.real,q.imag))
def distances(q,t):
    if not len(q) or not len(t):return dict(n=len(q),mean_cm=np.nan,median_cm=np.nan,p95_cm=np.nan,within_5cm=np.nan,within_10cm=np.nan,mean_forward_residual_cm=np.nan,mean_lateral_residual_cm=np.nan)
    d,i=cKDTree(xy(t)).query(xy(q));e=q-t[i];return dict(n=len(q),mean_cm=100*d.mean(),median_cm=100*np.median(d),p95_cm=100*np.percentile(d,95),within_5cm=np.mean(d<=.05),within_10cm=np.mean(d<=.1),mean_forward_residual_cm=100*e.real.mean(),mean_lateral_residual_cm=100*e.imag.mean())
def self_test():
    q=np.array([.025+.025j,1.025-.025j]);assert np.allclose(np.sort_complex(centers(raster(q))),np.sort_complex(q));assert np.isclose(distances(q+.02,q)['mean_cm'],2);assert np.allclose(local(q+2j,2j,0),q);print('Registration grid, transform and distance tests passed')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path);ap.add_argument('--smoke',action='store_true');ap.add_argument('--self-test',action='store_true');args=ap.parse_args();self_test()
    if args.self_test:return
    import torch,pandas as pd
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import dwd_v61a as s,dwd_v67a as g
    from dwd_geometry_audit import overlay
    a,b=s.a,s.b;v,w=a.v,a.w;p=a.persistent
    run=(args.run or g.DEFAULT).resolve();tr,va,seeds,motion,cal,expected,ref,hashes=s.load_source(run,SimpleNamespace(smoke=False),'cpu')
    assert not any('bev model1' in x.lower() for x in list(tr.path)+list(va.path))
    out=run/('registration_audit_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir();rows=[];distrows=[]
    for r in (va.iloc[:1] if args.smoke else va).itertuples(index=False):
        d,t,pos,yaw,cmd=v.telemetry(r);records={v.key(z['image']):z for z in v.load(Path(r.path)/'world_model/index.json')['records']};clouds=w.depth(Path(r.path),d,t,records)
        data=sorted([z for z in b.a.read(r,cal) if z[4][3]==2.],key=lambda z:z[4][1]);assert data
        ids=np.unique(np.linspace(0,len(data)-1,min(len(data),1 if args.smoke else 4),dtype=int));packet=p.empty();rawpacket=p.empty();cursor=0
        for idx in ids:
            x,u,y,_,key=data[idx];sig,i,j,h=key;assert key in expected
            while cursor<i:
                packet=a.codec.update(packet,clouds[cursor],float(t[cursor]),1024,'fourier_residual');rawpacket=p.update(rawpacket,clouds[cursor],float(t[cursor]));cursor+=1
            expanded=a.codec.expand(packet);assert len(packet)<=1024
            c,heading=pos[j],yaw[j];truth=y[0]>0;masks=b.region_masks(torch.from_numpy(x[None]),(y[2]>0)[None]);empty=np.array([],complex)
            raw=np.concatenate([np.asarray(z,complex) for z in clouds[:i]]) if i else empty
            _,cells=p.unpack(rawpacket);_,compressed=p.unpack(expanded)
            def points(cells):return (cells['x'].astype(float)+.5+1j*(cells['y'].astype(float)+.5))/20
            q={ 'current':local(clouds[i],c,heading),'raw_history':local(raw,c,heading),'world_grid':local(points(cells),c,heading),'fourier_grid':local(points(compressed),c,heading)}
            grids={k:raster(z) for k,z in q.items()};grids['actual_retrieval']=p.retrieve(expanded,clouds[i],float(t[i]),c,heading)[1]>0
            grids['fourier_plus_current']=grids['fourier_grid']|grids['current'];assert np.array_equal(grids['actual_retrieval'],grids['fourier_plus_current']), 'Raster convention mismatch'
            meta=dict(episode=sig,anchor=i,target=j,horizon=h,packet_bytes=len(packet))
            for region,mask in masks.items():
                m=mask[0];target=centers(truth&m)
                for name,grid in grids.items():
                    rows.append(dict(**meta,region=region,stage=name,**b.counts(grid,truth,m)))
                    z=centers(grid&m);distrows.append(dict(**meta,region=region,stage=name,representation='raster_centers',direction='pred_to_truth',**distances(z,target)));distrows.append(dict(**meta,region=region,stage=name,representation='raster_centers',direction='truth_to_pred',**distances(target,z)))
                for name,z in q.items():
                    rr=np.floor(60-z.real*20).astype(int);cc=np.floor(60-z.imag*20).astype(int);ok=(rr>=0)&(rr<120)&(cc>=0)&(cc<120);z=z[ok];z=z[m[rr[ok],cc[ok]]];distrows.append(dict(**meta,region=region,stage=name,representation='continuous_points',direction='pred_to_truth',**distances(z,target)))
            # Compression fidelity in world coordinates, independent of target truth.
            for name,z,tt in [('world_grid_vs_raw',points(cells),raw),('fourier_vs_world_grid',points(compressed),points(cells))]:
                for direction,zz,yy in [('pred_to_truth',z,tt),('truth_to_pred',tt,z)]:distrows.append(dict(**meta,region='world_all',stage=name,representation='continuous_points',direction=direction,**distances(zz,yy)))
            fig,axs=plt.subplots(2,3,figsize=(12,8));m=masks['historical_only'][0]
            for ax,(name,grid) in zip(axs.flat,grids.items()):ax.imshow(overlay(grid,truth,m),interpolation='nearest');ax.set_title(name);ax.axis('off')
            fig.suptitle(f'{r.episode} {i} -> {j} | oracle pose | historical only');fig.tight_layout();fig.savefig(out/f'{sig[:12]}_{i}_{j}.png',dpi=130);plt.close(fig);print('Audited',r.episode,i,j,flush=True)
    assert rows and all(a.sha(f)==h for f,h in hashes.items());df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False);ds=pd.DataFrame(distrows);ds.to_csv(out/'distances.csv',index=False)
    ep=df.groupby(['episode','region','stage'])[['tp','pred','truth']].sum().reset_index();ep['dice']=2*ep.tp/(ep.pred+ep.truth).replace(0,np.nan);ep['precision']=ep.tp/ep.pred.replace(0,np.nan);ep['recall']=ep.tp/ep.truth.replace(0,np.nan);ep.to_csv(out/'episodes.csv',index=False);summary=ep.groupby(['region','stage'])[['dice','precision','recall']].mean();summary.to_csv(out/'summary.csv');print(summary.xs('historical_only',level='region').round(4));print('Protected hashes passed. Saved',out)
    (out/'protocol.json').write_text(json.dumps(dict(oracle=True,selection='same 20 windows as geometry audit',cell_m=.05,limitations='Projected clouds from existing loader, not raw camera correspondence; truth is raster cell centers, not continuous physical perimeter; signed residuals are coordinate components, not signed normal distances; point means weight repeated observations; no tuning or training',smoke=args.smoke),indent=2))
if __name__=='__main__':main()
