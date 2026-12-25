"""V68A: train-only cross-fitted pose uncertainty, fixed V67D geometry.
Requires existing V67D, V67A, V65A, V60A and dependencies.
No held-out test access; actual future pose only calibration targets or diagnostics.
"""
import argparse,json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter
from dwd_v67d import fuse
GAP=.12; BIN=.025; STEP=.0125

def sigma_points(cov):
    L=np.linalg.cholesky(cov)*2
    return np.vstack([np.zeros(3),L.T,-L.T]),np.array([.25]+[.125]*6)

def occupancy(raster,z,c,y,rot,offsets,weights):
    prob=None
    for d,w in zip(offsets,weights):
        mask=np.asarray(raster(z,c+complex(*d[:2])*rot,y+d[2]),bool)
        if prob is None:prob=np.zeros(mask.shape,float)
        prob+=w*mask
    return prob

def calibrate(a,train,cal,run,out):
    groups={h:[] for h in a.HORIZONS}
    lineage=pd.read_csv(run/'motion_train_windows.csv')
    if lineage.duplicated(['episode','anchor','target','horizon']).any():raise ValueError('Duplicate calibration keys')
    for r in train.itertuples(index=False):
        _,t,pos,yaw,cmd=a.v.telemetry(r)
        for row in lineage[lineage.episode==r.sha256].itertuples(index=False):
            i,j,h=int(row.anchor),int(row.target),float(row.horizon)
            if not 0<=i<j<len(t) or abs(t[j]-t[i]-h)>.111:raise ValueError('Calibration window drift')
            f,m,angle,_=a.get_input(t,pos,yaw,cmd,i,j,h,cal)
            groups[h].append((r.sha256,f,a.target_pose(pos,yaw,i,j,m,angle)))
    result={}; stats=[]
    for h,ss in groups.items():
        errors=[]; weights=[]
        for ep in sorted(set(x[0] for x in ss)):
            fit=[x for x in ss if x[0]!=ep]; hold=[x for x in ss if x[0]==ep]
            model=a.fit_ridge(fit)
            for _,f,y in hold:
                e=y-a.predict(model,f);e[2]=a.wrap(e[2]);errors.append(e);weights.append(1/len(hold))
        E=np.stack(errors);w=np.array(weights);w/=w.sum()
        # Zero-centered second moment: preserve the frozen mean; include residual bias.
        C=E.T@(E*w[:,None]); C=.9*C+.1*np.diag(np.diag(C))+np.diag([.002**2,.002**2,np.deg2rad(.1)**2])
        result[h]=C
        stats.append(dict(horizon=h,windows=len(E),episodes=len(set(x[0] for x in ss)),sd_x_cm=100*np.sqrt(C[0,0]),sd_y_cm=100*np.sqrt(C[1,1]),sd_yaw_deg=np.rad2deg(np.sqrt(C[2,2]))))
    pd.DataFrame(stats).to_csv(out/'uncertainty_train.csv',index=False)
    np.savez_compressed(out/'pose_uncertainty.npz',horizons=list(result),covariances=np.stack(list(result.values())))
    print(pd.DataFrame(stats).to_string(index=False),flush=True)
    return result

def tests():
    C=np.array([[.04,.01,0],[.01,.02,0],[0,0,.003]])
    d,w=sigma_points(C);assert np.allclose(w@d,0) and np.allclose(d.T@(d*w[:,None]),C)
    def raster(z,c,y):return np.array([[True,False]])
    assert np.array_equal(occupancy(raster,[],0,0,1,d,w),[[1,0]])
    print('V68A sigma-point moment and occupancy tests passed',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path);ap.add_argument('--smoke',action='store_true');ap.add_argument('--self-test',action='store_true');args=ap.parse_args();tests()
    if args.self_test:return
    import dwd_v67a as g
    import dwd_v65a as geom
    import dwd_v60a as a
    v,w,b=a.v,a.w,a.b
    run=(args.run or g.DEFAULT).resolve(); audit=run/g.AUDIT
    cm=float(g.read_json(audit/'protocol.json')['offset_cm'])
    split=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    train=split[split.role=='train'];val=split[split.role=='val']
    if set(split.role)!={'train','val'} or len(train)!=23 or len(val)!=5 or split.sha256.duplicated().any() or split.groupby('group').role.nunique().max()>1 or set(val.family.str.lower())!={'x'} or set(train.family.str.lower())!={'bypass','doubles','tree'}:raise ValueError('Unexpected split')
    if any('bev model1' in str(p).lower().replace('\\','/').split('/') for p in split.path):raise ValueError('Excluded dataset')
    if set(pd.read_csv(run/'motion_train_windows.csv').episode)!=set(train.sha256):raise ValueError('Motion lineage mismatch')
    calfile=run.parent.parent.parent/'motion.npy'; files=[run/f for f in ('split.csv','protocol.json','motion_train_windows.csv','motion_residual.npz','windows.csv')]+[calfile,audit/'protocol.json']; hashes={str(p):a.sha(p) for p in files}
    cal=np.load(calfile,allow_pickle=False)
    with np.load(run/'motion_residual.npz',allow_pickle=False) as z:motion={float(h):(z['means'][i],z['stds'][i],z['coefficients'][i]) for i,h in enumerate(z['horizons'])}
    if args.smoke:val=val.iloc[:1]
    ref=pd.read_csv(run/'windows.csv');ref=ref[(ref.seed==56)&(ref.task=='perimeter')&(ref.method=='learned_fourier_1024B')&ref.episode.isin(val.sha256)]
    idx=ref.set_index(['episode','anchor','target','horizon','region']);assert idx.index.is_unique
    out=run/('v68a_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    (out/'protocol.json').write_text(json.dumps(dict(offset_cm=cm,gap_m=GAP,bin_m=BIN,step_m=STEP,smoke=args.smoke,hashes=hashes,primary='prob_consensus vs learned_consensus, 2s historical_only',note='Episode-held-out residual covariance on train only; frozen pose mean; 7 sigma points; fixed probability thresholds; oracle diagnostic only'),indent=2))
    unc=calibrate(a,train,cal,run,out)
    rows=[];seen=set();gallery=[]; pose_rows=[]
    for en,r in enumerate(val.itertuples(index=False),1):
        print('Development',en,r.episode,flush=True)
        t,pos,yaw,cmd,clouds,layers,history=geom.load_episode(r,v,w)
        cases=ref[(ref.episode==r.sha256)&(ref.region=='full')].sort_values(['anchor','horizon'])
        if args.smoke:cases=cases[cases.horizon==2].head(3)
        for i,group in cases.groupby('anchor'):
            i=int(i);p,n=history(i)
            corrected=p+n*cm/100
            offsets=np.r_[0,np.cumsum([len(c) for c in clouds[:i+1]])]
            frame=np.repeat(np.arange(i+1),np.diff(offsets))
            if len(frame)!=len(corrected):raise ValueError('History ordering mismatch')
            fused,consensus=fuse(corrected,frame,n)
            wide,strict=fuse(corrected,frame,n,radius=.05,min_views=3)
            curves={'fused':fused,'consensus':consensus,'wide':wide,'strict':strict}
            for row in group.itertuples(index=False):
                j=int(row.target);h=float(row.horizon);key=(r.sha256,i,j,h)
                if key in seen or not 0<=i<j<len(t) or abs(t[j]-t[i]-h)>.111:raise ValueError('Window drift')
                seen.add(key);f,move,angle,_=a.get_input(t,pos,yaw,cmd,i,j,h,cal);q=a.predict(motion[h],f);rot=np.exp(1j*yaw[i]);c0=pos[i]+move*rot;y0=yaw[i]+angle
                hist=maximum_filter(g.raster(p,c0,y0),size=5,mode='constant')&~maximum_filter(g.raster(clouds[i],c0,y0),size=5,mode='constant')
                pred={};target,_,valid=layers(j)
                for mode,(c,y) in {'learned':(pos[i]+(move+complex(*q[:2]))*rot,y0+q[2]),'oracle':(pos[j],yaw[j])}.items():
                    pred[mode+'_raw']=g.raster(p,c,y);pred[mode+'_corrected']=g.raster(p+n*cm/100,c,y)
                    # Matched per-frame correction control for the curve arms.
                    framepts=np.concatenate([clouds[k]+geom.normals(clouds[k],np.full_like(clouds[k],pos[k]))*cm/100 for k in range(i+1)])
                    pred[mode+'_frame_points']=g.raster(framepts,c,y)
                    for k,z in curves.items():pred[mode+'_'+k]=g.raster(z,c,y)
                c=pos[i]+(move+complex(*q[:2]))*rot; y=y0+q[2]
                cov=unc[h]; offsets,weights=sigma_points(cov)
                for name,z in [('corrected',corrected),('consensus',consensus)]:
                    prob=occupancy(g.raster,z,c,y,rot,offsets,weights)
                    for threshold,label in [(0.5,'prob'),(0.25,'prob_lo'),(0.75,'prob_hi')]:
                        pred[label+'_'+name]=prob>=threshold
                err=a.target_pose(pos,yaw,i,j,move,angle)-q;err[2]=a.wrap(err[2])
                pose_rows.append(dict(episode=r.sha256,anchor=i,target=j,horizon=h,xy_cm=100*np.linalg.norm(err[:2]),yaw_deg=abs(np.rad2deg(err[2])),mahalanobis2=float(err@np.linalg.solve(cov,err))))
                for reg,m in {'full':valid,'historical_only':hist&valid}.items():
                    old=idx.loc[(*key,reg)]
                    if int(old.valid_cells)!=int(m.sum()) or int(old.truth)!=int((m&target).sum()):raise ValueError('Fixed support drift')
                    for method,mask in pred.items():rows.append(dict(seed=56,episode=r.sha256,anchor=i,target=j,horizon=h,task='perimeter',region=reg,method=method,**b.counts(mask,target,m)))
                if h==2 and sum(x.startswith(f'E{en:02d}_') for x in gallery)<3:gallery.append(g.picture(out,f'E{en:02d}_anchor{i}_target{j}',[(k,pred[k]) for k in ('learned_corrected','learned_fused','learned_consensus','learned_wide','learned_strict')]+[('Truth',target)],target,valid))
        print('Windows',len(seen),flush=True)
    expected=set(ref[ref.region=='full'][['episode','anchor','target','horizon']].itertuples(index=False,name=None))
    if not seen or (not args.smoke and seen!=expected):raise ValueError('Coverage drift')
    if any(a.sha(p)!=h for p,h in hashes.items()):raise ValueError('Protected file changed')
    pd.DataFrame(pose_rows).to_csv(out/'pose_windows.csv',index=False)
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False);ep=b.summarize(df);ep.to_csv(out/'episodes.csv',index=False)
    s=ep.groupby(['horizon','region','method'])[b.METRICS+['fp','pred','truth']].mean();s.to_csv(out/'summary.csv')
    rng=np.random.default_rng(6702); contrasts=[]
    for (h,reg),gg in ep.groupby(['horizon','region']):
        for metric in ('dice','precision','recall','f1_10cm'):
            piv=gg.pivot(index='episode',columns='method',values=metric)
            for k in ('prob_corrected','prob_consensus','prob_lo_corrected','prob_lo_consensus','prob_hi_corrected','prob_hi_consensus'):
                for refname in ('learned_'+k.split('_')[-1],'learned_corrected') if k.endswith('consensus') else ('learned_corrected',):
                    delta=100*(piv[k]-piv[refname]).dropna().to_numpy();N=len(delta)
                    if N:
                        lo,hi=np.percentile(delta[rng.integers(N,size=(5000,N))].mean(1),[2.5,97.5]);contrasts.append(dict(horizon=h,region=reg,metric=metric,method=k,reference=refname,episodes=N,wins=int((delta>0).sum()),gain_pp=delta.mean(),low_pp=lo,high_pp=hi))
    d=pd.DataFrame(contrasts);d.to_csv(out/'paired.csv',index=False)
    report='V68A pose uncertainty; oracle pose diagnostic only\n'+s.loc[(2.,'historical_only')].round(4).to_string()+'\nFull-grid Dice\n'+s.xs('full',level='region').dice.unstack().round(4).to_string()+'\nPaired 2s contrasts\n'+d[(d.horizon==2)&(d.region=='historical_only')&(d.metric=='dice')].round(4).to_string(index=False)
    (out/'READ_ME.txt').write_text(report,encoding='utf-8');print(report);print('Protected hashes and window checks passed. Saved',out)
    (out/'index.html').write_text('<meta charset=utf-8><h1>V67D observed geometry</h1>'+''.join('<img style="width:100%" src="'+p+'">' for p in gallery),encoding='utf-8')
if __name__=='__main__':main()
