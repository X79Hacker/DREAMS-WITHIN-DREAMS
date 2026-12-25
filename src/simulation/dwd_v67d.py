"""V67D: observed-only local fusion audit, no training or test access.
Requires existing V67A, V65A, V60A and their dependencies. Fixed parameters;
no validation-based selection. Original exported selection paths, measured depth only. Past simulator pose and planned commands supplied.
"""
import argparse, json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import maximum_filter

STEP=.0125
GAP=.12
BIN=.025

def ordered_groups(samples, outlines):
    """Associate measured pixels to original paths, never invent depth at vertices."""
    groups=[]; assigned=set()
    for region, obs in samples.groupby('region_id',sort=False):
        paths=outlines[outlines.region_id==region]
        uv=obs[['u','v']].to_numpy()*[1920,1080]
        best=np.full(len(obs),np.inf); pathid=np.full(len(obs),-1); arc=np.zeros(len(obs))
        for k,(_,p) in enumerate(paths.groupby(['source','path_id'],sort=False)):
            p=p.sort_values('vertex'); xy=p[['u','v']].to_numpy()*[1920,1080]
            closure=p.camera_edge_closure.astype(str).str.lower().isin(['1','true','1.0']).to_numpy()
            lengths=np.linalg.norm(np.diff(xy,axis=0),axis=1); cumulative=np.r_[0,np.cumsum(lengths)]
            for j,L in enumerate(lengths):
                if L<1e-8 or closure[j] or closure[j+1]:continue
                d=xy[j+1]-xy[j]; f=np.clip((uv-xy[j])@d/L**2,0,1)
                dist=np.linalg.norm(uv-xy[j]-f[:,None]*d,axis=1)
                ok=dist<best;best[ok]=dist[ok];pathid[ok]=k;arc[ok]=cumulative[j]+f[ok]*L
        for k in np.unique(pathid[pathid>=0]):
            ids=np.flatnonzero((pathid==k)&(best<=8))
            ids=ids[np.argsort(arc[ids],kind='stable')]; ix=obs.index.to_numpy()[ids]
            if len(ix):groups.append((ix,arc[ids]));assigned.update(ix.tolist())
    return groups,len(assigned)

def load_order(r,v,clouds):
    ep=Path(r.path);d,t,*_=v.telemetry(r)
    f=pd.read_csv(ep/'depth/image-samples.csv',low_memory=False)
    f=f[f.rgb_pixel_aligned.astype(str).str.lower().isin(['1','true','1.0'])]
    f=f[(f.z_depth_m>.03)&(f.z_depth_m<12)&f.u.between(0,1)&f.v.between(0,1)]
    f=f[(f.surface.fillna('').astype(str)+' '+f.region_label.fillna('').astype(str)).str.contains('boundary|curb|edge|perimeter',case=False)]
    o=pd.read_csv(ep/'depth/image-outlines.csv',low_memory=False)
    o=o[(o.layer=='original')&(o.image_width==1920)&(o.image_height==1080)]
    fg=f.groupby(f.image.map(v.key)).indices; og=o.groupby(o.image.map(v.key)).indices
    result=[]; stats=[]
    for i,name in enumerate(d.image):
        key=v.key(name); obs=f.iloc[fg.get(key,[])].reset_index(drop=True); outline=o.iloc[og.get(key,[])]
        if len(obs)!=len(clouds[i]):raise ValueError('Depth row count mismatch '+key)
        if len(obs) and (obs.capture_id.nunique()!=1 or not np.allclose(obs.image_capture_sim_s,t[i],atol=1e-5,rtol=0)):raise ValueError('Sample sync mismatch '+key)
        if len(obs):outline=outline[outline.capture_id==obs.capture_id.iloc[0]]
        groups,count=ordered_groups(obs,outline);result.append(groups);stats.append(dict(frame=i,samples=len(obs),associated=count,paths=len(groups)))
    return result,stats

def ordered_curves(points,groups):
    extra={k:[] for k in ('polyline','spline','fourier')}
    for ix,arc in groups:
        p=points[ix]; cuts=np.flatnonzero((abs(np.diff(p))>GAP)|(np.diff(arc)>30)|(np.diff(arc)<1e-6))+1
        for chain in np.split(p,cuts):
            if len(chain)<2:continue
            for k in extra:extra[k].append(render_path(chain,k))
    return {k:np.concatenate([points]+vv) for k,vv in extra.items()}

def render_path(p,kind):
    if len(p)<2:return p.copy()
    dist=np.r_[0,np.cumsum(abs(np.diff(p)))]; L=dist[-1]
    if L<=0:return p[:1]
    s=dist/L; q=np.linspace(0,1,max(2,int(np.ceil(L/STEP))+1))
    line=np.interp(q,s,p.real)+1j*np.interp(q,s,p.imag)
    if kind=='polyline' or len(p)<4:return line
    if kind=='spline': z=PchipInterpolator(s,p.real)(q)+1j*PchipInterpolator(s,p.imag)(q)
    elif kind=='fourier':
        K=min(4,len(p)-2); k=np.arange(1,K+1)
        base=(1-s)*p[0]+s*p[-1]; A=np.sin(np.pi*s[:,None]*k)
        coef=np.linalg.solve(A.T@A+.02*np.eye(K),A.T@(p-base))
        z=(1-q)*p[0]+q*p[-1]+np.sin(np.pi*q[:,None]*k)@coef
    else:raise ValueError(kind)
    # Reject large deviations from the observed piecewise-linear support.
    if np.max(abs(z-line))>.035:return line
    return z

def fuse(points, frame, normals, radius=.035, min_views=2):
    # One vote per frame, bounded association, compatible normal axes.
    points=np.asarray(points,complex); frame=np.asarray(frame); normals=np.asarray(normals,complex)
    if not len(points): return points,points
    xy=np.c_[points.real,points.imag]; tree=cKDTree(xy)
    # deterministic voxel representatives; no future information
    _,ids=np.unique(np.floor(xy/.025).astype(np.int64),axis=0,return_index=True)
    used=np.zeros(len(points),bool); fused=[]; consensus=[]
    for i in ids:
        if used[i]:continue
        jj=np.asarray(tree.query_ball_point(xy[i],radius),int)
        jj=jj[~used[jj]]
        if abs(normals[i])>.5:
            jj=jj[(abs(normals[jj])<.5)|(abs(np.real(normals[jj]*np.conj(normals[i])))>=.866)]
        if not len(jj):continue
        # Avoid merging points with opposing oriented normals.
        jj=jj[(abs(normals[jj])<.5)|(abs(normals[i])<.5)|(np.real(normals[jj]*np.conj(normals[i]))>=.866)]
        if not len(jj):continue
        used[jj]=True
        votes=np.array([np.mean(points[jj[frame[jj]==f]]) for f in np.unique(frame[jj])])
        z=np.median(votes.real)+1j*np.median(votes.imag)
        fused.append(z)
        if len(votes)>=min_views:consensus.append(z)
    # retain unmatched observations in conservative arm
    return np.r_[np.asarray(fused,complex),points[~used]],np.asarray(consensus,complex)

def tests():
    p=np.array([0,.01j,.02j,1,1+.01j],complex); f=np.array([0,1,2,0,0]); n=np.ones(5,complex)
    a,b=fuse(p,f,n);assert len(a)==2 and len(b)==1 and abs(b[0]-.01j)<1e-8
    a,b=fuse(p[:1],f[:1],n[:1]);assert len(a)==1 and not len(b)
    a,b=fuse(np.array([0,.01j]),np.array([0,1]),np.array([1,-1]));assert len(a)==2 and not len(b)
    print('V67D synthetic fusion, distinct normals and frame-vote tests passed',flush=True)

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
    out=run/('v67d_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    (out/'protocol.json').write_text(json.dumps(dict(offset_cm=cm,gap_m=GAP,bin_m=BIN,step_m=STEP,smoke=args.smoke,hashes=hashes,primary='learned_fused vs learned_corrected, 2s historical_only',note='Frame-balanced local robust point fusion; no curve fitting; fixed radii 3.5 and 5 cm; no privileged geometry; oracle pose diagnostic only; no compression claim'),indent=2))
    rows=[];seen=set();gallery=[]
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
                for reg,m in {'full':valid,'historical_only':hist&valid}.items():
                    old=idx.loc[(*key,reg)]
                    if int(old.valid_cells)!=int(m.sum()) or int(old.truth)!=int((m&target).sum()):raise ValueError('Fixed support drift')
                    for method,mask in pred.items():rows.append(dict(seed=56,episode=r.sha256,anchor=i,target=j,horizon=h,task='perimeter',region=reg,method=method,**b.counts(mask,target,m)))
                if h==2 and sum(x.startswith(f'E{en:02d}_') for x in gallery)<3:gallery.append(g.picture(out,f'E{en:02d}_anchor{i}_target{j}',[(k,pred[k]) for k in ('learned_corrected','learned_fused','learned_consensus','learned_wide','learned_strict')]+[('Truth',target)],target,valid))
        print('Windows',len(seen),flush=True)
    expected=set(ref[ref.region=='full'][['episode','anchor','target','horizon']].itertuples(index=False,name=None))
    if not seen or (not args.smoke and seen!=expected):raise ValueError('Coverage drift')
    if any(a.sha(p)!=h for p,h in hashes.items()):raise ValueError('Protected file changed')
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False);ep=b.summarize(df);ep.to_csv(out/'episodes.csv',index=False)
    s=ep.groupby(['horizon','region','method'])[b.METRICS+['fp','pred','truth']].mean();s.to_csv(out/'summary.csv')
    rng=np.random.default_rng(6702); contrasts=[]
    for (h,reg),gg in ep.groupby(['horizon','region']):
        for metric in ('dice','precision','recall','f1_10cm'):
            piv=gg.pivot(index='episode',columns='method',values=metric)
            for k in ('fused','consensus','wide','strict'):
                for refname in ('learned_corrected','learned_frame_points'):
                    delta=100*(piv['learned_'+k]-piv[refname]).dropna().to_numpy();N=len(delta)
                    if N:
                        lo,hi=np.percentile(delta[rng.integers(N,size=(5000,N))].mean(1),[2.5,97.5]);contrasts.append(dict(horizon=h,region=reg,metric=metric,method='learned_'+k,reference=refname,episodes=N,wins=int((delta>0).sum()),gain_pp=delta.mean(),low_pp=lo,high_pp=hi))
    d=pd.DataFrame(contrasts);d.to_csv(out/'paired.csv',index=False)
    report='V67D observed-only geometry; oracle pose diagnostic only\n'+s.loc[(2.,'historical_only')].round(4).to_string()+'\nFull-grid Dice\n'+s.xs('full',level='region').dice.unstack().round(4).to_string()+'\nPaired 2s contrasts\n'+d[(d.horizon==2)&(d.region=='historical_only')&(d.metric=='dice')].round(4).to_string(index=False)
    (out/'READ_ME.txt').write_text(report,encoding='utf-8');print(report);print('Protected hashes and window checks passed. Saved',out)
    (out/'index.html').write_text('<meta charset=utf-8><h1>V67D observed geometry</h1>'+''.join('<img style="width:100%" src="'+p+'">' for p in gallery),encoding='utf-8')
if __name__=='__main__':main()
