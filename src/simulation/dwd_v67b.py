"""V67B: observed-only continuous geometry audit, no training or test access.
Requires existing V67A, V65A, V60A and their dependencies. Fixed parameters;
no validation-based selection. Curves inferred from unordered depth clouds,
not VISOMETRA path IDs. Past simulator pose and planned commands supplied.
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

def unique_points(p):
    p=np.asarray(p,complex); p=p[np.isfinite(p)]
    if not len(p): return p
    _,inv=np.unique(np.floor(np.c_[p.real,p.imag]/BIN).astype(int),axis=0,return_inverse=True)
    inv=inv.ravel(); n=np.bincount(inv)
    return (np.bincount(inv,weights=p.real)+1j*np.bincount(inv,weights=p.imag))/n

def paths(p):
    """Mutual directional nearest neighbors, local PCA, bounded gap, no branches."""
    p=unique_points(p); N=len(p)
    if N<3:return [p] if N==1 else [p[k:k+1] for k in range(N)]
    xy=np.c_[p.real,p.imag]; d,ix=cKDTree(xy).query(xy,k=min(12,N),distance_upper_bound=GAP)
    choices=[]
    for i in range(N):
        ids=ix[i][np.isfinite(d[i])]; ids=ids[ids!=i]
        if len(ids)<2: choices.append(set());continue
        delta=xy[ids]-xy[i]; cov=delta.T@delta
        eig,vec=np.linalg.eigh(cov)
        if eig[-1]<=1e-12 or eig[0]>.35*eig[-1]:choices.append(set());continue
        along=delta@vec[:,-1]; length=np.linalg.norm(delta,axis=1)
        good=abs(along)>=.85*length
        chosen=set()
        for sign in (-1,1):
            cand=np.flatnonzero(good&(sign*along>0))
            if len(cand):chosen.add(int(ids[cand[np.argmin(length[cand])]]))
        choices.append(chosen)
    adj=[sorted(j for j in choices[i] if i in choices[j]) for i in range(N)]
    seen=set(); out=[]
    for start in sorted(range(N),key=lambda i:(len(adj[i])==2,i)):
        if start in seen:continue
        chain=[]; i=start
        while i not in seen:
            seen.add(i);chain.append(i)
            nxt=[j for j in adj[i] if j not in seen]
            if not nxt:break
            i=nxt[0]
        out.append(p[chain])
    return out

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

def reconstruct(p):
    chains=paths(p)
    return {k:np.concatenate([render_path(c,k) for c in chains]) if chains else np.empty(0,complex) for k in ('polyline','spline','fourier')}

def tests():
    p=np.r_[np.arange(12)*.04, 1+1j+np.arange(12)*.04]
    c=paths(p); assert sum(map(len,c))==len(p)
    assert all(np.all(abs(np.diff(x))<=GAP+1e-9) for x in c)
    for k,z in reconstruct(p).items():
        assert len(z)>=len(p) and np.all((abs(z.imag)<1e-8)|(abs(z.imag-1)<1e-8)),k
    assert not len(reconstruct([])['fourier'])
    print('V67B synthetic gap, coverage and curve tests passed',flush=True)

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
    out=run/('v67b_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    (out/'protocol.json').write_text(json.dumps(dict(offset_cm=cm,gap_m=GAP,bin_m=BIN,step_m=STEP,smoke=args.smoke,hashes=hashes,primary='learned_polyline vs learned_corrected, 2s historical_only',note='Unordered depth only; per-frame connectivity; no privileged geometry; oracle pose diagnostic only; no compression claim'),indent=2))
    rows=[];seen=set();gallery=[]
    for en,r in enumerate(val.itertuples(index=False),1):
        print('Development',en,r.episode,flush=True)
        t,pos,yaw,cmd,clouds,layers,history=geom.load_episode(r,v,w)
        cases=ref[(ref.episode==r.sha256)&(ref.region=='full')].sort_values(['anchor','horizon'])
        if args.smoke:cases=cases[cases.horizon==2].head(3)
        cache={k:[] for k in ('polyline','spline','fourier')};cursor=0
        for i,group in cases.groupby('anchor'):
            i=int(i);p,n=history(i)
            # Per-frame connectivity avoids linking points from unrelated times.
            while cursor<=i:
                cloud=np.asarray(clouds[cursor],complex); normal=geom.normals(cloud,np.full_like(cloud,pos[cursor])); rec=reconstruct(cloud+normal*cm/100)
                for k in cache:cache[k].append(rec[k])
                cursor+=1
            curves={k:np.concatenate(vv) for k,vv in cache.items()}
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
                if h==2 and sum(x.startswith(f'E{en:02d}_') for x in gallery)<3:gallery.append(g.picture(out,f'E{en:02d}_anchor{i}_target{j}',[(k,pred[k]) for k in ('learned_corrected','learned_frame_points','learned_polyline','learned_spline','learned_fourier')]+[('Truth',target)],target,valid))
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
            for k in ('polyline','spline','fourier'):
                for refname in ('learned_corrected','learned_frame_points'):
                    delta=100*(piv['learned_'+k]-piv[refname]).dropna().to_numpy();N=len(delta)
                    if N:
                        lo,hi=np.percentile(delta[rng.integers(N,size=(5000,N))].mean(1),[2.5,97.5]);contrasts.append(dict(horizon=h,region=reg,metric=metric,method='learned_'+k,reference=refname,episodes=N,wins=int((delta>0).sum()),gain_pp=delta.mean(),low_pp=lo,high_pp=hi))
    d=pd.DataFrame(contrasts);d.to_csv(out/'paired.csv',index=False)
    report='V67B observed-only geometry; oracle pose diagnostic only\n'+s.loc[(2.,'historical_only')].round(4).to_string()+'\nFull-grid Dice\n'+s.xs('full',level='region').dice.unstack().round(4).to_string()+'\nPaired 2s contrasts\n'+d[(d.horizon==2)&(d.region=='historical_only')&(d.metric=='dice')].round(4).to_string(index=False)
    (out/'READ_ME.txt').write_text(report,encoding='utf-8');print(report);print('Protected hashes and window checks passed. Saved',out)
    (out/'index.html').write_text('<meta charset=utf-8><h1>V67B observed geometry</h1>'+''.join('<img style="width:100%" src="'+p+'">' for p in gallery),encoding='utf-8')
if __name__=='__main__':main()
