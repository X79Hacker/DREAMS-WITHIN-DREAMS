"""V77A: train-only local boundary correspondence, development geometry audit."""
import argparse, json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import torch

def xy(q):
    return np.column_stack((q.real,q.imag))

def features(q,center):
    # Local PCA normal, oriented away from current rover; no map at inference.
    q=np.asarray(q,complex)
    X=np.zeros((len(q),5)); normal=np.zeros(len(q),complex)
    if len(q)<3:return X,normal
    tree=cKDTree(xy(q))
    for i,z in enumerate(q):
        ids=tree.query_ball_point(xy(q[i:i+1])[0],.20)
        if len(ids)<3:continue
        pts=xy(q[ids]-z)
        vals,vec=np.linalg.eigh(np.cov(pts.T))
        if vals[1]<1e-10:continue
        n=complex(*vec[:,0])
        if ((z-center)*n.conjugate()).real<0:n=-n
        normal[i]=n
        X[i]=[1, min(abs(z-center),6), vals[0]/vals[1],
              min(len(ids),30)/30, ((z-center)*n.conjugate()).real/max(abs(z-center),1e-6)]
    return X,normal

def fit(groups):
    # Equal episode weighting; bounded signed normal displacement.
    A=np.eye(5)*.01; A[0,0]=1e-8; B=np.zeros(5)
    for X,y in groups:
        A+=X.T@X/len(X); B+=X.T@y/len(X)
    return np.linalg.solve(A,B)

def correct(q,X,n,coef):
    return q+n*np.clip(X@coef,-.15,.15)

def self_test():
    q=np.arange(40)*.025+1j*.5
    X,n=features(q,0j)
    assert np.all(n.imag>.99)
    coef=fit([(X,np.full(len(q),.07))])
    assert np.mean(abs(correct(q,X,n,coef)-(q+.07j)))<.002
    X,n=features(q[:1],0j)
    assert np.array_equal(correct(q[:1],X,n,coef),q[:1])
    print('Synthetic normal, regression, correction tests passed')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path)
    for k in ('self-test','smoke'):ap.add_argument('--'+k,action='store_true')
    args=ap.parse_args()
    self_test()
    if args.self_test:return
    import dwd_v76b as h
    a,b,c,p,v,w,D=h.a,h.b,h.c,h.p,h.v,h.w,h.D
    h.self_test()
    run=(args.run or D.DEFAULT).resolve()
    train,val,seeds,unused,refs,expected,hashes,cal=a.load_run(run.parent,False,'cpu')
    del unused
    split=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    cols=['sha256','role','group','family','path','status']
    norm=lambda d:d[cols].sort_values('sha256').reset_index(drop=True)
    assert norm(split).equals(norm(pd.concat([train,val])))
    assert not set(train.sha256)&set(val.sha256)
    assert not any('bev model1' in s.lower() for s in split.path)
    files=[run/k for k in ('split.csv','motion_residual.npz','motion_train_windows.csv','windows.csv')]
    assert set(pd.read_csv(files[2]).episode)<=set(train.sha256)
    with np.load(files[1],allow_pickle=False) as f:
        i=list(f['horizons']).index(2.)
        motion=tuple(f[k][i] for k in ('means','stds','coefficients'))
    files += [run/f'seed_{s}'/'matched.pt' for s in seeds]
    files += [Path(z.__file__) for z in (h,h.m,D,a,b,c,p,w)]
    hashes.update({str(f):a.sha(f) for f in files})
    if args.smoke:train=train.iloc[:1];val=val.iloc[:1]
    out=Path('v77a_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    def windows(r):
        ep=Path(r.path);d,t,pos,yaw,cmd=v.telemetry(r)
        idx=v.load(ep/'world_model/index.json')
        records={v.key(z['image']):z for z in idx['records']}
        clouds=w.depth(ep,d,t,records)
        road=h.perimeter(ep,idx,[records[v.key(name)] for name in d.image])
        tree=cKDTree(xy(road))
        data=sorted([z for z in b.a.read(r,cal) if z[4][3]==2.],key=lambda z:z[4][1])
        raw=fine=p.empty();cursor=0
        for x,u,y,_,key in (data[:1] if args.smoke else data):
            sig,i,j,dt=key
            assert sig==r.sha256 and j>i
            while cursor<i:
                q=np.asarray(clouds[cursor],complex);time=float(t[cursor])
                raw=c.update(raw,q,time,1024,'fourier_residual')
                fine=D.update(fine,q,time,True)
                assert D.unpack(fine)[0]==raw and len(fine)<=1024
                cursor+=1
            assert c.decode(raw)[0]<t[i]
            coarse,q,_=h.packet_points(fine)
            X,n=features(q,pos[i])
            f,move,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,dt,cal)
            assert np.array_equal(u,plan)
            res=a.predict(motion,f)
            pc=pos[i]+(move+complex(*res[:2]))*np.exp(1j*yaw[i])
            ph=yaw[i]+angle+res[2]
            masks={k:z[0] for k,z in b.region_masks(torch.from_numpy(x[None]),(y[2]>0)[None]).items()}
            yield key,coarse,q,X,n,road,tree,[( 'learned',pc,ph),('oracle',pos[j],yaw[j])],masks,y
    groups=[]
    for r in train.itertuples(index=False):
        xx=[];yy=[]
        for key,coarse,q,X,n,road,tree,poses,masks,y in windows(r):
            if not len(q):continue
            dist,ids=tree.query(xy(q))
            good=(abs(n)>0)&(dist<=.20)
            xx.append(X[good]);yy.append(np.clip(((road[ids]-q)*n.conj()).real[good],-.15,.15))
        if xx and sum(map(len,xx)):groups.append((np.concatenate(xx),np.concatenate(yy)))
        print('Train',r.episode,flush=True)
    assert groups,'No training correspondences'
    coef=fit(groups)
    fixed=float(np.mean([np.mean(y) for X,y in groups]))
    (out/'protocol.json').write_text(json.dumps(dict(coefficients=coef.tolist(),fixed_m=fixed,training_episodes=len(groups),smoke=args.smoke,primary='learned pose historical_only perimeter F2.5',note='Geometry only; no neural forecast claim. Oracle nearest map point diagnostic. Fixed offset fitted on train.'),indent=2))
    rows=[];seen=set()
    for r in val.itertuples(index=False):
        for key,coarse,q,X,n,road,tree,poses,masks,y in windows(r):
            assert key in expected and key not in seen
            seen.add(key)
            for reg,mask in masks.items():
                ref=refs[seeds[0]].loc[(*key,reg)]
                assert mask.sum()==ref.valid_cells and ((y[0]>0)&mask).sum()==ref.truth
            # Oracle correspondence never used in deployable arms.
            oracle=road[tree.query(xy(q))[1]] if len(q) else q
            arms=dict(coarse=coarse,detail=q,fixed=q+fixed*n,learned=correct(q,X,n,coef),oracle_map=oracle)
            _,tc,th=poses[1]
            target=h.local(road,tc,th)
            for pose,pc,ph in poses:
                for arm,z in arms.items():
                    for reg in h.REGIONS:
                        mask=masks[reg]
                        rows.append(dict(episode=key[0],anchor=key[1],target=key[2],pose=pose,region=reg,target_kind='perimeter',arm=arm,**h.continuous(h.restrict(h.local(z,pc,ph),mask),h.restrict(target,mask))))
        print('Dev',r.episode,len(seen),flush=True)
    assert args.smoke or seen=={k for k in expected if k[3]==2.}
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False)
    ep=h.aggregate(df);ep.to_csv(out/'episodes.csv',index=False)
    keys=['pose','region','target_kind']
    summary=ep.groupby(keys+['arm'])[['F1.25','F2.5','F5','F10','pred_to_ref_cm20','ref_to_pred_cm20']].mean()
    summary.to_csv(out/'summary.csv');print(summary.round(4))
    pairs=[]
    for arm in ('fixed','learned','oracle_map'):
        for ref in ('detail','coarse'):
            pairs+=h.paired(ep,keys,'F2.5',arm,ref)
    pairs+=h.paired(ep,keys,'F2.5','learned','fixed')
    pp=pd.DataFrame(pairs);pp.to_csv(out/'paired.csv',index=False);print(pp[pp.region=='historical_only'].to_string(index=False))
    assert all(a.sha(f)==s for f,s in hashes.items())
    print('Protected hashes passed. Saved',out.resolve())
if __name__=='__main__':main()
