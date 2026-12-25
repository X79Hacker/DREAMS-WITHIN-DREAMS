"""V65A geometry audit. Run next to dwd_v60a.py. No neural training.
Fit a single signed offset using only training anchors. Compare raw and
corrected uncompressed depth memory at base, learned and oracle poses.
Positive means away from the observing rover, assuming it is inside the road.
Only scoring uses simulator paint, validity and perimeter masks. Oracle pose
uses future telemetry. Historical support is a proxy, not verified occlusion.
"""
import argparse,json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter,distance_transform_edt
from scipy.spatial import cKDTree
from PIL import Image
DEFAULT=Path('v51fix_paired_20261217_165636_126531')/'v52_20261217_184848_958087'/'v56a_v52_20261217_202624_872099'/'v60b_20261217_224130_099634'
OFFSETS=(0,5,-5,10,-10,15,-15,20,-20)

def normals(points,centers):
    # Local PCA on observations through the anchor only. Keep ambiguous
    # corners and near-tangent rays unchanged. All distances in metres.
    if len(points)<4:return np.zeros_like(points)
    p=np.column_stack((points.real,points.imag))
    dist,idx=cKDTree(p).query(p,k=min(24,len(p)),distance_upper_bound=.24)
    ok=np.isfinite(dist)
    a=p[np.minimum(idx,len(p)-1)]
    mu=(a*ok[...,None]).sum(1)/ok.sum(1)[:,None]
    a=(a-mu[:,None])*ok[...,None]
    cov=a.transpose(0,2,1)@a/ok.sum(1)[:,None,None]
    eig,basis=np.linalg.eigh(cov)
    n=basis[:,0,0]+1j*basis[:,1,0]
    ray=points-centers
    dot=(n*ray.conjugate()).real
    use=(ok.sum(1)>=4)&(eig[:,1]>.0004)&(eig[:,0]<.35*eig[:,1])&(abs(dot)>.12*abs(ray))
    return np.where(use,n*np.sign(dot),0j)

def mask(ep,rec,name):
    with Image.open(ep/rec['ego_prefix']/(name+'.pgm')) as im:
        if im.size!=(120,120):raise ValueError('Expected 120x120 BEV')
        return np.asarray(im)>0

def load_episode(r,v,w):
    ep=Path(r.path)
    data,t,pos,yaw,cmd=v.telemetry(r)
    index=v.load(ep/'world_model/index.json')
    if abs(index['ego_grid']['resolution_m']-.05)>1e-6:raise ValueError('Expected 5 cm cells')
    records={v.key(b['image']):b for b in index['records']}
    clouds=w.depth(ep,data,t,records)
    def layers(i):
        rec=records[v.key(data.image.iloc[i])]
        if rec['frame_id']!=data.frame_id.iloc[i] or abs(float(rec['capture_sim_s'])-t[i])>1e-5:
            raise ValueError('Target synchronization mismatch')
        valid=mask(ep,rec,'valid')
        return mask(ep,rec,'boundary')&valid,mask(ep,rec,'paint')&valid,valid
    def history(i):
        pts=np.concatenate(clouds[:i+1])
        origins=np.repeat(pos[:i+1],[len(c) for c in clouds[:i+1]])
        # Estimate a normal per occupied 2.5 cm world bin. Preserve all
        # original samples for rasterization, including duplicate observations.
        if not len(pts):return pts,pts.copy()
        bins=np.floor(np.c_[pts.real,pts.imag]*40).astype(int)
        _,first,inv=np.unique(bins,axis=0,return_index=True,return_inverse=True)
        n=normals(pts[first],origins[first])
        return pts,n[inv.reshape(-1)]
    return t,pos,yaw,cmd,clouds,layers,history

def project(w,p,n,cm,center,angle):
    return w.grid((p+n*(cm/100.)-center)*np.exp(-1j*angle))

def fit(train,a,v,w,out):
    rows=[]
    for r in train.itertuples(index=False):
        print('Train geometry',r.episode,flush=True)
        t,pos,yaw,cmd,clouds,layers,history=load_episode(r,v,w)
        anchors=sorted({i for i,j,h in a.train_keys(t) if h==2.})
        if not anchors:continue
        # Uniformly spaced training anchors to limit CPU time.
        for i in np.array(anchors)[np.linspace(0,len(anchors)-1,min(6,len(anchors)),dtype=int)]:
            target,_,valid=layers(i)
            p,n=history(i)
            for cm in OFFSETS:
                pred=project(w,p,n,cm,pos[i],yaw[i])&valid
                rows.append(dict(episode=r.sha256,family=r.family,anchor=i,offset_cm=cm,
                                 tp=int((pred&target).sum()),pred=int(pred.sum()),truth=int(target.sum())))
    d=pd.DataFrame(rows)
    if d.empty:raise ValueError('No training anchors')
    d.to_csv(out/'train_anchors.csv',index=False)
    e=d.groupby(['family','episode','offset_cm'])[['tp','pred','truth']].sum().reset_index()
    e=e[e.truth>0].copy()
    e['dice']=2*e.tp/(e.pred+e.truth)
    table=e.groupby(['family','offset_cm']).dice.mean().unstack().reindex(columns=OFFSETS)
    scores=e.groupby('offset_cm').dice.mean().reindex(OFFSETS)
    if not np.isfinite(scores).all():raise ValueError('No valid offset scores')
    table.loc['episode_mean']=scores
    table.to_csv(out/'train_offsets.csv')
    chosen=int(scores.idxmax())
    print('Train only offset (cm)',chosen,flush=True)
    return chosen,table

def summary(b,rows,out):
    df=pd.DataFrame(rows)
    df.to_csv(out/'windows.csv',index=False)
    ep=b.summarize(df)
    ep.to_csv(out/'episodes.csv',index=False)
    s=ep.groupby(['horizon','region','task','method'])[b.METRICS+['fp','pred','truth']].mean()
    s.to_csv(out/'summary.csv')
    comparisons=[]
    for (h,reg,task),g in ep.groupby(['horizon','region','task']):
        p=g.pivot(index='episode',columns='method',values='dice')
        for x,y in [('learned_corrected','learned_raw'),('base_corrected','base_raw'),
                    ('oracle_corrected','oracle_raw'),('learned_raw','base_raw'),
                    ('oracle_raw','learned_raw'),('oracle_corrected','learned_corrected')]:
            d=(p[x]-p[y]).dropna()*100
            comparisons.append(dict(horizon=h,region=reg,task=task,method=x,reference=y,
                                    episodes=len(d),wins=int((d>0).sum()),gain_pp=d.mean()))
    contrasts=pd.DataFrame(comparisons)
    contrasts.to_csv(out/'paired.csv',index=False)
    return s,contrasts

def tests():
    pts=np.arange(-10,11)*.04+1j
    n=normals(pts,np.zeros_like(pts))
    assert np.allclose(n,1j) and np.allclose(pts+.1*n,pts.real+1.1j)
    assert np.allclose(normals(pts,np.full_like(pts,2j)),-1j)
    assert not normals(pts[:2],pts[:2]).any()
    print('Synthetic normal direction and sparse input checks passed')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=DEFAULT,help='V60B output folder')
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    tests()
    if args.self_test:return
    import dwd_v60a as a
    v,w,b=a.v,a.w,a.b
    run=args.run.resolve()
    if not (run/'motion_residual.npz').is_file():raise ValueError('Use --run with the V60B folder containing motion_residual.npz')
    cfg=json.loads((run/'protocol.json').read_text())
    if cfg['args'].get('smoke') or cfg.get('budget')!=1024:raise ValueError('Expected completed V60B')
    split=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    train=split[split.role=='train'];val=split[split.role=='val']
    if (set(split.role)!={'train','val'} or split.sha256.duplicated().any() or
        set(split.status)!={'native_candidate'} or split.groupby('group').role.nunique().max()>1 or
        set(train.family.str.lower())!={'bypass','doubles','tree'} or set(val.family.str.lower())!={'x'}):
        raise ValueError('Unexpected native split')
    lineage=pd.read_csv(run/'motion_train_windows.csv')
    if set(lineage.episode)!=set(train.sha256):raise ValueError('Motion training split mismatch')
    calfile=run.parent.parent.parent/'motion.npy'
    files=[run/f for f in ['split.csv','protocol.json','motion_train_windows.csv','motion_residual.npz','windows.csv']]+[calfile]
    hashes={str(p):a.sha(p) for p in files}
    cal=np.load(calfile,allow_pickle=False)
    with np.load(run/'motion_residual.npz',allow_pickle=False) as z:
        motion={float(h):(z['means'][i],z['stds'][i],z['coefficients'][i]) for i,h in enumerate(z['horizons'])}
    if args.smoke:train=train.iloc[:1];val=val.iloc[:1]
    ref=pd.read_csv(run/'windows.csv')
    ref=ref[(ref.seed==56)&(ref.task=='perimeter')&(ref.method=='learned_fourier_1024B')&ref.episode.isin(val.sha256)]
    idx=ref.set_index(['episode','anchor','target','horizon','region'])
    if not idx.index.is_unique or set(ref.episode)!=set(val.sha256):raise ValueError('Reference coverage error')
    out=run/('v65a_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('CPU audit. Output',out,flush=True)
    cm,table=fit(train,a,v,w,out)
    (out/'protocol.json').write_text(json.dumps(dict(offset_cm=cm,smoke=args.smoke,hashes=hashes,
        note='Uncompressed memory. Six or fewer anchors per training episode. Oracle uses true future pose. No test.'),indent=2))
    rows=[];anchors=[];seen=set()
    for r in val.itertuples(index=False):
        print('Development',r.episode,flush=True)
        t,pos,yaw,cmd,clouds,layers,history=load_episode(r,v,w)
        cases=ref[(ref.episode==r.sha256)&(ref.region=='full')].sort_values(['anchor','horizon'])
        if args.smoke:cases=cases[cases.horizon==2].head(3)
        for i,group in cases.groupby('anchor'):
            i=int(i);p,n=history(i)
            bound,paint,valid=layers(i)
            raw=project(w,p,n,0,pos[i],yaw[i])&valid
            corr=project(w,p,n,cm,pos[i],yaw[i])&valid
            def distance(mask):
                return float(5*np.median(distance_transform_edt(~mask)[raw])) if raw.any() and mask.any() else np.nan
            def dice(pred):
                return 2*int((pred&bound).sum())/max(1,int(pred.sum()+bound.sum()))
            anchors.append(dict(episode=r.sha256,anchor=i,paint_median_cm=distance(paint),
                boundary_median_cm=distance(bound),raw_dice=dice(raw),corrected_dice=dice(corr),
                fraction_oriented=float((abs(n)>0).mean()) if len(n) else 0.))
            for row in group.itertuples(index=False):
                j=int(row.target);h=float(row.horizon)
                key=(r.sha256,i,j,h)
                if j<=i or key in seen or abs(t[j]-t[i]-h)>.111:raise ValueError('Invalid window')
                seen.add(key)
                features,move,angle,_=a.get_input(t,pos,yaw,cmd,i,j,h,cal)
                q=a.predict(motion[h],features)
                rot=np.exp(1j*yaw[i])
                poses={'base':(pos[i]+move*rot,yaw[i]+angle),
                       'learned':(pos[i]+(move+complex(*q[:2]))*rot,yaw[i]+angle+q[2]),
                       'oracle':(pos[j],yaw[j])}
                c,theta=poses['base']
                memory=project(w,p,n,0,c,theta)
                now=w.grid((clouds[i]-c)*np.exp(-1j*theta))
                hist=(maximum_filter(memory,size=5,mode='constant')&
                      ~maximum_filter(now,size=5,mode='constant'))
                bound,paint,valid=layers(j)
                for reg,m in [('full',valid),('historical_only',hist&valid)]:
                    old=idx.loc[(*key,reg)]
                    if int(old.valid_cells)!=int(m.sum()) or int(old.truth)!=int((m&bound).sum()):
                        raise ValueError('V60B fixed mask or target drift '+str(key))
                    for name,(center,heading) in poses.items():
                        for label,offset in [('raw',0),('corrected',cm)]:
                            pred=project(w,p,n,offset,center,heading)
                            for task,target in [('perimeter',bound),('paint',paint)]:
                                rows.append(dict(seed=56,episode=r.sha256,anchor=i,target=j,horizon=h,
                                    task=task,region=reg,method=name+'_'+label,**b.counts(pred,target,m)))
        print('Windows',len(seen),flush=True)
    if not seen or (not args.smoke and len(seen)!=len(ref[ref.region=='full'])):raise ValueError('Incomplete evaluation')
    if any(a.sha(k)!=valhash for k,valhash in hashes.items()):raise ValueError('Protected source changed')
    an=pd.DataFrame(anchors);an.to_csv(out/'anchor_alignment.csv',index=False)
    s,con=summary(b,rows,out)
    focus=con[(con.horizon==2)&(con.task=='perimeter')&(con.region=='historical_only')]
    report='\n'.join(['V65A geometry audit, development only. No neural training.',
        'Uncompressed past depth. Oracle uses future pose for diagnosis only.',
        'Training-selected signed offset (cm): '+str(cm),'Training anchor Dice by offset (cm):',
        table.round(4).to_string(),'Development anchors, equal episode means:',
        an.groupby('episode').mean(numeric_only=True).mean().drop('anchor').round(4).to_string(),
        '2s historical-only (fixed support proxy):',s.loc[(2.,'historical_only')].round(4).to_string(),
        '2s full grid:',s.loc[(2.,'full')].round(4).to_string(),
        '2s historical-only perimeter Dice differences:',focus.round(4).to_string(index=False),
        'Positive offset points away from observing rover. Paint includes simulator markings.',
        'The offset is a local-normal hypothesis. A failed offset does not rule out semantic mismatch.',
        'Saved '+str(out)])
    (out/'READ_ME.txt').write_text(report,encoding='utf8')
    print(report)
if __name__=='__main__':main()
