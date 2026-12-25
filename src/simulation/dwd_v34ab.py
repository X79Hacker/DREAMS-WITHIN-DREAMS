"""V34A+B. Frozen V31B validation diagnostic. No training.
Only v31b is a forecast. Other arms use privileged future information.
Current/history/unmatched refer to overlap with a 6 m map projected with
recorded pose onto the 320x180 grid, not visibility or physical novelty.
complete: add reference points unmatched at 24 HD px to the BEV branch,
using predicted motion for projection. pose_only: change projection of the
BEV branch alone. pose_complete: both interventions. Other features fixed.
fill_missed24 and remove_fp24 edit output masks directly for diagnostics.
No oracle is a guaranteed upper bound. Logged command plan, flat static road.
"""
from pathlib import Path
import argparse,json
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
def lift(p,c,limit):
    w,h,fx,fy,cx,cy,f,l,m,plane=c
    x,y=p[p[:,1]>cy].T
    z=fy*(m-plane)/(y-cy)
    ok=(z>.05)&(z<=limit)
    return complex(f,l)+z[ok]*(1-1j*(x[ok]-cx)/fx)

class Map:
    def __init__(self,cell):
        self.cell=cell
        self.cells={}

    def add(self,world,t):
        # One centroid vote per occupied cell per observation.
        if not len(world): return np.empty(0,complex)
        keys,index=np.unique(np.floor(np.c_[world.real,world.imag]/self.cell).astype(np.int64),
                             axis=0,return_inverse=True)
        index=index.ravel()
        centers=(np.bincount(index,world.real)+1j*np.bincount(index,world.imag))/np.bincount(index)
        for key,z in zip(map(tuple,keys),centers):
            _,n,_=self.cells.get(key,(0,0,0))
            self.cells[key]=(z,n+1,t)
        return centers

    def read(self,pos,yaw,t,radius):
        if not self.cells: return np.array([],complex),np.array([],int),np.array([],float)
        z,n,last=map(np.asarray,zip(*self.cells.values()))
        rel=(z-pos)*np.exp(-1j*yaw)
        ok=np.abs(rel)<=radius
        return rel[ok],n[ok],t-last[ok]

def score(mask,ref,tree):
    pts=(np.argwhere(mask)[:,::-1]+.5)*6
    a=tree.query(pts)[0] if len(pts) else np.array([np.hypot(1920,1080)])
    b=cKDTree(pts).query(ref)[0] if len(pts) else a
    r=dict(empty=int(not len(pts)),cells=len(pts),chamfer=(a.mean()+b.mean())/2,gap95=np.quantile(b,.95))
    for t in (12,24):
        pr=(a<=t).mean()
        rec=(b<=t).mean()
        r.update({f'f1_{t}':2*pr*rec/max(pr+rec,1e-12),f'coverage_{t}':rec,f'precision_{t}':pr})
    return r

# The default branch never reads future geometry. Only the named oracle arms
# and scoring labels below use recorded future poses / future references.
ARMS=('v31b','complete','pose_only','pose_complete')
CATS=('current','history_only','unmatched')
def hd(ids):
    x=np.asarray(ids,dtype=np.int64)
    return (np.column_stack((x%320,x//320))+.5)*6

def distance(points,query):
    if not len(points): return np.full(len(query),np.inf)
    return cKDTree(points).query(query)[0]

def classify(ref,actual):
    ids,values=actual
    p=hd(ids)
    d0=distance(p[values[0]>0],ref)
    d1=distance(p,ref)
    return np.array([np.where(d0<=t,0,np.where(d1<=t,1,2)) for t in (12,24)],dtype=np.uint8)

def extend_map(base,points,pose,c):
    # Keep existing features unchanged. Added points are fresh map observations
    # with one vote, never marked as belonging to the current camera.
    if not len(points): return base
    ids,values=base
    extra,_=project_bev(points,np.ones(len(points)),np.ones(len(points)),pose,c)
    extra=np.setdiff1d(extra,ids,assume_unique=True)
    if not len(extra): return base
    votes=np.repeat(np.array([[0],[255],[32],[255]],np.uint8),len(extra),axis=1)
    return np.r_[ids,extra],np.concatenate((values,votes),axis=1)

def interventions(cloud,pred,actual,c,ref):
    normal=project_bev(*cloud,pred,c)
    true_pose=project_bev(*cloud,actual,c)
    cat=classify(ref,true_pose)
    # Backproject only points unmatched at 24 px, into anchor coordinates.
    # Same 6 m limits as the V31B lift and map lookup.
    p=lift(np.asarray(ref[cat[1]==2],float),c,6.)
    p=complex(*actual[:2])+np.exp(1j*actual[2])*p
    p=p[np.abs(p)<=6.]
    added=extend_map(normal,p,pred,c)
    both=extend_map(true_pose,p,actual,c)
    return dict(v31b=normal,complete=added,pose_only=true_pose,pose_complete=both,
                categories=cat,lifted=len(p),added=len(added[0])-len(normal[0]))

def breakdown(mask,ref,info):
    points=hd(np.flatnonzero(mask))
    dp=distance(ref,points)
    dr=distance(points,ref)
    stats=[]
    for k,t in enumerate((12,24)):
        cats=info['categories'][k]
        missing=dr>t
        rec=dict(tol_px=t,total_miss_pp=100*missing.mean(),predicted_cells=len(dp),
                 fp_cells=int((dp>t).sum()),far_fp_cells=int((dp>96).sum()),
                 ref_points=len(ref),added_cells24=info['added'],lifted_points24=info['lifted'])
        for j,name in enumerate(CATS):
            rec[name+'_pct']=100*(cats==j).mean()
            rec[name+'_miss_pp']=100*((cats==j)&missing).mean()
        stats.append(rec)
    # Post-hoc counterfactuals, NEVER inputs to the trained model.
    fill=mask.copy()
    pts=ref[(info['categories'][1]==2)&(dr>24)]
    ij=np.floor(pts/6).astype(int)
    fill[ij[:,1],ij[:,0]]=True
    trim=mask.copy()
    trim.flat[np.flatnonzero(mask)[dp>24]]=False
    return stats,{'fill_missed24':fill,'remove_fp24':trim}



def project_bev(rel,count,age,pose,c):
    w,h,fx,fy,cx,cy,f,l,m,plane=c
    dx,dy,ang=pose
    v=(rel-complex(dx,dy))*np.exp(-1j*ang)-complex(f,l)
    z=np.maximum(v.real,.05)
    x=(cx-fx*v.imag/z)*320/w
    y=(cy+fy*(m-plane)/z)*180/h
    ok=(v.real>.05)&(x>=0)&(x<320)&(y>=0)&(y<180)
    idx=y[ok].astype(int)*320+x[ok].astype(int)
    # current, accumulated occupancy, observation support, recency
    features=np.zeros((4,180*320),np.uint8)
    features[1,idx]=255
    features[0,idx[age[ok]<=1e-7]]=255
    np.maximum.at(features[2],idx,np.rint(255*np.minimum(count[ok]/8.,1)).astype(np.uint8))
    np.maximum.at(features[3],idx,np.rint(255*np.exp(-age[ok]/2.)).astype(np.uint8))
    ids=np.flatnonzero(features[1]).astype(np.uint16)
    return ids,features[:,ids]

def build_maps(data,read,anchors,poses,cam,frames,d):
    t=data.sim_time_s.to_numpy(float)
    body=data.gt_x_m.to_numpy(float)+1j*data.gt_y_m.to_numpy(float)
    yaw=np.deg2rad(data.gt_yaw_deg.to_numpy(float))
    if np.any(np.diff(t)<0) or not all(np.isfinite(x).all() for x in (t,body,yaw)):
        raise ValueError('Check timestamps and pose data')
    names=data.image.astype(str).tolist()
    curves=audit.curves_for(read,set(names[:max(anchors)+1]))
    memory=Map(.005)
    result=[None]*len(anchors)
    n=0
    for j in np.argsort(anchors):
        a=int(anchors[j])
        while n<=a:
            paths=curves.get(names[n],[])
            if paths:
                pts=audit.points(np.asarray(audit.draw(paths,1920))>0)
                local=lift(pts,cam,6.)
                memory.add(body[n]+np.exp(1j*yaw[n])*local,t[n])
            n+=1
        cloud=memory.read(body[a],yaw[a],t[a],6.)
        result[j]=[]
        for p,f in zip(poses[j,1:],frames[j,1:]):
            if f<=a: raise ValueError('Nonfuture target')
            offset=(body[f]-body[a])*np.exp(-1j*yaw[a])
            actual=(offset.real,offset.imag,yaw[f]-yaw[a])
            ref=np.asarray(d[f'ref{f}'],float).reshape(-1,2)
            result[j].append(interventions(cloud,p,actual,cam,ref))
    return result

def dense_maps(ds,batch,arm):
    maps=np.zeros((len(batch[0]),2,4,180*320),np.uint8)
    for b,(e,i) in enumerate(zip(batch[0].tolist(),batch[1].tolist())):
        d=ds.episodes[e]
        for k,info in enumerate(d['bev'][d['lookup'][i]]):
            ids,values=info[arm]
            maps[b,k][:,ids]=values
    return maps.reshape(-1,4,180,320)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--experiment',type=Path,default=Path('v31b_20261215_213229_032430'))
    ap.add_argument('--batch-size',type=int,default=2)
    ap.add_argument('--limit',type=int,default=0,help='First N validation episodes for smoke test')
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    if args.self_test: return self_test()
    if args.batch_size<1 or args.limit<0: ap.error('Bad batch size or limit')
    global audit,warp
    import dwd_v19a as audit
    import dwd_v17_future_warp as warp
    from dwd_v28_memory import torch,History,Dual,motion,v19,v21,v22d,DataLoader

    for file in ('last.pt','windows.csv'):
        if not (args.experiment/file).is_file(): raise FileNotFoundError(args.experiment/file)
    ck=torch.load(args.experiment/'last.pt',map_location='cpu',weights_only=True)
    args.run=Path(ck['run'])
    args.head=ck['head']
    old=pd.read_csv(args.experiment/'windows.csv')
    old=old.loc[old.model=='persistent'].copy()
    if old.empty: raise ValueError('No persistent V31B rows in windows.csv')
    old['horizon_s']=old.horizon_s.round(2)
    print('V34A+B | validation only | V31B',args.experiment,flush=True)
    state=torch.load(args.run/'last.pt',map_location='cpu',weights_only=True)
    v24_path=Path(state['v24_run'])/'best.pt'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    v24_state = torch.load(v24_path, map_location='cpu', weights_only=True)
    v21_run, motion_run = Path(v24_state['v21_run']), Path(v24_state['motion_run'])
    cfg21 = motion.config(v21_run)
    v19run = Path(cfg21['v19c_run'])
    cfg19 = motion.config(v19run)
    v17run = Path(cfg19['source_run'])
    cfg17 = motion.config(v17run)
    cfg16 = motion.config(Path(cfg17['v16_run']))
    raw_meta = (Path(cfg16['v14']) / 'run_metadata.json').read_bytes()
    meta = __import__('json').loads(raw_meta)
    control = (Path(cfg16['v15_run']) / 'control.pt').read_bytes()
    if warp.digest(control) != cfg16['control_sha256']:
        raise ValueError('V15 control checkpoint changed')

    split = pd.read_csv(v17run / 'episode_split.csv')
    held_out = set(split.telemetry_sha256.astype(str))
    v19_state = torch.load(v19run / 'last.pt', map_location='cpu', weights_only=True)
    v21_state = torch.load(v21_run / 'last.pt', map_location='cpu', weights_only=True)
    original_motion = torch.load(motion_run / 'last.pt', map_location='cpu', weights_only=True)
    if Path(original_motion['source_run']).resolve() != v19run.resolve():
        raise ValueError('V22C and V24 use different V19C decoder runs')

    baseline = v19.Decoder().to(device).eval()
    baseline.load_state_dict(v19_state['models']['direct320'])
    baseline.requires_grad_(False)
    new_net = motion.Motion(v24_state['odometry']['cal'].cpu().numpy()).to(device).eval()
    new_net.load_state_dict(v24_state['odometry'])

    if set(split.split)!={'train','validation'}: raise ValueError('Unexpected split')
    if split.empty or split.telemetry_sha256.duplicated().any():
        raise ValueError('Invalid development split')
    new_net.requires_grad_(False)
    split=split.loc[split.split=='validation']
    if args.limit:
        split=split.head(args.limit)
        old=old.loc[old.episode.isin(split.episode)]
    old=old[old.horizon_s.isin([.5,1.])].set_index(['episode','window','horizon_s'])
    if not old.index.is_unique or old.empty: raise ValueError('Bad V31B validation index')
    if not np.isfinite(old[['f1_12','f1_24']].to_numpy()).all(): raise ValueError('Invalid saved F1')
    source=Path(cfg16['cache'])/warp.digest(control+raw_meta+b'v16a')[:16]
    features=Path(cfg17['cache'])/cfg17['feature_key']
    cache=Path('dataset_cache/v19c_01')/cfg17['feature_key']
    readers=dict(audit.V.discover([Path(x) for x in meta['training_roots']]))
    out=Path('v34_diagnostic_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Output',out.resolve(),device,flush=True)
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    sets={key:History() for key in ('train','validation')}
    manifest=[]; labels={}
    for n,row in enumerate(split.itertuples(index=False),1):
        print('Preparing',n,'/',len(split),row.split,flush=True)
        ds=sets[row.split]
        read=readers[row.episode]
        old_cache=source/row.telemetry_sha256
        feature_cache=features/row.telemetry_sha256
        start=len(ds.rows)
        ds.add(row, old_cache, feature_cache, cache, read, meta, False)
        with np.load(old_cache/'data.npz', allow_pickle=False) as saved:
            enabled = bool(saved['enabled'])
        d = ds.episodes[-1]
        data = audit.session(row.episode, read, row.telemetry_sha256)
        cam = warp.camera(read) if enabled else None
        trajectory = warp.v16.v11.estimated_trajectory(
            data, meta['calibration_forward'], meta['calibration_turn'])
        past, future = d['past'], d['future']
        if np.any(np.diff(past,axis=1)<0):
            raise ValueError('History out of order')
        examples, intervals = motion.examples(data, past[:, -1], future)
        p, commands, idx, _ = motion.batch(examples, device)
        with torch.no_grad():
            poses = new_net(p, commands, idx, 'odometry').cpu().numpy().astype(float)
        if not np.isfinite(poses).all(): raise ValueError('Bad forecast')


        del ds.rows[start:]
        times=data.sim_time_s.to_numpy(float)
        keep=[]
        older=[]
        for i,tail in enumerate(past):
            anchor=tail[-1]
            wanted=times[anchor]-np.array([3.8,2.8,1.8,1.2])
            if wanted[0]<times[0]-1e-6: continue
            ids=np.array([audit.V.nearest_index(times,q) for q in wanted])
            if np.max(np.abs(times[ids]-wanted))>.15 or np.any(np.diff(times[np.r_[ids,tail]])<=0): continue
            keep.append(i)
            older.append([*ids,anchor])
        manifest.append(dict(episode=row.episode,split=row.split,geometry=enabled,total=len(past),eligible=len(keep)))
        if not keep: continue
        yaw=np.deg2rad(data.gt_yaw_deg.to_numpy(float))
        d['turn_deg']=np.abs(np.angle(np.exp(1j*(yaw[future]-yaw[past[:,-1,None]])),deg=True))
        if not enabled: raise ValueError('Geometry unavailable: '+row.episode)
        d['bev']=build_maps(data,read,past[keep,-1],poses[keep],cam,future[keep],d)
        grid,valid=v22d.grids(poses[keep],cam)
        recent=v22d.project(d['direct320'],past[keep],cam,trajectory,poses[keep])
        early=v22d.project(d['direct320'],np.asarray(older),cam,trajectory,poses[keep])
        if not np.array_equal(early[:,-1],recent[:,-1]): raise ValueError('Anchor mismatch')
        d.update(packed=np.concatenate([early[:,:4],recent],axis=1),
                 forecast_grid=grid,forecast_valid=valid,lookup={i:j for j,i in enumerate(keep)})
        ds.rows.extend((len(ds.episodes)-1,i) for i in keep)
    pd.DataFrame(manifest).to_csv(out/'manifest.csv',index=False)
    val=sets['validation']
    print(len(val),'eligible windows',flush=True)
    if not len(val): raise ValueError('No eligible validation windows')
    import torch.nn as nn
    import torch.nn.functional as F
    train=sets['train']
    head=Dual().to(device)
    head.variant=args.head
    head.load_state_dict(state['heads'][args.head])
    head.eval().requires_grad_(False)

    class Fusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.context=nn.Sequential(nn.Conv2d(25,8,3,padding=1),nn.SiLU())
            self.block=nn.Sequential(nn.Conv2d(18,16,3,padding=1),nn.SiLU(),
                nn.Conv2d(16,16,3,padding=2,dilation=2),nn.SiLU(),
                nn.Conv2d(16,12,3,padding=4,dilation=4),nn.SiLU(),nn.Conv2d(12,1,1))
            nn.init.zeros_(self.block[-1].weight)
            nn.init.zeros_(self.block[-1].bias)

        def forward(self,z,ctx,maps,mode):
            if mode=='control': maps=torch.zeros_like(maps)
            elif mode=='current':
                now=maps[:,:1]
                maps=torch.cat((now,now,now*(32/255),now),1)
            prob=z.sigmoid()
            time=torch.arange(len(z),device=z.device).remainder(2).float().view(-1,1,1,1).expand_as(z)
            moved=F.interpolate(self.context(ctx),size=(180,320),mode='bilinear',align_corners=False)
            cues=torch.cat((z.clamp(-10,10)/10,prob,F.avg_pool2d(prob,7,1,3),time,
                            maps,F.max_pool2d(maps[:,:2],5,1,2),moved),1)
            return z+2.5*self.block(cues).tanh()

    @torch.no_grad()
    def frozen(ds,batch):
        rgb,ctx=v19.shared(batch,device)
        hist,prior,_=batch[-1]['direct320']
        prior=prior.to(device).float()
        seq=batch[-1]['aligned'].to(device).float()
        base=baseline(rgb,ctx,hist.to(device).float(),prior)
        z=head(base,seq,prior,ctx)[:,1:].flatten(0,1)
        moved=ctx.reshape(len(rgb),3,50,45,80)[:,1:,24:49].flatten(0,1)
        return z,moved


    net=Fusion().to(device)
    net.load_state_dict(ck['models']['persistent'])
    net.eval().requires_grad_(False)
    rows=[]; errors=[]; seen=set(); skipped=0
    loader=DataLoader(val,batch_size=args.batch_size,shuffle=False,num_workers=0)
    with torch.inference_mode():
        for step,batch in enumerate(loader,1):
            z,moved=frozen(val,batch)
            masks={}
            for arm in ARMS:
                maps=torch.from_numpy(dense_maps(val,batch,arm)).to(device).float()/255
                output=net(z,moved,maps,'persistent')
                if not torch.isfinite(output).all(): raise ValueError('Nonfinite logits')
                masks[arm]=(output.reshape(-1,2,180,320)>0).cpu().numpy()
            for b,(e,i) in enumerate(zip(batch[0].tolist(),batch[1].tolist())):
                d=val.episodes[e]
                for k,h in enumerate((.5,1.)):
                    j=d['future'][i,k+1]
                    ref=d[f'ref{j}']
                    if not len(ref):
                        skipped+=1
                        continue
                    key=(d['name'],i,h)
                    prev=old.loc[key]
                    if int(prev.frame)!=j or key in seen: raise ValueError('V31B window mismatch')
                    seen.add(key)
                    turn='sharp' if d['turn_deg'][i,k+1]>=15 else 'other'
                    meta_row=dict(episode=d['name'],window=i,frame=int(j),turn=turn,horizon_s=h)
                    info=d['bev'][d['lookup'][i]][k]
                    breakdown_rows,edits=breakdown(masks['v31b'][b,k],ref,info)
                    errors.extend({**meta_row,**q} for q in breakdown_rows)
                    tree=cKDTree(ref)
                    candidates={name:arr[b,k] for name,arr in masks.items()}
                    candidates.update(edits)
                    for name,mask in candidates.items():
                        stats=score(mask,ref,tree)
                        drift=max(abs(stats[f'f1_{t}']-prev[f'f1_{t}']) for t in (12,24)) if name=='v31b' else 0.
                        rows.append(dict(**meta_row,model=name,drift=drift,**stats))
            if step==1 or step%40==0 or step==len(loader): print('Validation',step,'/',len(loader),flush=True)
    if seen!=set(old.index): raise ValueError('Incomplete V31B match')
    print('Skipped empty references',skipped)
    summarize(rows,errors,out)

def summarize(rows,errors,out):
    df=pd.DataFrame(rows)
    df.to_csv(out/'windows.csv',index=False)
    base=df[df.model=='v31b']
    drift=base.drift.max()
    print('Max absolute F1 drift over individual baseline windows',drift)
    if not np.isfinite(drift) or drift>1e-4: raise ValueError('Baseline mismatch. Inspect windows.csv before interpretation.')
    keys=['turn','horizon_s']
    def group(d,extra):
        x=pd.concat([d,d.assign(turn='all')],ignore_index=True)
        idx=keys+extra
        ep=x.drop(columns=['window','frame','drift'],errors='ignore').groupby(idx+['episode']).mean(numeric_only=True)
        means=ep.groupby(level=idx).mean()
        means['episodes']=ep.groupby(level=idx).size()
        means['windows']=x.groupby(idx).size()
        return ep,means
    raw=pd.DataFrame(errors)
    raw.to_csv(out/'error_windows.csv',index=False)
    audit_ep,parts=group(raw,['tol_px'])
    audit_ep.to_csv(out/'error_episodes.csv')
    for name in CATS:
        parts[name+'_share_of_misses_pct']=100*parts[name+'_miss_pp']/parts.total_miss_pp.replace(0,np.nan)
    parts.to_csv(out/'errors.csv')
    print('V34A | V31B baseline | miss_pp per 100 reference points | FP counts per window')
    print(parts.reset_index().query("tol_px==24").round(4).to_string(index=False))
    ep,means=group(df,['model'])
    ep.to_csv(out/'episodes.csv')
    means.to_csv(out/'means.csv')
    print('V34B | validation only | all rows except v31b use privileged future information')
    print(means.loc['all'][['f1_24','f1_12','precision_24','coverage_24','chamfer','gap95']].round(5).to_string())
    rng=np.random.default_rng(34)
    pairs=[]
    for (turn,h),g in ep.groupby(level=keys):
        for model,ref in [('complete','v31b'),('pose_only','v31b'),('pose_complete','pose_only'),
                          ('pose_complete','v31b'),('fill_missed24','v31b'),('remove_fp24','v31b')]:
            delta=g.xs(model,level='model')-g.xs(ref,level='model')
            if delta.isna().any().any(): raise ValueError('Incomplete pairing')
            x=delta.f1_24.to_numpy()
            lo,hi=np.quantile(rng.choice(x,(10000,len(x))).mean(1),[.025,.975]) if len(x)>1 else (np.nan,np.nan)
            pairs.append(dict(turn=turn,horizon_s=h,model=model,reference=ref,episodes=len(x),
                wins=int((x>0).sum()),ties=int((x==0).sum()),f1_gain=x.mean(),low=lo,high=hi,
                strict_gain=delta.f1_12.mean(),precision_gain=delta.precision_24.mean(),coverage_gain=delta.coverage_24.mean(),
                chamfer_reduction=-delta.chamfer.mean(),gap95_reduction=-delta.gap95.mean()))
    pairs=pd.DataFrame(pairs)
    pairs.to_csv(out/'paired.csv',index=False)
    print('Primary diagnostic: complete vs v31b at 1 s | positive favors oracle | descriptive episode bootstrap')
    print(pairs.query("turn=='all' or (turn=='sharp' and horizon_s==1)").round(6).to_string(index=False))
    print('Output',out.resolve())


def self_test():
    cam=(1920,1080,900.,900.,960.,540.,0.,0.,.204,.004)
    ref=np.array([[303.,903.],[963.,903.],[1503.,903.]])
    cloud=(lift(ref[:2],cam,6.),np.array([1,2]),np.array([0.,1.]))
    pose=(0.,0.,0.)
    data=interventions(cloud,pose,pose,cam,ref)
    assert data['categories'].tolist()==[[0,1,2],[0,1,2]]
    assert data['added']==1 and len(data['v31b'][0])==2
    assert np.array_equal(data['complete'][0],data['pose_complete'][0])
    mask=np.zeros((180,320),bool)
    mask.flat[data['v31b'][0]]=True
    mask[0,0]=True
    stats,edits=breakdown(mask,ref,data)
    assert stats[1]['fp_cells']==1 and np.isclose(stats[1]['unmatched_miss_pp'],100/3)
    assert edits['fill_missed24'].sum()==4 and edits['remove_fp24'].sum()==2
    blank=(np.array([],complex),np.array([],int),np.array([],float))
    moved=interventions(blank,pose,(.1,.02,.1),cam,ref)
    assert np.allclose(hd(moved['pose_complete'][0]),ref)
    assert not np.array_equal(moved['complete'][0],moved['pose_complete'][0])
    assert np.all(moved['categories']==2)
    print('Synthetic projection, category, pose and output-edit checks passed.')

if __name__=='__main__': main()
