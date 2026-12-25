"""V35A. Episode-cross-fitted validation diagnostic on frozen V31B.
One-second primary: guarded vs guarded_conf at 15% proposed pruning.
No test episodes. Recorded turn used for reporting only."""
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

def build_maps(data,read,anchors,poses,cam):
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
        result[j]=[project_bev(*cloud,p,cam) for p in poses[j,1:]]
    return result

def dense_maps(ds,batch):
    maps=np.zeros((len(batch[0]),2,4,180*320),np.uint8)
    for b,(e,i) in enumerate(zip(batch[0].tolist(),batch[1].tolist())):
        d=ds.episodes[e]
        for k,(ids,values) in enumerate(d['bev'][d['lookup'][i]]):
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
    print('V35A | validation only | V31B',args.experiment,flush=True)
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
    if args.limit==1: ap.error('Use at least 2 episodes for cross-fitting')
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
    out=Path('v35a_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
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
        d['bev']=build_maps(data,read,past[keep,-1],poses[keep],cam)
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
            maps=torch.from_numpy(dense_maps(val,batch)).to(device).float()/255
            logits=net(z,moved,maps,'persistent')[:,0].cpu().numpy()
            if not np.isfinite(logits).all(): raise ValueError('Invalid logits')
            hist=maps.cpu().numpy()
            raw=z[:,0].cpu().numpy()
            for b,(e,i) in enumerate(zip(batch[0].tolist(),batch[1].tolist())):
                d=val.episodes[e]
                for k,h in enumerate((.5,1.)):
                    j=d['future'][i,k+1]
                    ref=d[f'ref{j}']
                    if not len(ref): continue
                    key=(d['name'],i,h)
                    prev=old.loc[key]
                    if int(prev.frame)!=j or key in seen: raise ValueError('Window mismatch')
                    seen.add(key)
                    t=b*2+k
                    mask=logits[t]>0
                    stats=score(mask,ref,cKDTree(ref))
                    errors.append(max(abs(stats[f'f1_{q}']-prev[f'f1_{q}']) for q in (12,24)))
                    turn='sharp' if d['turn_deg'][i,k+1]>=15 else 'other'
                    rows.append(record(key,turn,logits[t],raw[t],hist[t],ref))
            if step%40==0 or step==len(loader): print('Frozen inference',step,'/',len(loader),flush=True)
    if seen!=set(old.index): raise ValueError('Incomplete V31B match')
    print('Maximum F1 drift',max(errors))
    if max(errors)>1e-4: raise ValueError('Check checkpoint and matching windows')
    analyze(rows,out)

from scipy.ndimage import uniform_filter,maximum_filter,distance_transform_edt
from scipy.special import expit
from scipy.stats import rankdata

def xy(ids):
    return np.column_stack((ids%320,ids//320))
def record(key,turn,z,raw,maps,ref):
    ids=np.flatnonzero(z>0)
    x,y=xy(ids).T
    p=expit(z)
    a=x/320.; b=y/180.
    feats=[a,b,a*a,b*b,a*b,np.abs(a-.5),p[y,x],z[y,x],expit(raw[y,x]),(z-raw)[y,x]]
    for size in (5,15):
        feats.extend([uniform_filter(p,size)[y,x],uniform_filter((z>0).astype('f'),size)[y,x],
                      maximum_filter(p,size)[y,x]-p[y,x]])
        for m in maps: feats.append(maximum_filter(m,size)[y,x])
    for m in maps[:2]:
        dist=distance_transform_edt(m==0)[y,x] if m.any() else np.full(len(ids),40.)
        feats.extend([np.minimum(dist,40),np.exp(-dist/4),np.exp(-dist/4)*p[y,x]])
    X=np.column_stack(feats).astype('f')
    if not np.isfinite(X).all(): raise ValueError('Invalid features')
    bad=cKDTree(ref).query((xy(ids)+.5)*6)[0]>24
    return key,turn,ids,X,bad,ref

def fit(train,rng):
    # Classify error risk by L2-regularized logistic regression.
    from scipy.optimize import minimize
    pairs=[]
    for _,_,ids,x,y,_ in train:
        if len(ids):
            idx=rng.choice(len(ids),min(192,len(ids)),replace=False)
            pairs.append((x[idx],y[idx]))
    if not pairs: raise ValueError('No training predictions')
    x,y=[np.concatenate(a).astype(float) for a in zip(*pairs)]
    mean=x.mean(0); sd=x.std(0).clip(.0001)
    x=np.column_stack(((x-mean)/sd,np.ones(len(x))))
    def objective(w):
        z=x@w
        reg=w.copy();reg[-1]=0
        return (np.logaddexp(0,z)-y*z).mean()+.0005*(reg@reg),x.T@(expit(z)-y)/len(y)+.001*reg
    opt=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':200})
    if not opt.success: raise RuntimeError(opt.message)
    return mean,sd,opt.x

def keep(ids,risk,guard):
    ok=np.ones(len(ids),bool)
    n=int(.15*len(ids))
    if n:
        rm=np.argsort(-risk,kind='stable')[:n]
        ok[rm]=False
        if guard:
            dist=cKDTree(xy(ids[ok])).query(xy(ids[rm]))[0]
            ok[rm[dist>2]]=True
    return ok

def analyze(rows,out):
    rng=np.random.default_rng(35)
    episodes=np.unique([r[0][0] for r in rows])
    if len(episodes)<2: raise ValueError('Need >=2 eligible episodes')
    rng.shuffle(episodes)
    folds=np.array_split(episodes,min(5,len(episodes)))
    results=[]; auc=[]
    for h in (.5,1.):
        sub=[r for r in rows if r[0][2]==h]
        for fold,group in enumerate(folds):
            test=set(group)
            print('Horizon',h,'fold',fold+1,'/',len(folds),flush=True)
            mu,sd,w=fit([r for r in sub if r[0][0] not in test],rng)
            for (ep,i,_),turn,ids,x,bad,ref in sub:
                if ep not in test: continue
                meta=dict(episode=ep,window=i,horizon_s=h,turn=turn,fold=fold)
                raw=-x[:,7]
                risk=((x-mu)/sd)@w[:-1]+w[-1]
                choices={'v31b':np.ones(len(ids),bool),'threshold60':x[:,6]>=.6,'threshold70':x[:,6]>=.7}
                for label,r in [('conf',raw),('probe',risk)]:
                    choices[label]=keep(ids,r,False)
                    choices['guarded_conf' if label=='conf' else 'guarded']=keep(ids,r,True)
                    n=int(bad.sum())
                    if 0<n<len(ids):
                        u=rankdata(r)[bad].sum()-n*(n+1)/2
                        auc.append(dict(**meta,model=label,auc=u/(n*(len(ids)-n))))
                tree=cKDTree(ref)
                for label,ok in choices.items():
                    mask=np.zeros((180,320),bool)
                    mask.flat[ids[ok]]=True
                    results.append(dict(**meta,model=label,removed=int((~ok).sum()),
                        removed_fp=int(bad[~ok].sum()),**score(mask,ref,tree)))
    df=pd.DataFrame(results)
    df.to_csv(out/'windows.csv',index=False)
    if auc:
        a=pd.DataFrame(auc)
        a.to_csv(out/'auc_windows.csv',index=False)
        print('Within-window false-positive AUROC | mixed windows only, episode averaged')
        print(a.groupby(['horizon_s','model','episode']).auc.mean().groupby(level=[0,1]).mean())
    keys=['turn','horizon_s','model']
    ep=pd.concat([df,df.assign(turn='all')]).drop(columns=['window','fold']).groupby(keys+['episode']).mean(numeric_only=True)
    ep.to_csv(out/'episodes.csv')
    tab=ep.groupby(level=keys).mean()
    tab.to_csv(out/'means.csv')
    print(tab.loc['all'].round(5).to_string())
    summary=[]
    for (turn,h),g in ep.groupby(level=['turn','horizon_s']):
        for model,ref in [('guarded','guarded_conf'),('guarded','v31b'),('probe','conf'),('probe','v31b'),('threshold60','v31b'),('threshold70','v31b')]:
            d=g.xs(model,level='model')-g.xs(ref,level='model')
            v=d.f1_24.to_numpy()
            lo,hi=np.quantile(rng.choice(v,(5000,len(v))).mean(1),[.025,.975])
            summary.append(dict(turn=turn,horizon=h,model=model,reference=ref,episodes=len(v),wins=int((v>0).sum()),
                gain=v.mean(),low=lo,high=hi,strict_gain=d.f1_12.mean(),coverage_change=d.coverage_24.mean(),
                chamfer_reduction=-d.chamfer.mean(),gap95_reduction=-d.gap95.mean()))
    pairs=pd.DataFrame(summary)
    pairs.to_csv(out/'paired.csv',index=False)
    print('Development only | descriptive episode intervals, fixed fold predictions | primary guarded vs guarded_conf at 1 s')
    print(pairs.query("turn=='all' or (turn=='sharp' and model=='guarded')").round(6).to_string(index=False))
    print('Output',out.resolve())

def self_test():
    from tempfile import TemporaryDirectory
    assert keep(np.arange(10)*10,np.arange(10),True).all()
    rows=[]
    for i in range(4):
        z=np.full((180,320),-2.,dtype='f')
        z[55,30:90]=2
        z[95,40:55]=.6
        ref=(xy(np.flatnonzero(z>1))+.5)*6
        for h in (.5,1.):
            rows.append(record((str(i),0,h),'other',z,z,np.zeros((4,180,320),'f'),ref))
    with TemporaryDirectory() as d: analyze(rows,Path(d))
    print('Synthetic test passed')
if __name__=='__main__': main()
