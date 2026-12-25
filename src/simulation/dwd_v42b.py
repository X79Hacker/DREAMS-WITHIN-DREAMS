"""V42B multi-horizon V24 fine-tuning. Cached V28-compatible anchors.
Logged commands and their intervals assumed known. Static flat road.
Recorded future pose is diagnostic only. Training split only for updates. No external data."""
from functools import lru_cache
import torch
H=(.5,1.,2.,3.,5.)
from pathlib import Path
import argparse,json
from datetime import datetime
import numpy as np
import pandas as pd

from scipy.spatial import cKDTree

def config(path):
    return json.loads((path/'config.json').read_text())

def lift(p,c,limit):
    w,h,fx,fy,cx,cy,f,l,m,plane=c
    x,y=p[p[:,1]>cy].T
    z=fy*(m-plane)/(y-cy)
    ok=(z>.05)&(z<=limit)
    return complex(f,l)+z[ok]*(1-1j*(x[ok]-cx)/fx)

def render(local,c,move,angle):
    w,h,fx,fy,cx,cy,f,l,m,plane=c
    v=(local-move)*np.exp(-1j*angle)-complex(f,l)
    v=v[v.real>.05]
    u=(cx-fx*v.imag/v.real)*320/w
    y=(cy+fy*(m-plane)/v.real)*180/h
    ok=(u>=0)&(y>=0)&(u<320)&(y<180)
    mask=np.zeros((180,320),bool)
    mask[y[ok].astype(int),u[ok].astype(int)]=1
    return mask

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


import copy,os

def fit(net,examples,args,out):
    torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=copy.deepcopy(net).to(device).train().requires_grad_(True)
    if args.evaluate:
        ck=torch.load(args.evaluate/'last.pt',map_location='cpu',weights_only=True)
        if ck['run']!=str(args.run.resolve()): raise ValueError('Different V28 run')
        model.load_state_dict(ck['odometry'])
        return model.cpu().eval()
    if not examples: raise ValueError('No training data')
    print('Fine-tuning',len(examples),'anchor-horizon pairs on',device,flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.0001)
    # Position and angular residual scales grow with horizon.
    scales=torch.tensor([[.008,.02],[.015,.03],[.04,.05],[.08,.09],[.18,.16]],device=device)
    counts=np.bincount([h for h,_ in examples],minlength=len(H))
    weights=torch.tensor(len(examples)/len(H)/np.maximum(counts,1),dtype=torch.float32,device=device)
    history=[]
    for epoch in range(1,args.epochs+1):
        order=rng.permutation(len(examples))
        total=0.
        for start in range(0,len(order),args.batch_size):
            ids=order[start:start+args.batch_size]
            h,items=zip(*(examples[i] for i in ids))
            h=torch.tensor(h,device=device)
            past,plan,idx,target=motion.batch(items,device)
            opt.zero_grad(set_to_none=True)
            err=(model(past,plan,idx,'odometry')-target)[:,0]
            xy=err[:,:2]/scales[h,:1]
            yaw=torch.atan2(err[:,2].sin(),err[:,2].cos())/scales[h,1]
            loss=(weights[h]*((1+xy.square().sum(1)).sqrt()+(1+yaw.square()).sqrt()-2)).mean()
            if not torch.isfinite(loss): raise ValueError('Nonfinite motion loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total+=loss.item()*len(ids)
        history.append(dict(epoch=epoch,loss=total/len(order)))
        print('Epoch',epoch,'/',args.epochs,history[-1],flush=True)
        torch.save(dict(odometry=model.state_dict(),epoch=epoch,run=str(args.run.resolve())),out/'pending.pt')
        os.replace(out/'pending.pt',out/'last.pt')
        pd.DataFrame(history).to_csv(out/'training.csv',index=False)
    return model.cpu().eval()

def episode(row,read,meta,source,args,net,rows,log,examples,candidate):
    d=audit.session(row.episode,read,row.telemetry_sha256)
    root=source/row.telemetry_sha256
    with np.load(root/'data.npz',allow_pickle=False) as a:
        if not bool(a['enabled']): raise ValueError('Disabled geometry '+row.episode)
        past,future=a['past'],a['future']
    c=warp.camera(read)
    if tuple(c[:2])!=(1920,1080) or c[-2]<=c[-1]: raise ValueError('Invalid HD camera')
    times=d.sim_time_s.to_numpy(float)
    names=d.image.astype(str).tolist()
    curves=audit.curves_for(read,set(names))
    pos,theta=warp.v16.v11.estimated_trajectory(d,meta['calibration_forward'],meta['calibration_turn'])
    yaw=np.deg2rad(d.gt_yaw_deg.to_numpy(float))
    truth=d.gt_x_m.to_numpy(float)+1j*d.gt_y_m.to_numpy(float)
    if args.history=='sim':
        body=d.gt_x_m.to_numpy(float)+1j*d.gt_y_m.to_numpy(float)
        heading=yaw
    else:
        body,heading=pos,theta
    if not all(np.isfinite(x).all() for x in [times,body,heading,pos,theta,yaw]) or np.any(np.diff(times)<0):
        raise ValueError('Bad telemetry '+row.episode)
    eligible=[]
    for i,tail in enumerate(past):
        a=tail[-1]
        wanted=times[a]-np.array([3.8,2.8,1.8,1.2])
        if wanted[0]<times[0]-1e-6: continue
        ids=np.array([audit.V.nearest_index(times,q) for q in wanted])
        if np.max(np.abs(times[ids]-wanted))>.15 or np.any(np.diff(times[np.r_[ids,tail]])<=0): continue
        eligible.append((int(a),i))
    @lru_cache(maxsize=100)
    def points(j):
        return audit.points(np.asarray(audit.draw(curves.get(names[j],[]),1920))>0)
    counts={h:dict(episode=row.episode,split=row.split,horizon_s=h,cached=len(past),
             history_ok=len(eligible),too_short=0,timing=0,empty_ref=0,usable=0,common=0) for h in H}
    memory=Map(args.cell_mm/1000)
    n=0
    for a,i in sorted(eligible):
        pairs=[]
        for h in H:
            stat=counts[h]
            target=times[a]+h
            if target>times[-1]+1e-6:
                stat['too_short']+=1
                continue
            j=int(audit.V.nearest_index(times,target))
            if j<=a or abs(times[j]-target)>args.tolerance+1e-8:
                stat['timing']+=1
                continue
            if not len(points(j)):
                stat['empty_ref']+=1
                continue
            stat['usable']+=1
            pairs.append((h,j))
        common=len(pairs)==len(H)
        if common:
            for h in H: counts[h]['common']+=1
        if not pairs: continue
        if row.split=='train':
            if not args.evaluate:
                ex,_=motion.examples(d,[a],[np.array([j for _,j in pairs])])
                past_x,cmd_x,idx_x,y_x=ex[0]
                for k,(h,j) in enumerate(pairs):
                    examples.append((H.index(h),(past_x,cmd_x[:j-a],idx_x[k:k+1],y_x[k:k+1])))
            continue
        while n<=a:
            latest=memory.add(body[n]+np.exp(1j*heading[n])*lift(points(n),c,args.radius),times[n])
            n+=1
        cur=(latest-body[a])*np.exp(-1j*heading[a])
        cur=cur[abs(cur)<=args.radius]
        rel=memory.read(body[a],heading[a],times[a],args.radius)[0]
        js=np.array([j for _,j in pairs])
        ex,_=motion.examples(d,[a],[js])
        p,cmd,idx,_=motion.batch(ex,'cpu')
        with torch.no_grad():
            pred=net(p,cmd,idx,'odometry')[0].numpy()
            new=candidate(p,cmd,idx,'odometry')[0].numpy()
        if not np.isfinite(new).all() or not np.isfinite(pred).all(): raise ValueError('Invalid motion forecast')
        for (h,j),(x,y,angle),(nx,ny,na) in zip(pairs,pred,new):
            actual=(truth[j]-truth[a])*np.exp(-1j*yaw[a])
            da=yaw[j]-yaw[a]
            ref=points(j)
            tree=cKDTree(ref)
            for mode,move,ang in [('v42b',complex(nx,ny),na),
                                  ('v24',complex(x,y),angle),('oracle',actual,da)]:
                for kind,z in [('current',cur),('memory',rel)]:
                    mask=render(z,c,move,ang)
                    rows.append(dict(episode=row.episode,window=i,anchor=a,target=j,horizon_s=h,
                        actual_s=times[j]-times[a],common=common,method=mode+'_'+kind,
                        xy_cm=100*abs(move-actual),yaw_deg=abs(np.angle(np.exp(1j*(ang-da)),deg=True)),
                        **score(mask,ref,tree)))
    log.extend(counts.values())

def report(rows,log,out):
    counts=pd.DataFrame(log)
    counts['active_episodes']=(counts.usable>0).astype(int)
    totals=counts.groupby(['split','horizon_s']).sum(numeric_only=True)
    totals.to_csv(out/'counts.csv')
    print(totals.to_string())
    df=pd.DataFrame(rows)
    if df.empty: raise ValueError('No usable validation frames')
    df.to_csv(out/'windows.csv',index=False)
    rng=np.random.default_rng(42)
    results=[]
    for cohort,q in [('available',df),('same_anchors',df[df.common])]:
        if q.empty:
            print('No anchors valid at every horizon')
            continue
        ep=q.groupby(['horizon_s','method','episode']).mean(numeric_only=True)
        ep.to_csv(out/(cohort+'_episodes.csv'))
        means=ep.groupby(level=[0,1]).mean()
        means.to_csv(out/(cohort+'_means.csv'))
        print(cohort,'| geometry only | oracle uses future pose')
        print(means[['actual_s','xy_cm','yaw_deg','empty','coverage_24','f1_24','f1_12','chamfer']].round(5).to_string())
        for h,g in ep.groupby(level=0):
            for m,b in [('v24_memory','v24_current'),('oracle_memory','v24_memory'),
                        ('oracle_memory','oracle_current'),('v42b_memory','v24_memory'),('v42b_current','v24_current'),('v42b_memory','v42b_current')]:
                delta=g.xs(m,level=1)-g.xs(b,level=1)
                x=delta.f1_24.to_numpy()
                lo,hi=np.quantile(rng.choice(x,(3000,len(x))).mean(1),[.025,.975]) if len(x)>1 else (np.nan,np.nan)
                results.append(dict(cohort=cohort,horizon=h,model=m,reference=b,episodes=len(x),
                    wins=int((x>0).sum()),gain=x.mean(),strict_gain=delta.f1_12.mean(),cm_reduction=-delta.xy_cm.mean(),deg_reduction=-delta.yaw_deg.mean(),low=lo,high=hi,coverage_gain=delta.coverage_24.mean(),
                    chamfer_reduction=-delta.chamfer.mean()))
    paired=pd.DataFrame(results)
    paired.to_csv(out/'paired.csv',index=False)
    print('Primary: 2 s v42b_memory vs v24_memory, available anchors. Descriptive episode intervals.')
    print(paired[paired.cohort=='available'].round(5).to_string(index=False))
    print('Saved',out.resolve())

def main():
    global audit,warp,motion
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v19c-run',type=Path,default=Path('v19c_20261215_004034_473452'))
    ap.add_argument('--run',type=Path,default=Path('v28_memory_20261215_164919_345468'))
    ap.add_argument('--history',choices=['sim','commands'],default='sim')
    ap.add_argument('--cell-mm',type=float,default=5.)
    ap.add_argument('--radius',type=float,default=6.)
    ap.add_argument('--tolerance',type=float,default=.1)
    ap.add_argument('--limit',type=int,default=0,help='Smoke test episodes per split')
    ap.add_argument('--epochs',type=int,default=8)
    ap.add_argument('--batch-size',type=int,default=64)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--lr',type=float,default=.00015)
    ap.add_argument('--evaluate',type=Path,help='Evaluate saved V42B run without training')
    args=ap.parse_args()
    if min(args.epochs,args.batch_size)<1 or not 0<args.lr<1: ap.error('Invalid training settings')
    if not (0<args.cell_mm<=100 and 1<=args.radius<=100 and 0<args.tolerance<=.2 and args.limit>=0): ap.error('Invalid parameters')
    import dwd_v19a as audit
    import dwd_v17_future_warp as warp
    import dwd_v22c as motion
    torch.set_num_threads(2)
    state=torch.load(args.run/'last.pt',map_location='cpu',weights_only=True)
    ck=torch.load(Path(state['v24_run'])/'best.pt',map_location='cpu',weights_only=True)
    if Path(config(Path(ck['v21_run']))['v19c_run']).resolve()!=args.v19c_run.resolve(): raise ValueError('Check --v19c-run')
    net=motion.Motion(ck['odometry']['cal'].numpy())
    net.load_state_dict(ck['odometry'])
    net.eval()
    v17=Path(config(args.v19c_run)['source_run'])
    c=config(Path(config(v17)['v16_run']))
    raw=(Path(c['v14'])/'run_metadata.json').read_bytes()
    meta=json.loads(raw)
    ctrl=(Path(c['v15_run'])/'control.pt').read_bytes()
    if warp.digest(ctrl)!=c['control_sha256']: raise ValueError('Changed control checkpoint')
    source=Path(c['cache'])/warp.digest(ctrl+raw+b'v16a')[:16]
    split=pd.read_csv(v17/'episode_split.csv')
    if split.telemetry_sha256.duplicated().any(): raise ValueError('Duplicate signatures')
    if set(split.split)!={'train','validation'}: raise ValueError('Invalid split')
    if args.limit: split=split.groupby('split').head(args.limit)
    readers=dict(audit.V.discover([Path(r) for r in meta['training_roots']]))
    out=Path('v42b_motion_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    print('V42B | frozen V24 vs multi-horizon motion',out.resolve(),flush=True)
    rows=[]; log=[]; examples=[]
    for role in ('train','validation'):
        subset=split[split.split==role]
        candidate=fit(net,examples,args,out) if role=='validation' else None
        for i,r in enumerate(subset.itertuples(index=False),1):
            print(i,'/',len(subset),role,Path(r.episode).name,flush=True)
            episode(r,readers[r.episode],meta,source,args,net,rows,log,examples,candidate)
            pd.DataFrame(log).to_csv(out/'manifest.csv',index=False)
    report(rows,log,out)

if __name__=='__main__': main()
