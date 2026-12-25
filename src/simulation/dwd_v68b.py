"""V68B: causal recurrent residual motion, fixed V67D geometry. Requires existing project modules."""
import argparse,json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence,pack_padded_sequence
from scipy.ndimage import maximum_filter
GAP=.12; BIN=.025; STEP=.0125

class Motion(nn.Module):
    def __init__(self):
        super().__init__();self.gru=nn.GRU(8,32,batch_first=True);self.head=nn.Linear(32,3)
    def forward(self,x,lengths):
        _,h=self.gru(pack_padded_sequence(x,lengths.cpu(),batch_first=True,enforce_sorted=False));return self.head(h[-1])

def sequence(a,t,pos,yaw,cmd,i,j,cal):
    # Past observed increments only; future rows contain calibrated increments and planned controls.
    rows=[]
    for k in range(max(0,int(np.searchsorted(t,t[i]-3.8))),j):
        dt=float(t[k+1]-t[k]);m,r,_=a.v.plan(cmd[k:k+1],np.array([dt]),cal,dt)
        if k<i:
            d=(pos[k+1]-pos[k])*np.exp(-1j*yaw[k]);theta=a.wrap(yaw[k+1]-yaw[k]);flag=1.
        else:d=m;theta=r;flag=0.
        rows.append([dt,*cmd[k],d.real,d.imag,theta,flag,float(t[k]-t[i])])
    x=np.asarray(rows,np.float32)
    if x.ndim!=2 or x.shape[1]!=8 or not np.isfinite(x).all():raise ValueError('Bad motion sequence')
    return x

def batch(xs,mu,sd):
    ts=[torch.tensor(np.clip((x-mu)/sd,-8,8),dtype=torch.float32) for x in xs];return pad_sequence(ts,batch_first=True),torch.tensor([len(x) for x in ts])

def infer(net,mu,sd,x):
    with torch.no_grad():q=net(*batch([x],mu,sd))[0].numpy()*np.array([.1,.1,.1])
    norm=np.linalg.norm(q[:2]);q[:2]*=min(1.,.5/max(norm,1e-9));q[2]=np.clip(q[2],-.5,.5);return q

def fit(a,train,cal,run,out,smoke):
    torch.manual_seed(6802);torch.set_num_threads(2);rng=np.random.default_rng(6802)
    lineage=pd.read_csv(run/'motion_train_windows.csv');xs=[];ys=[];ids=[]
    if lineage.duplicated(['episode','anchor','target','horizon']).any():raise ValueError('Duplicate training keys')
    for r in train.itertuples(index=False):
        _,t,p,y,u=a.v.telemetry(r)
        for row in lineage[lineage.episode==r.sha256].itertuples(index=False):
            i,j,h=int(row.anchor),int(row.target),float(row.horizon)
            if not 0<=i<j<len(t) or abs(t[j]-t[i]-h)>.111:raise ValueError('Training window drift')
            _,m,theta,_=a.get_input(t,p,y,u,i,j,h,cal);xs.append(sequence(a,t,p,y,u,i,j,cal));ys.append(a.target_pose(p,y,i,j,m,theta)/.1);ids.append(r.sha256)
    allx=np.concatenate(xs);mu=allx.mean(0);sd=np.maximum(allx.std(0),1e-4);ys=torch.tensor(np.stack(ys),dtype=torch.float32)
    _,inv,cnt=np.unique(ids,return_inverse=True,return_counts=True);weights=1/cnt[inv];weights/=weights.mean();weights=torch.tensor(weights,dtype=torch.float32)
    net=Motion();opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01);logs=[]
    for epoch in range(2 if smoke else 60):
        net.train();total=0.
        for ix in np.array_split(rng.permutation(len(xs)),max(1,int(np.ceil(len(xs)/64)))):
            pred=net(*batch([xs[k] for k in ix],mu,sd));loss=(nn.functional.smooth_l1_loss(pred,ys[ix],reduction='none').mean(1)*weights[ix]).mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();total+=loss.item()*len(ix)
        logs.append(dict(epoch=epoch+1,loss=total/len(xs)));print('GRU epoch',epoch+1,'loss',logs[-1]['loss'],flush=True)
    pd.DataFrame(logs).to_csv(out/'train_loss.csv',index=False);torch.save(net.state_dict(),out/'gru.pt');np.savez(out/'normalization.npz',mean=mu,std=sd);return net.eval(),mu,sd

def tests():
    from types import SimpleNamespace
    a=SimpleNamespace(v=SimpleNamespace(plan=lambda u,dt,c,h:(complex(dt.sum(),0),0.,None)),wrap=lambda x:x)
    t=np.arange(20)*.2;p=t.astype(complex);y=t*0;u=np.ones((20,2));x=sequence(a,t,p,y,u,5,12,None);p[6:]+=100;y[6:]+=3
    assert np.array_equal(x,sequence(a,t,p,y,u,5,12,None));net=Motion();q=infer(net,np.zeros(8),np.ones(8),x);assert q.shape==(3,) and np.isfinite(q).all();print('V68B causal sequence and GRU forward tests passed')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path);ap.add_argument('--smoke',action='store_true');ap.add_argument('--self-test',action='store_true');args=ap.parse_args();tests()
    if args.self_test:return
    from dwd_v67d import fuse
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
    out=run/('v68b_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    (out/'protocol.json').write_text(json.dumps(dict(offset_cm=cm,gap_m=GAP,bin_m=BIN,step_m=STEP,smoke=args.smoke,hashes=hashes,primary='gru_consensus vs learned_consensus, 2s historical_only',note='Train-only recurrent residual; fixed epochs; oracle diagnostic only'),indent=2))
    net,mu,sd=fit(a,train,cal,run,out,args.smoke)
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
                seq=sequence(a,t,pos,yaw,cmd,i,j,cal)
                qr=infer(net,mu,sd,seq)
                for name,points in [('corrected',corrected),('consensus',consensus),('fused',fused)]:
                    pred['gru_'+name]=g.raster(points,pos[i]+(move+complex(*qr[:2]))*rot,y0+qr[2])
                actual=a.target_pose(pos,yaw,i,j,move,angle)
                for method,estimate in [('base',np.zeros(3)),('ridge',q),('gru',qr)]:
                    err=actual-estimate
                    pose_rows.append(dict(episode=r.sha256,anchor=i,target=j,horizon=h,method=method,xy_cm=100*np.linalg.norm(err[:2]),yaw_deg=abs(np.rad2deg(a.wrap(err[2])))))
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
    ps=pd.DataFrame(pose_rows).groupby(['episode','horizon','method'])[['xy_cm','yaw_deg']].mean().groupby(['horizon','method']).mean();ps.to_csv(out/'pose_summary.csv');print(ps.round(4).to_string())
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False);ep=b.summarize(df);ep.to_csv(out/'episodes.csv',index=False)
    s=ep.groupby(['horizon','region','method'])[b.METRICS+['fp','pred','truth']].mean();s.to_csv(out/'summary.csv')
    rng=np.random.default_rng(6702); contrasts=[]
    for (h,reg),gg in ep.groupby(['horizon','region']):
        for metric in ('dice','precision','recall','f1_10cm'):
            piv=gg.pivot(index='episode',columns='method',values=metric)
            for k in ('gru_corrected','gru_consensus','gru_fused'):
                for refname in ('learned_'+k.split('_')[-1],):
                    delta=100*(piv[k]-piv[refname]).dropna().to_numpy();N=len(delta)
                    if N:
                        lo,hi=np.percentile(delta[rng.integers(N,size=(5000,N))].mean(1),[2.5,97.5]);contrasts.append(dict(horizon=h,region=reg,metric=metric,method=k,reference=refname,episodes=N,wins=int((delta>0).sum()),gain_pp=delta.mean(),low_pp=lo,high_pp=hi))
    d=pd.DataFrame(contrasts);d.to_csv(out/'paired.csv',index=False)
    report='V68B recurrent motion; oracle pose diagnostic only\n'+s.loc[(2.,'historical_only')].round(4).to_string()+'\nFull-grid Dice\n'+s.xs('full',level='region').dice.unstack().round(4).to_string()+'\nPaired 2s contrasts\n'+d[(d.horizon==2)&(d.region=='historical_only')&(d.metric=='dice')].round(4).to_string(index=False)
    (out/'READ_ME.txt').write_text(report,encoding='utf-8');print(report);print('Protected hashes and window checks passed. Saved',out)
    (out/'index.html').write_text('<meta charset=utf-8><h1>V68B observed geometry</h1>'+''.join('<img style="width:100%" src="'+p+'">' for p in gallery),encoding='utf-8')
if __name__=='__main__':main()
