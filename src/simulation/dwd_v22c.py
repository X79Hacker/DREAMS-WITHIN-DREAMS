"""V22C motion study. Planned commands and time intervals, with optional past simulator odometry."""
import torch, argparse, json, os
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import dwd_v19a as audit
import dwd_v17_future_warp as warp

def config(run):
    return json.loads((run/'config.json').read_text())

def examples(d,anchors,future):
    dt=np.diff(d.sim_time_s.to_numpy(float))
    if (dt<0).any(): raise ValueError('Nonmonotonic clock')
    z=d.gt_x_m.to_numpy(float)+1j*d.gt_y_m.to_numpy(float)
    yaw=np.unwrap(np.deg2rad(d.gt_yaw_deg.to_numpy(float)))
    l,r=d[['u_left','u_right']].to_numpy(float)[:-1].T
    cmd=np.column_stack(((l+r)/2,r-l,dt))
    ds=np.diff(z)*np.exp(-.5j*(yaw[1:]+yaw[:-1]))
    rates=np.column_stack((ds.real,np.diff(yaw)))/np.maximum(dt[:,None],1e-5)
    rates[dt<=0]=0
    if not np.isfinite(np.c_[cmd,rates]).all(): raise ValueError('Nonfinite telemetry')
    rows=[]
    for i,js in zip(anchors,future):
        past=np.zeros((8,6))
        sl=slice(max(0,i-8),i)
        if i:
            past[-min(i,8):]=np.column_stack((cmd[sl],rates[sl],np.ones(min(i,8))))
        rel=(z[js]-z[i])*np.exp(-1j*yaw[i])
        target=np.column_stack((rel.real,rel.imag,yaw[js]-yaw[i]))
        rows.append((past,cmd[i:js[-1]],js-i-1,target))
    return rows, np.c_[cmd,rates][dt>0]

def batch(rows,device):
    p,c,idx,y=zip(*rows)
    tensor=lambda x:torch.as_tensor(np.asarray(x),dtype=torch.float32,device=device)
    return tensor(p),pad_sequence([torch.tensor(a,dtype=torch.float32) for a in c],batch_first=True).to(device),tensor(idx).long(),tensor(y)

class Motion(nn.Module):
    def __init__(self,cal):
        super().__init__()
        self.register_buffer('cal',torch.tensor(cal,dtype=torch.float32))
        self.history=nn.GRU(6,32,batch_first=True)
        self.plan=nn.GRU(3,32,batch_first=True)
        self.out=nn.Linear(32,2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
    def forward(self,p,c,idx,mode):
        rate=c[:,:,:2]*self.cal[:,0]+self.cal[:,1]
        if mode!='linear':
            if mode=='commands':
                p=p.clone()
                p[:,:,3:5]=0
            _,state=self.history(p)
            features,_=self.plan(c,state)
            rate=rate+self.out(features)
        ds,da=(rate*c[:,:,2:3]).unbind(-1)
        angle=da.cumsum(1)
        mid=angle-da*.5
        pose=torch.stack(((ds*mid.cos()).cumsum(1),(ds*mid.sin()).cumsum(1),angle),-1)
        return pose.gather(1,idx.unsqueeze(-1).expand(-1,-1,3))

def evaluate(row,read,meta,d,anchors,future,preds):
    w,h,fx,fy,cx,cy,mf,ml,mh,plane=warp.camera(read)
    with read('depth/image-samples.csv') as f:
        s=pd.read_csv(f,encoding='utf-8-sig',usecols=['image','world_x_m','world_y_m','world_z_m','image_x_continuous_px','image_y_continuous_px'])
    ids=pd.Index(d.image.astype(str)).get_indexer(s.image.astype(str))
    u=s.image_x_continuous_px.to_numpy(float)
    v=s.image_y_continuous_px.to_numpy(float)
    world=s.world_x_m.to_numpy(float)-1j*s.world_z_m.to_numpy(float)
    height=mh-s.world_y_m.to_numpy(float)
    rot=np.exp(1j*np.deg2rad(d.gt_yaw_deg.to_numpy(float)))
    offset=complex(mf,ml)
    cam=d.gt_x_m.to_numpy(float)+1j*d.gt_y_m.to_numpy(float)+offset*rot
    pos,ang=warp.v16.v11.estimated_trajectory(d,meta['calibration_forward'],meta['calibration_turn'])
    cr=np.exp(1j*ang)
    body=cam-offset*rot
    def project(x,y):
        z=np.maximum(x.real,.05)
        return cx-fx*x.imag/z+1j*(cy+fy*y/z)
    rows=[]
    groups=s.groupby(ids).indices
    for i,anchor in enumerate(anchors):
        ix=groups.get(anchor)
        if ix is None: continue
        hit=world[ix]
        local=(hit-cam[anchor])/rot[anchor]
        x,y=u[ix],v[ix]
        good=(np.isfinite(local)&np.isfinite(height[ix])&(x>=0)&(x<w)&(y>cy)&(y<h)&
              (local.real>.05)&(local.real<100)&(height[ix]>0))
        if not good.any(): continue
        hit,local,x,y,dy=[a[good] for a in (hit,local,x,y,height[ix])]
        ray=1-1j*(x-cx)/fx
        zp=fy*(mh-plane)/(y-cy)
        zd=local.real
        source_error=np.abs(project(local,dy)-(x+1j*y))
        for k,j in enumerate(future[i]):
            actual=(hit-cam[j])/rot[j]
            truth=project(actual,dy)
            keep=((actual.real>.05)&(actual.real<100)&(truth.real>=0)&(truth.real<w)&
                  (truth.imag>=0)&(truth.imag<h)&(zp>.05)&(zp<100))
            if not keep.any(): continue
            observed=(body[j]-body[anchor])/rot[anchor]
            yaw=rot[j]/rot[anchor]
            def error(move,heading):
                dest=(offset+ray[keep]*zp[keep]-move)/heading-offset
                distance=np.abs(project(dest,mh-plane)-truth[keep])
                return np.where(dest.real>.05,np.minimum(distance,np.hypot(w,h)),np.hypot(w,h))
            poses={'original':((pos[j]-pos[anchor])/cr[anchor],cr[j]/cr[anchor])}
            for name,pred in preds.items():
                dx,dyawless,theta=pred[i,k]
                poses[name]=(complex(dx,dyawless),np.exp(1j*theta))
            for name,(move,heading) in poses.items():
                rows.append(dict(episode=row.episode,window=i,horizon=float(warp.HORIZONS[k]),
                    method=name,xy_cm=100*abs(move-observed),yaw_deg=abs(np.rad2deg(np.angle(heading/yaw))),
                    error_px=error(move,heading).mean()))
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v19c-run',type=Path,default=Path('v19c_20261215_004034_473452'))
    ap.add_argument('--epochs',type=int,default=20)
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    v17=Path(config(args.v19c_run)['source_run'])
    c=config(Path(config(v17)['v16_run']))
    raw=(Path(c['v14'])/'run_metadata.json').read_bytes()
    meta=json.loads(raw)
    ctrl=(Path(c['v15_run'])/'control.pt').read_bytes()
    if warp.digest(ctrl)!=c['control_sha256']: raise ValueError('Changed control checkpoint')
    source=Path(c['cache'])/warp.digest(ctrl+raw+b'v16a')[:16]
    split=pd.read_csv(v17/'episode_split.csv')
    if split.telemetry_sha256.duplicated().any(): raise ValueError('Duplicate signatures')
    val=split[split.split=='validation']
    readers=dict(audit.V.discover([Path(r) for r in meta['training_roots']]))
    if args.epochs<1 or set(split.split)!={'train','validation'}: ap.error('Check epochs and development split')
    torch.manual_seed(args.seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    out=Path('v22c_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Output',out.resolve(),'device',device,flush=True)
    train=[]; fit=[]; validation=[]
    for n,row in enumerate(split.itertuples(index=False),1):
        print('Telemetry',n,'/',len(split),row.split,flush=True)
        with np.load(source/row.telemetry_sha256/'data.npz',allow_pickle=False) as a:
            anchors=a['past'][:,-1]
            future=a['future']
            enabled=bool(a['enabled'])
        read=readers[row.episode]
        d=audit.session(row.episode,read,row.telemetry_sha256)
        rows,intervals=examples(d,anchors,future)
        if row.split=='train':
            train.extend(rows)
            fit.append(intervals)
        elif enabled and rows:
            validation.append((row,d,anchors,future,rows))
    x=np.concatenate(fit)
    cal=np.stack([np.linalg.lstsq(np.c_[x[:,i],np.ones(len(x))],x[:,3+i],rcond=None)[0] for i in range(2)])
    print('Train-only linear calibration',cal,'training windows',len(train),'validation episodes',len(validation))
    nets={name:Motion(cal).to(device) for name in ('commands','odometry')}
    nets['odometry'].load_state_dict(nets['commands'].state_dict())
    opt=torch.optim.AdamW([p for net in nets.values() for p in net.parameters()],lr=.002)
    rng=np.random.default_rng(args.seed)
    scale=torch.tensor([.05,.05,.05],device=device)
    for epoch in range(1,args.epochs+1):
        order=rng.permutation(len(train))
        losses={name:[] for name in nets}
        for start in range(0,len(train),64):
            p,c,idx,y=batch([train[j] for j in order[start:start+64]],device)
            opt.zero_grad(set_to_none=True)
            for name,net in nets.items():
                err=net(p,c,idx,name)-y
                da=err[:,:,2:]
                residual=torch.cat([err[:,:,:2],torch.atan2(da.sin(),da.cos())],-1)/scale
                loss=nn.functional.smooth_l1_loss(residual,torch.zeros_like(residual))
                if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                losses[name].append(loss.item())
            opt.step()
        print('Epoch',epoch,{k:round(float(np.mean(v)),6) for k,v in losses.items()},flush=True)
        torch.save(dict(epoch=epoch,seed=args.seed,models={k:m.state_dict() for k,m in nets.items()},
                        source_run=str(args.v19c_run)),out/'pending.pt')
        os.replace(out/'pending.pt',out/'last.pt')
    results=[]
    with torch.no_grad():
        for n,(row,d,anchors,future,rows) in enumerate(validation,1):
            print('Scoring',n,'/',len(validation),flush=True)
            p,c,idx,_=batch(rows,device)
            preds={name:m.eval()(p,c,idx,name).cpu().numpy() for name,m in nets.items()}
            preds['linear']=nets['commands'](p,c,idx,'linear').cpu().numpy()
            results.extend(evaluate(row,readers[row.episode],meta,d,anchors,future,preds))
    df=pd.DataFrame(results)
    df.to_csv(out/'windows.csv',index=False)
    ep=df.groupby(['method','horizon','episode'])[['xy_cm','yaw_deg','error_px']].mean()
    ep.to_csv(out/'episodes.csv')
    means=ep.groupby(level=[0,1]).mean()
    means.to_csv(out/'means.csv')
    print('Validation only | lower is better | odometry uses past simulator poses')
    print(means.round(5).to_string())
    print('V22B one-second reference 110.43949 px | reproduced within 0.001 px:',
          abs(means.loc[('original',1.0),'error_px']-110.43949)<.001)
    report=[]
    for method,ref in [('linear','original'),('commands','original'),('commands','linear'),('odometry','commands'),('odometry','original')]:
        diff=ep.loc[ref]-ep.loc[method]
        if not np.isfinite(diff.to_numpy()).all(): raise ValueError('Missing paired metrics')
        for h,g in diff.groupby(level=0):
            x=g.error_px.to_numpy()
            lo,hi=np.quantile(np.random.default_rng(42).choice(x,(10000,len(x))).mean(1),[.025,.975])
            report.append(dict(method=method,reference=ref,horizon=h,episodes=len(x),gain_px=x.mean(),
                               low=lo,high=hi,wins=int((x>1e-6).sum()),gain_cm=g.xy_cm.mean(),gain_deg=g.yaw_deg.mean()))
    paired=pd.DataFrame(report)
    paired.to_csv(out/'paired.csv',index=False)
    print('Positive gains favor method | point reprojection only')
    print(paired.round(5).to_string(index=False))
    print('Output',out.resolve())

if __name__=='__main__':
    main()
