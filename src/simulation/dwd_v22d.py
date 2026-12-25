"""V22D frozen motion substitution. Run in the original project directory."""
import argparse, hashlib, json
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import torch
import numpy as np
import pandas as pd
import dwd_v21 as v21
import dwd_v22c as motion
from dwd_v21 import warp,audit,v19
H,W=45,80

def grids(poses,cam):
    n=len(poses)
    grid = np.zeros((n,3,H,W,2),np.float32)
    valid = np.zeros((n,3,1,H,W),np.uint8)
    if cam is None:
        return grid,valid
    fw,fh,fx,fy,cx,cy,mf,ml,height,plane = cam
    h = height-plane
    if h<=0 or fx<=0 or fy<=0:
        raise ValueError('Invalid ground-plane calibration')
    y,x = np.mgrid[:H,:W]
    u,v = (x+.5)*fw/W,(y+.5)*fh/H
    z = fy*h/np.maximum(v-cy,1e-8)
    ground = (v>cy)&(z>.05)&(z<100)
    ray = z*(1-1j*(u-cx)/fx)
    offset = complex(mf,ml)
    for i in range(n):
        for k in range(3):
            dx,dy,theta=poses[i,k]
            pos=complex(dx,dy)
            # Transform future ground points into the anchor camera coordinates.
            local = pos + (ray+offset)*np.exp(1j*theta)-offset
            depth = np.maximum(local.real,.05)
            sx = (cx-fx*local.imag/depth)/fw
            sy = (cy+fy*h/depth)/fh
            ok = (ground & (local.real>.05) & (local.real<100)
                  & (sx>=.5/W) & (sx<=1-.5/W) & (sy>=.5/H) & (sy<=1-.5/H))
            grid[i,k,ok] = np.stack((2*sx[ok]-1,2*sy[ok]-1),axis=-1)
            valid[i,k,0] = ok
    return grid,valid

def project(masks,past,cam,trajectory,poses):
    _,h,w=masks.shape
    packed=np.zeros((len(past),5,3,h,w//8),np.uint8)
    if cam is None: return packed
    fw,fh,fx,fy,cx,cy,mf,ml,height,plane = cam
    pos,theta = trajectory
    offset = complex(mf,ml)
    points = {}
    for j in np.unique(past):
        y,x = np.nonzero(masks[j])
        u,v = (x+.5)*fw/w,(y+.5)*fh/h
        z = fy*(height-plane)/np.maximum(v-cy,1e-8)
        ok = (v>cy)&(z>.05)&(z<100)
        rays = z[ok]*(1-1j*(u[ok]-cx)/fx)
        points[j] = pos[j]+np.exp(1j*theta[j])*(offset+rays)
    for i,history in enumerate(past):
        a=history[-1]
        for q,index in enumerate(history):
            relative=(points[index]-pos[a])*np.exp(-1j*theta[a])
            for k,(dx,dy,yaw) in enumerate(poses[i]):
                local=(relative-complex(dx,dy))*np.exp(-1j*yaw)-offset
                local=local[(local.real>.05)&(local.real<100)]
                xx=(cx-fx*local.imag/local.real)*w/fw
                yy=(cy+fy*(height-plane)/local.real)*h/fh
                ok=(xx>=0)&(xx<w)&(yy>=0)&(yy<h)
                mask=np.zeros((h,w),np.uint8)
                mask[yy[ok].astype(int),xx[ok].astype(int)]=1
                packed[i,q,k]=np.packbits(mask,axis=-1)
    return packed

class Study(v21.Windows):
    mode='original'
    def __getitem__(self,index):
        if self.mode=='original': return super().__getitem__(index)
        item=list(v19.Windows.__getitem__(self,index))
        e,i=item[:2]
        packed,grid,valid=self.episodes[e][self.mode]
        seq=np.unpackbits(packed[i],axis=-1)
        hist,prior,target=item[-1]['direct320']
        item[-1]['direct320']=(hist,seq.max(axis=0),target)
        item[-1]['aligned']=seq
        item[4],item[5]=grid[i],valid[i]
        return tuple(item)

@torch.no_grad()
def prepare(ds,row,old,features,cache,read,meta,nets,device):
    ds.add(row,old,features,cache,read,meta,False)
    d=ds.episodes[-1]
    with np.load(old/'data.npz',allow_pickle=False) as saved:
        enabled=bool(saved['enabled'])
    data=audit.session(row.episode,read,row.telemetry_sha256)
    cam=warp.camera(read) if enabled else None
    traj=warp.v16.v11.estimated_trajectory(data,meta['calibration_forward'],meta['calibration_turn'])
    past=d['past']
    rows,_=motion.examples(data,past[:,-1],d['future'])
    p,c,idx,_=motion.batch(rows,device)
    for key,net in nets.items():
        poses=net(p,c,idx,key).cpu().numpy().astype(float)
        if not np.isfinite(poses).all(): raise ValueError('Invalid pose '+row.episode)
        d[key]=(project(d['direct320'],past,cam,traj,poses),*grids(poses,cam))
    return enabled

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v21-run',type=Path,default=Path('v21_20261215_131828_243803'))
    ap.add_argument('--motion-run',type=Path,default=Path('v22c_20261215_141420_884980'))
    ap.add_argument('--external',type=Path)
    ap.add_argument('--batch-size',type=int,default=2)
    args=ap.parse_args()
    if args.batch_size<1: ap.error('Positive batch size required')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    def load(folder):
        return torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
    run=Path(motion.config(args.v21_run)['v19c_run'])
    baseline=v19.Decoder().to(device).eval()
    baseline.load_state_dict(load(run)['models']['direct320'])
    head=v21.Memory().to(device).eval()
    head.load_state_dict(load(args.v21_run)['heads']['ordered'])
    ck=load(args.motion_run)
    if Path(ck['source_run']).resolve()!=run.resolve(): raise ValueError('Different V19C roots')
    nets={}
    for key in ('commands','odometry'):
        state=ck['models'][key]
        net=motion.Motion(state['cal'].numpy())
        net.load_state_dict(state)
        nets[key]=net.to(device).eval()
    v17=Path(motion.config(run)['source_run'])
    cfg=motion.config(v17)
    c=motion.config(Path(cfg['v16_run']))
    raw=(Path(c['v14'])/'run_metadata.json').read_bytes()
    meta=json.loads(raw)
    ctrl=(Path(c['v15_run'])/'control.pt').read_bytes()
    if warp.digest(ctrl)!=c['control_sha256']: raise ValueError('Control changed')
    split=pd.read_csv(v17/'episode_split.csv')
    if split.telemetry_sha256.duplicated().any(): raise ValueError('Duplicate signatures')
    out=Path('v22d_'+('external_' if args.external else 'validation_')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Output',out.resolve(),'Device',device,flush=True)
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    ds=Study()
    manifest=[]
    if args.external:
        root=Path('dataset_cache/v19c_external')
        cache=root/'v19c'/hashlib.sha256(str(v17.resolve()).encode()).hexdigest()[:12]
        excluded=set(split.telemetry_sha256)
        seen=set()
        jobs=[]
        for name,read in audit.V.discover([args.external]):
            ep=audit.V.load_episode(name,read)
            sig=warp.v16.exp.signature(ep)
            del ep
            if sig in excluded: raise ValueError('Development overlap '+name)
            if sig in seen: continue
            seen.add(sig)
            row=SimpleNamespace(episode=name,telemetry_sha256=sig,split='validation')
            jobs.append((row,root/'v16'/hashlib.sha256(name.encode()).hexdigest(),root/'v17'/sig,read))
        if len(jobs)!=20: raise ValueError('Expected 20 unique world model6 episodes')
    else:
        cache=Path('dataset_cache/v19c_01')/cfg['feature_key']
        source=Path(c['cache'])/warp.digest(ctrl+raw+b'v16a')[:16]
        features=Path(cfg['cache'])/cfg['feature_key']
        readers=dict(audit.V.discover([Path(r) for r in meta['training_roots']]))
        jobs=[(r,source/r.telemetry_sha256,features/r.telemetry_sha256,readers[r.episode])
              for r in split[split.split=='validation'].itertuples(index=False)]
    for i,(row,old,features,read) in enumerate(jobs,1):
        print('Preparing',i,'/',len(jobs),Path(row.episode).name,flush=True)
        if not (old/'data.npz').exists() or not (features/'inputs.npz').exists():
            raise FileNotFoundError('Existing V21 caches required: '+str(old)+' and '+str(features))
        enabled=prepare(ds,row,old,features,cache,read,meta,nets,device)
        manifest.append(dict(episode=row.episode,geometry=enabled,windows=len(ds.episodes[-1]['past'])))
    pd.DataFrame(manifest).to_csv(out/'manifest.csv',index=False)
    print('Geometry enabled',sum(r['geometry'] for r in manifest),'/',len(jobs),'windows',len(ds))
    loader=torch.utils.data.DataLoader(ds,batch_size=args.batch_size,shuffle=False)
    scores={}
    for mode in ('original','commands','odometry'):
        ds.mode=mode
        scores[mode]=v21.score(baseline,head,mode,loader,device,out/mode)
        if len(scores[mode])!=3*len(jobs): raise ValueError('Missing episode or horizon')
    means=pd.concat(scores,names=['motion']).groupby(['motion','horizon_s']).mean()
    means.to_csv(out/'means.csv')
    print(means.round(5).to_string())
    if args.external:
        values=means.loc['original'].f1_24.to_numpy()
        print('Previous external V21 F1 reproduced within 0.0001:',np.allclose(values,[.94502,.83970,.69022],atol=.0001,rtol=0))
    rows=[]
    for method,ref in [('commands','original'),('odometry','original'),('odometry','commands')]:
        diff=scores[method]-scores[ref]
        if not np.isfinite(diff.to_numpy()).all(): raise ValueError('Incomplete metrics')
        for h in (*warp.HORIZONS,'macro'):
            g=diff.groupby('episode').mean() if h=='macro' else diff.xs(h,level='horizon_s')
            x=g.f1_24.to_numpy();boots=np.random.default_rng(42).choice(x,(10000,len(x))).mean(1)
            rows.append(dict(method=method,reference=ref,horizon=h,episodes=len(g),f1_24_gain=x.mean(),
                ci_low=np.quantile(boots,.025),ci_high=np.quantile(boots,.975),
                wins=int((x>0).sum()),f1_12_gain=g.f1_12.mean(),
                chamfer_reduction_px=-g.chamfer_hd_px.mean(),gap95_change=g.gap95_hd_px.mean()))
    result=pd.DataFrame(rows);result.to_csv(out/'paired.csv',index=False)
    print('Frozen V22D | positive F1 gain favors method')
    print(result.round(5).to_string(index=False))
    print('Output',out.resolve())

if __name__=='__main__': main()
