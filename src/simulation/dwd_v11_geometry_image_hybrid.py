"""V11: image-conditioned future outlines with an explicit ground-geometry prior.

Uses the episode split and image model checkpoint from a completed V10 run.
The geometry prior back-projects observed VISOMETRA outline pixels onto a
configured flat road plane, moves those points using a command-to-motion model
calibrated on training episodes only, and projects them into each future view.
No future ground-truth pose or future outline is used to build model inputs.

Example (Windows):
  python dwd_v11_geometry_image_hybrid.py "C:\\world model" "C:\\world model1" "C:\\world models" --run "C:\\Dreams-Within-Dreams\\v10_image_outline_20261212_211335"
"""
from pathlib import Path
from datetime import datetime
import argparse, hashlib, json, random
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import dwd_v10b_image_outline as v10


def fit_command_calibration(episodes):
    """Fit V8's linear PWM speed/yaw calibration using train episodes only."""
    speed_x=[]; speed_y=[]; turn_x=[]; turn_y=[]
    for ep in episodes:
        d=ep['data']; n=max(3,int(.7*len(d)))
        t=d.sim_time_s.to_numpy(float)[:n]; dt=np.diff(t)
        x=d.gt_x_m.to_numpy(float)[:n]; y=d.gt_y_m.to_numpy(float)[:n]
        yaw=np.unwrap(np.deg2rad(d.gt_yaw_deg.to_numpy(float)[:n]))
        dx=np.diff(x); dy=np.diff(y); mid=(yaw[:-1]+yaw[1:])/2
        signed=(dx*np.cos(mid)+dy*np.sin(mid))/np.maximum(dt,1e-6)
        l=d.u_left.to_numpy(float)[:n-1]; r=d.u_right.to_numpy(float)[:n-1]
        speed_x.append(np.c_[(l+r)/2,np.ones(len(l))]); speed_y.append(signed)
        turn_x.append(np.c_[r-l,np.ones(len(l))]); turn_y.append(np.diff(yaw)/np.maximum(dt,1e-6))
    f=np.linalg.lstsq(np.concatenate(speed_x),np.concatenate(speed_y),rcond=None)[0]
    q=np.linalg.lstsq(np.concatenate(turn_x),np.concatenate(turn_y),rcond=None)[0]
    return f,q


def estimated_trajectory(data,forward,turn):
    l=data.u_left.to_numpy(float)[:-1]; r=data.u_right.to_numpy(float)[:-1]
    dt=np.diff(data.sim_time_s.to_numpy(float))
    speed=forward[0]*(l+r)/2+forward[1]
    omega=turn[0]*(r-l)+turn[1]
    angle=np.r_[0.,np.cumsum(omega*dt)]
    mid=(angle[:-1]+angle[1:])/2
    pos=np.r_[0j,np.cumsum(speed*dt*np.exp(1j*mid))]
    return pos,angle


def make_geometry_prior(ep, past, future, trajectory, camera):
    """Project observed history outlines into future views using estimated pose."""
    if camera is None:
        return np.zeros((len(future),v10.MASK_H,v10.MASK_W),dtype=np.uint8)
    fw,fh,fx,fy,cx,cy,mf,ml,height=camera
    plane=.003; h=height-plane
    pos,angle=trajectory
    rot=np.exp(1j*angle)
    priors=[]
    for j in future:
        raster=np.zeros((v10.MASK_H,v10.MASK_W),dtype=np.uint8)
        camera_future=pos[j]+(mf+1j*ml)*rot[j]
        invrot=np.conj(rot[j])
        for i in past:
            mask=ep['masks'][i]
            yy,xx=np.nonzero(mask)
            if not len(xx): continue
            # Undo V10's 80x45 mask scaling. Each source cell represents a
            # 24x24 region in the original 1920x1080 image.
            u=(xx.astype(np.float64)+.5)*(1920/v10.MASK_W)
            v=(yy.astype(np.float64)+.5)*(1080/v10.MASK_H)
            valid=(v>cy+1e-5)
            u=u[valid]; v=v[valid]
            if not len(u): continue
            depth=fy*h/(v-cy)
            good=(depth>.05)&(depth<100.)
            u=u[good]; v=v[good]; depth=depth[good]
            if not len(u): continue
            # Camera/body-local forward + i*left coordinates.
            body=mf+1j*ml+depth*(1-1j*(u-cx)/fx)
            world=pos[i]+rot[i]*body
            local=(world-camera_future)*invrot
            front=local.real>.05
            local=local[front]
            if not len(local): continue
            up=cx-fx*local.imag/local.real
            vp=cy+fy*h/local.real
            mx=np.rint(up*v10.MASK_W/1920).astype(int)
            my=np.rint(vp*v10.MASK_H/1080).astype(int)
            ok=(mx>=0)&(mx<v10.MASK_W)&(my>=0)&(my<v10.MASK_H)&(vp>=0)&(vp<1080)
            raster[my[ok],mx[ok]]=255
        # Slightly thicken sparse projected samples to make a usable prior.
        canvas=Image.fromarray(raster).filter(ImageFilter.MaxFilter(3))
        priors.append(np.asarray(canvas,dtype=np.uint8))
    return np.stack(priors)


class HybridWindows(Dataset):
    def __init__(self,base,episodes,trajectories,cameras,split_name):
        self.base=base; self.priors=[]
        for n,(ei,past,future,ha,fa) in enumerate(base.rows):
            if n%250==0: print(f'{split_name}: geometry priors {n+1}/{len(base)}',flush=True)
            ep=episodes[ei]; name=ep['name']
            self.priors.append(make_geometry_prior(ep,past,future,trajectories[name],cameras[name]))
        if len(base): print(f'{split_name}: geometry priors {len(base)}/{len(base)}',flush=True)
    def __len__(self): return len(self.base)
    def __getitem__(self,n):
        rgb,o,ha,fa,y=self.base[n]
        g=torch.from_numpy(self.priors[n].copy()).float()[:,None]/255.
        return rgb,o,ha,fa,y,g


class HybridNet(v10.ImageOutlineNet):
    """V10 concat U-Net augmented with a geometry channel and geometry residual base."""
    def __init__(self):
        super().__init__(attention=False)
        self.e1=v10.ConvBlock(5,32,2)
        self.time_enc=nn.Sequential(nn.Conv2d(4,16,5,2,2),nn.ReLU(),
            nn.Conv2d(16,32,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())

    def forward(self,rgb,outline,hist_action,future_action,geometry):
        b,t=rgb.shape[:2]
        flat_rgb=rgb.reshape(b*t,3,v10.IMG_H,v10.IMG_W)
        flat_outline=outline.reshape(b*t,1,v10.MASK_H,v10.MASK_W)
        up_outline=nn.functional.interpolate(flat_outline,size=(v10.IMG_H,v10.IMG_W),mode='nearest')
        temporal_features=self.time_enc(torch.cat([flat_rgb,up_outline],dim=1))
        temporal_features=temporal_features.reshape(b,t,32)
        _,state=self.temporal(torch.cat([temporal_features,hist_action],dim=-1));hidden=state[-1]
        outputs=[]
        for k in range(future_action.shape[1]):
            geom_k=geometry[:,k]
            flat_geom=geom_k.reshape(b,1,v10.MASK_H,v10.MASK_W)
            up_geom=nn.functional.interpolate(flat_geom,size=(v10.IMG_H,v10.IMG_W),mode='nearest')
            e1=self.e1(torch.cat([flat_rgb,up_outline,up_geom.repeat_interleave(t,dim=0)],dim=1))
            e2=self.e2(e1);e3=self.e3(e2);e4=self.e4(e3)
            ctx=self.context(torch.cat([hidden,future_action[:,k]],dim=-1)).reshape(b,128,1,1)
            bottleneck=e4.reshape(b,t,128,6,10)[:,-1]+ctx
            u=nn.functional.interpolate(bottleneck,size=(12,20),mode='bilinear',align_corners=False)
            u=self.d3(torch.cat([u,e3.reshape(b,t,96,12,20)[:,-1]],dim=1))
            u=nn.functional.interpolate(u,size=(23,40),mode='bilinear',align_corners=False)
            u=self.d2(torch.cat([u,e2.reshape(b,t,64,23,40)[:,-1]],dim=1))
            u=nn.functional.interpolate(u,size=(45,80),mode='bilinear',align_corners=False)
            u=self.d1(torch.cat([u,e1.reshape(b,t,32,45,80)[:,-1]],dim=1))
            base_logits=torch.where(flat_geom>.5,2.,-2.)
            outputs.append(base_logits+self.out(u))
        return torch.stack(outputs,dim=1)


def initialize_from_v10(model,checkpoint):
    old=torch.load(checkpoint,map_location='cpu',weights_only=True)
    new=model.state_dict()
    for key,value in old.items():
        if key not in new: continue
        if value.shape==new[key].shape: new[key]=value
        elif key=='e1.net.0.weight' and value.shape[1]+1==new[key].shape[1]:
            new[key][:,:value.shape[1]]=value
            new[key][:,value.shape[1]:].zero_()
    model.load_state_dict(new)


def hybrid_loss(logits,target): return v10.loss_fn(logits,target)


@torch.no_grad()
def evaluate_hybrid(model,loader,device):
    model.eval(); rows=[]
    for rgb,o,ha,fa,target,geom in loader:
        rgb=rgb.to(device);o=o.to(device);ha=ha.to(device);fa=fa.to(device);target=target.to(device);geom=geom.to(device)
        pred=model(rgb,o,ha,fa,geom).sigmoid()>.5
        truth=target>.5;persist=o[:,-1]>.5;gp=geom>.5
        for k,h in enumerate(v10.HORIZONS):
            def iou(a,b):
                inter=(a&b).sum((1,2,3)).float();union=(a|b).sum((1,2,3)).float()
                return ((inter+1)/(union+1)).mean().item()
            rows.append(dict(horizon_s=float(h),hybrid_iou=iou(pred[:,k],truth[:,k]),
                geometry_iou=iou(gp[:,k],truth[:,k]),persistence_iou=iou(persist,truth[:,k]),
                hybrid_pixel_mae=(pred[:,k].float()-truth[:,k].float()).abs().mean().item()))
    return pd.DataFrame(rows).groupby('horizon_s').mean().to_dict('index')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('roots',nargs='*',type=Path,default=[Path(r'C:\world model'),Path(r'C:\world model1'),Path(r'C:\world models')])
    ap.add_argument('--run',type=Path,required=True,help='V10 output folder containing split.json and concat_model.pt')
    ap.add_argument('--epochs',type=int,default=12);ap.add_argument('--batch-size',type=int,default=8);ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    split=json.loads((args.run/'split.json').read_text(encoding='utf-8'))
    role_names={role:set(split[role]) for role in ('train','validation','test')}
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    loaded=[];seen=set();by_name={}
    for n,(label,read) in enumerate(v10.discover(args.roots),1):
        if label not in set.union(*role_names.values()): continue
        print(f'Load {n} {label}',flush=True)
        ep=v10.load_episode(label,read); ep['read']=read
        values=ep['data'][['sim_time_s','gt_x_m','gt_y_m','gt_yaw_deg']].to_numpy(float)
        sig=hashlib.sha256(values.tobytes()).hexdigest()
        if sig in seen: print('Duplicate skipped'); continue
        seen.add(sig); loaded.append(ep);by_name[label]=ep
    missing=set.union(*role_names.values())-set(by_name)
    if missing: raise SystemExit('Could not reload V10 split episodes: '+repr(sorted(missing)[:5]))
    train_eps=[by_name[n] for n in split['train']]
    forward,turn=fit_command_calibration(train_eps)
    print('Train-only command calibration speed/yaw',forward,turn,flush=True)
    trajectories={};cameras={};geometry_coverage={}
    # Camera model is fixed per episode, read from the sidecar for the first image.
    for name,ep in by_name.items():
        d=ep['data']; read=ep['read']
        try:
            side='depth/frames/'+Path(str(d.image.iloc[0])).name+'.json'
            with read(side) as f: cam=json.loads(f.read())['camera']
            if cam.get('width')!=1920 or cam.get('height')!=1080 or any(cam.get('D',[])) or any(cam.get('mount_yaw_pitch_roll_deg',[])):
                raise ValueError('camera must be level, undistorted, 1920x1080')
            # Validate the configured flat plane, but never use future pose or
            # depth samples as a prediction input.
            depth=v10.csv_read(read,'depth/image-samples.csv')
            if depth.empty or abs(float(depth.world_y_m.median())-.003)>.0005 or np.ptp(depth.world_y_m.to_numpy(float))>.001:
                raise ValueError('road plane is not the configured 3 mm plane')
            cameras[name]=(cam['width'],cam['height'],cam['fx'],cam['fy'],cam['cx'],cam['cy'],
                *cam['mount_body_xyz_m'])
            geometry_coverage[name]={'enabled':True,'reason':'validated camera and 3 mm plane'}
        except Exception as exc:
            cameras[name]=None
            geometry_coverage[name]={'enabled':False,'reason':str(exc)}
            print('Geometry prior disabled for',name,':',exc,flush=True)
        trajectories[name]=estimated_trajectory(d,forward,turn)
    # Preserve V10's exact named episode split.
    epi_index={e['name']:i for i,e in enumerate(loaded)}
    train_base=v10.WindowSet(loaded,{epi_index[n] for n in split['train']})
    val_base=v10.WindowSet(loaded,{epi_index[n] for n in split['validation']})
    test_base=v10.WindowSet(loaded,{epi_index[n] for n in split['test']})
    out=Path.cwd()/('v11_geometry_image_hybrid_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir()
    (out/'split.json').write_text(json.dumps(split,indent=2),encoding='utf-8')
    ds_train=HybridWindows(train_base,loaded,trajectories,cameras,'train')
    ds_val=HybridWindows(val_base,loaded,trajectories,cameras,'validation')
    ds_test=HybridWindows(test_base,loaded,trajectories,cameras,'test')
    device='cuda' if torch.cuda.is_available() else 'cpu';print('Device',device)
    tr=DataLoader(ds_train,batch_size=args.batch_size,shuffle=True,num_workers=0,pin_memory=device=='cuda')
    va=DataLoader(ds_val,batch_size=args.batch_size,shuffle=False,num_workers=0)
    te=DataLoader(ds_test,batch_size=args.batch_size,shuffle=False,num_workers=0)
    model=HybridNet().to(device);initialize_from_v10(model,args.run/'concat_model.pt')
    # V10 image-only and persistence baselines on exactly these test windows.
    base_test=DataLoader(test_base,batch_size=args.batch_size,shuffle=False,num_workers=0)
    image_model=v10.ImageOutlineNet(False).to(device)
    image_model.load_state_dict(torch.load(args.run/'concat_model.pt',map_location=device,weights_only=True))
    baseline=v10.evaluate(image_model,base_test,device)
    best=float('inf');best_state=None;history=[]
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    for epoch in range(1,args.epochs+1):
        model.train();losses=[]
        for rgb,o,ha,fa,y,g in tr:
            rgb=rgb.to(device);o=o.to(device);ha=ha.to(device);fa=fa.to(device);y=y.to(device);g=g.to(device)
            opt.zero_grad(set_to_none=True);loss=hybrid_loss(model(rgb,o,ha,fa,g),y)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(loss.item())
        val=evaluate_hybrid(model,va,device)
        score=float(np.mean([1-val[h]['hybrid_iou'] for h in val]))
        history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),validation_loss=score))
        print(f'epoch {epoch}/{args.epochs} train {np.mean(losses):.4f} val_loss {score:.4f}',flush=True)
        if score<best: best=score;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state);torch.save(best_state,out/'hybrid_model.pt');pd.DataFrame(history).to_csv(out/'training.csv',index=False)
    metrics=evaluate_hybrid(model,te,device)
    results={'selected_using':'validation mean 1-IoU','calibration':{'speed':forward.tolist(),'turn':turn.tolist()},
        'v10_image_only_test':baseline,'hybrid_test':metrics,
        'geometry_coverage':geometry_coverage,
        'note':'Test split reused from V10; future ground-truth pose is excluded from hybrid inputs. The explicit geometry channel uses train-only command calibration and is enabled only for compatible level-camera 3 mm-plane episodes; other episodes receive an all-zero geometry prior.'}
    (out/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print('V10 image-only test',baseline);print('Geometry-only and hybrid test',metrics);print('Output',out.resolve())


if __name__=='__main__': main()
