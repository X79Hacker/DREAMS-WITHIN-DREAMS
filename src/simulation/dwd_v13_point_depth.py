"""V13: add a learned point-set depth encoder to the V11 hybrid.

Every historical image-sample row is retained as (normalized image x, image y,
command-pose-derived forward depth). A shared point MLP encodes the points and
mean-pools embeddings into an 80x45 spatial feature map with a validity channel.
The resulting features are fused into V11's temporal and U-Net image paths.
Uses the exact saved V10 episode split, initializes from V11, chooses by
validation macro IoU, and reports paired V11/V13 results. Future point samples
are never supplied to the model.
"""
from pathlib import Path
from datetime import datetime
import argparse,hashlib,json,random
import numpy as np,pandas as pd,torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from torch.utils.data._utils.collate import default_collate
import dwd_v10b_image_outline as v10
import dwd_v11_geometry_image_hybrid as v11
import dwd_v11_new_track_eval as eval11

H,W=v10.MASK_H,v10.MASK_W
PFEAT=16

def csv_read(read,name):
    with read(name) as f:return pd.read_csv(f,encoding='utf-8-sig')

def load_episodes(roots,split):
    wanted=set().union(*(set(split[k]) for k in ('train','validation','test')));out={};seen=set()
    for name,read in v10.discover(roots):
        if name not in wanted:continue
        ep=v10.load_episode(name,read);ep['read']=read
        sig=hashlib.sha256(ep['data'][['sim_time_s','gt_x_m','gt_y_m','gt_yaw_deg']].to_numpy(float).tobytes()).hexdigest()
        if sig in seen:raise ValueError('Duplicate telemetry in V10 split '+name)
        seen.add(sig);out[name]=ep;print('Loaded',len(out),'/',len(wanted),name,flush=True)
    if wanted-set(out):raise SystemExit('Missing split episodes: '+repr(sorted(wanted-set(out))[:6]))
    return out

def camera(ep):
    d=ep['data'];side='depth/frames/'+Path(str(d.image.iloc[0])).name+'.json'
    with ep['read'](side) as f:c=json.loads(f.read())['camera']
    if c.get('width')!=1920 or c.get('height')!=1080 or any(c.get('D',[])) or any(c.get('mount_yaw_pitch_roll_deg',[])):
        raise ValueError('Expected level, undistorted 1920x1080 camera')
    return (c['width'],c['height'],c['fx'],c['fy'],c['cx'],c['cy'],*c['mount_body_xyz_m'])

def point_sets(ep,traj,cam):
    d=ep['data'];df=csv_read(ep['read'],'depth/image-samples.csv')
    req={'image','world_x_m','world_z_m','image_x_continuous_px','image_y_continuous_px'}
    if req-set(df):raise ValueError('Depth CSV missing '+repr(sorted(req-set(df))))
    fw,fh,fx,fy,cx,cy,mf,ml,mh=cam;pos,ang=traj
    yaw0=np.deg2rad(float(d.gt_yaw_deg.iloc[0]));origin=float(d.gt_x_m.iloc[0])+1j*float(d.gt_y_m.iloc[0])
    pos=origin+pos*np.exp(1j*yaw0);ang=ang+yaw0
    ids=pd.Index(d.image.astype(str)).get_indexer(df.image.astype(str))
    wx=df.world_x_m.to_numpy(float);wz=df.world_z_m.to_numpy(float)
    u=df.image_x_continuous_px.to_numpy(float);v=df.image_y_continuous_px.to_numpy(float)
    ok=(ids>=0)&np.isfinite(wx)&np.isfinite(wz)&np.isfinite(u)&np.isfinite(v)&(u>=0)&(u<fw)&(v>=0)&(v<fh)
    ids=ids[ok];wx=wx[ok];wz=wz[ok];u=u[ok];v=v[ok]
    rot=np.exp(1j*ang[ids]);camxy=pos[ids]+(mf+1j*ml)*rot
    local=((wx-1j*wz-camxy)*np.conj(rot));z=local.real
    ok=(z>.05)&(z<=100)
    out=[[] for _ in range(len(d))]
    for idx,x,y,dep in zip(ids[ok],u[ok],v[ok],z[ok]):
        out[idx].append((x/fw,y/fh,min(dep,20.)/20.))
    return [np.asarray(x,dtype=np.float32).reshape(-1,3) for x in out]

class PointWindows(Dataset):
    def __init__(self,base,episodes,traj,cameras,points,scene_cameras=None):
        self.base=base;self.geom=[];self.ps=[]
        plane_ok={}
        for ei,*_ in base.rows:
            if ei in plane_ok:continue
            ep=episodes[ei]
            try:
                y=csv_read(ep['read'],'depth/image-samples.csv').world_y_m.to_numpy(float)
                plane_ok[ei]=(len(y)>0 and np.isfinite(y).all() and
                              abs(float(np.median(y))-.003)<=.0005 and np.ptp(y)<=.001)
            except Exception:plane_ok[ei]=False
        for n,(ei,past,future,ha,fa) in enumerate(base.rows):
            ep=episodes[ei];name=ep['name'];cam=cameras[name]
            if scene_cameras is None:
                plane=cam if plane_ok.get(ei,False) else None
                geom=v11.make_geometry_prior(ep,past,future,traj[name],plane)
            else:
                geom=eval11.project_history_to_plane(ep,past,future,traj[name],scene_cameras[name])
            self.geom.append(geom)
            self.ps.append([points[name][j] for j in past])
            if n%500==0:print('Prepared point windows',n+1,'/',len(base),flush=True)
    def __len__(self):return len(self.base)
    def __getitem__(self,i):
        rgb,o,ha,fa,y=self.base[i];g=torch.from_numpy(self.geom[i].copy()).float()[:,None]/255.
        return rgb,o,ha,fa,y,g,self.ps[i]

def collate(batch):
    fixed=default_collate([x[:6] for x in batch]);pts=[];frame=[]
    for b,x in enumerate(batch):
        for t,a in enumerate(x[6]):
            if len(a):pts.append(a);frame.append(np.full(len(a),b*5+t,np.int64))
    p=np.concatenate(pts,axis=0) if pts else np.zeros((0,3),np.float32)
    f=np.concatenate(frame) if frame else np.zeros(0,np.int64)
    return (*fixed,torch.from_numpy(p),torch.from_numpy(f))

class PointHybrid(v11.HybridNet):
    def __init__(self):
        super().__init__();self.point_mlp=nn.Sequential(nn.Linear(3,32),nn.ReLU(),nn.Linear(32,PFEAT),nn.ReLU())
        self.e1=v10.ConvBlock(3+1+1+PFEAT+1,32,2)
        self.time_enc=nn.Sequential(nn.Conv2d(3+1+PFEAT+1,16,5,2,2),nn.ReLU(),nn.Conv2d(16,32,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
    def point_grid(self,points,frame_ids,b,t,device):
        n=b*t;cells=H*W
        sums=torch.zeros((n*cells,PFEAT),device=device);counts=torch.zeros((n*cells,1),device=device)
        if len(points):
            p=points.to(device);ids=frame_ids.to(device)
            x=(p[:,0]*W).long().clamp(0,W-1);y=(p[:,1]*H).long().clamp(0,H-1)
            flat=ids*cells+y*W+x;z=self.point_mlp(p)
            sums=sums.index_add(0,flat,z);counts=counts.index_add(0,flat,torch.ones((len(p),1),device=device))
        feat=sums/counts.clamp_min(1);occ=(counts>0).float()
        return torch.cat([feat,occ],1).reshape(n,H,W,PFEAT+1).permute(0,3,1,2).contiguous()
    def forward(self,rgb,outline,ha,fa,geom,points,frame_ids):
        b,t=rgb.shape[:2];fr=self.point_grid(points,frame_ids,b,t,rgb.device)
        rgbf=rgb.reshape(b*t,3,v10.IMG_H,v10.IMG_W);of=outline.reshape(b*t,1,H,W)
        ou=nn.functional.interpolate(of,size=(v10.IMG_H,v10.IMG_W),mode='nearest')
        pf=nn.functional.interpolate(fr,size=(v10.IMG_H,v10.IMG_W),mode='nearest')
        temp=self.time_enc(torch.cat([rgbf,ou,pf],1)).reshape(b,t,32)
        _,st=self.temporal(torch.cat([temp,ha],-1));hidden=st[-1];out=[]
        for k in range(fa.shape[1]):
            gg=geom[:,k].reshape(b,1,H,W);gu=nn.functional.interpolate(gg,size=(v10.IMG_H,v10.IMG_W),mode='nearest').repeat_interleave(t,0)
            e1=self.e1(torch.cat([rgbf,ou,gu,pf],1));e2=self.e2(e1);e3=self.e3(e2);e4=self.e4(e3)
            ctx=self.context(torch.cat([hidden,fa[:,k]],-1)).reshape(b,128,1,1)
            u=nn.functional.interpolate(e4.reshape(b,t,128,6,10)[:,-1]+ctx,size=(12,20),mode='bilinear',align_corners=False)
            u=self.d3(torch.cat([u,e3.reshape(b,t,96,12,20)[:,-1]],1))
            u=nn.functional.interpolate(u,size=(23,40),mode='bilinear',align_corners=False);u=self.d2(torch.cat([u,e2.reshape(b,t,64,23,40)[:,-1]],1))
            u=nn.functional.interpolate(u,size=(45,80),mode='bilinear',align_corners=False);u=self.d1(torch.cat([u,e1.reshape(b,t,32,45,80)[:,-1]],1))
            out.append(torch.where(gg>.5,2.,-2.)+self.out(u))
        return torch.stack(out,1)

def init_v11(m,path):
    old=torch.load(path,map_location='cpu',weights_only=True);new=m.state_dict()
    for k,v in old.items():
        if k not in new:continue
        if v.shape==new[k].shape:new[k]=v
        elif k=='e1.net.0.weight' and v.shape[1]+PFEAT+1==new[k].shape[1]:new[k][:,:v.shape[1]]=v;new[k][:,v.shape[1]:].zero_()
        elif k=='time_enc.0.weight' and v.shape[1]+PFEAT+1==new[k].shape[1]:new[k][:,:v.shape[1]]=v;new[k][:,v.shape[1]:].zero_()
    m.load_state_dict(new)

@torch.no_grad()
def metric(model,loader,device,point_model=False):
    model.eval();rows=[]
    for rgb,o,ha,fa,y,g,p,f in loader:
        args=(rgb.to(device),o.to(device),ha.to(device),fa.to(device),g.to(device))
        logits=model(*args,p,f) if point_model else model(*args)
        pred=logits.sigmoid()>.5;truth=y.to(device)>.5
        for k,h in enumerate(v10.HORIZONS):
            inter=(pred[:,k]&truth[:,k]).sum((1,2,3)).float();union=(pred[:,k]|truth[:,k]).sum((1,2,3)).float();mae=(pred[:,k].float()-truth[:,k].float()).abs().mean((1,2,3))
            rows.extend((float(h),float(a),float(b)) for a,b in zip((inter+1)/(union+1),mae))
    return rows

def main():
    a=argparse.ArgumentParser();a.add_argument('roots',nargs='*',type=Path);a.add_argument('--new-root',type=Path,required=True,help='Reserved new layouts scored only after training');a.add_argument('--v10-run',type=Path,required=True);a.add_argument('--v11-run',type=Path,required=True);a.add_argument('--epochs',type=int,default=12);a.add_argument('--batch-size',type=int,default=4);a.add_argument('--seed',type=int,default=42);args=a.parse_args()
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    split=json.loads((args.v10_run/'split.json').read_text());by=load_episodes(args.roots,split);eps=list(by.values());idx={e['name']:i for i,e in enumerate(eps)}
    trn=[by[n] for n in split['train']];fw,turn=v11.fit_command_calibration(trn);traj={n:v11.estimated_trajectory(e['data'],fw,turn) for n,e in by.items()};cams={n:camera(e) for n,e in by.items()}
    points={n:point_sets(e,traj[n],cams[n]) for n,e in by.items()};print('Depth points retained',sum(len(p) for q in points.values() for p in q),flush=True)
    def windows(names):return v10.WindowSet(eps,{idx[n] for n in names})
    tb=windows(split['train']);vb=windows(split['validation']);xb=windows(split['test'])
    td=PointWindows(tb,eps,traj,cams,points);vd=PointWindows(vb,eps,traj,cams,points);xd=PointWindows(xb,eps,traj,cams,points)
    device='cuda' if torch.cuda.is_available() else 'cpu';print('Device',device,flush=True)
    tl=DataLoader(td,batch_size=args.batch_size,shuffle=True,num_workers=0,collate_fn=collate,pin_memory=device=='cuda');vl=DataLoader(vd,batch_size=args.batch_size,shuffle=False,num_workers=0,collate_fn=collate)
    m=PointHybrid().to(device);init_v11(m,args.v11_run/'hybrid_model.pt');base=v11.HybridNet().to(device);base.load_state_dict(torch.load(args.v11_run/'hybrid_model.pt',map_location=device,weights_only=True));base.eval()
    opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=1e-4);best=-1;state=None;history=[]
    for ep in range(1,args.epochs+1):
        m.train();losses=[]
        for rgb,o,ha,fa,y,g,p,f in tl:
            rgb=rgb.to(device);o=o.to(device);ha=ha.to(device);fa=fa.to(device);y=y.to(device);g=g.to(device)
            opt.zero_grad(set_to_none=True);loss=v11.hybrid_loss(m(rgb,o,ha,fa,g,p,f),y);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        rows=metric(m,vl,device,point_model=True);score=pd.DataFrame(rows,columns=['h','iou','mae']).groupby('h').iou.mean().mean();history.append({'epoch':ep,'train_loss':np.mean(losses),'val_macro_iou':score});print(f'Epoch {ep}/{args.epochs} train {np.mean(losses):.4f} val_macro_iou {score:.4f}',flush=True)
        if score>best:best=score;state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    m.load_state_dict(state);m.eval()
    ids_by={n:[i for i,r in enumerate(xb.rows) if eps[r[0]]['name']==n] for n in split['test']};details=[]
    for n,ids in ids_by.items():
        if not ids:continue
        dl=DataLoader(torch.utils.data.Subset(xd,ids),batch_size=args.batch_size,shuffle=False,num_workers=0,collate_fn=collate)
        rows=metric(base,dl,device);r13=metric(m,dl,device,point_model=True)
        for (h,iou,mae),(h2,iou2,mae2) in zip(rows,r13):details.append({'episode':n,'horizon_s':h,'v11_iou':iou,'v13_iou':iou2,'gain':iou2-iou,'v11_mae':mae,'v13_mae':mae2})
        print('Tested',Path(n).name,flush=True)
    df=pd.DataFrame(details);per=df.groupby(['episode','horizon_s'],as_index=False).mean(numeric_only=True);summary=per.groupby('horizon_s')[['v11_iou','v13_iou','gain','v11_mae','v13_mae']].mean();out=Path.cwd()/('v13_point_depth_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir();torch.save(state,out/'point_model.pt');pd.DataFrame(history).to_csv(out/'training.csv',index=False);per.to_csv(out/'test_per_episode.csv',index=False);summary.to_csv(out/'test_summary.csv');print('\nReused original test split (development comparison)');print(summary.to_string(float_format=lambda x:f'{x:.4f}'))

    # One final frozen comparison on entirely separate new layouts. None of
    # these episodes enters training, calibration, or checkpoint selection.
    new_eps=eval11.load_new_track(args.new_root)
    new_traj={};new_cams={};new_scene={};new_points={}
    for i,ep in enumerate(new_eps,1):
        n=ep['name'];new_traj[n]=v11.estimated_trajectory(ep['data'],fw,turn)
        new_cams[n]=camera(ep);new_scene[n],reason=eval11.track_camera(ep)
        if reason:print('New-track geometry prior disabled for',Path(n).name,':',reason,flush=True)
        new_points[n]=point_sets(ep,new_traj[n],new_cams[n])
        print(f'Prepared new layout {i}/{len(new_eps)}: {Path(n).name}',flush=True)
    nb=v10.WindowSet(new_eps,set(range(len(new_eps))))
    if not len(nb):raise SystemExit('No eligible forecast windows on the reserved new layouts.')
    nd=PointWindows(nb,new_eps,new_traj,new_cams,new_points,new_scene)
    external=[]
    for ei,ep in enumerate(new_eps):
        ids=[i for i,row in enumerate(nb.rows) if row[0]==ei]
        if not ids:continue
        dl=DataLoader(torch.utils.data.Subset(nd,ids),batch_size=args.batch_size,shuffle=False,num_workers=0,collate_fn=collate)
        r11=metric(base,dl,device);r13=metric(m,dl,device,point_model=True)
        for (h,iou,mae),(h2,iou2,mae2) in zip(r11,r13):external.append({'episode':ep['name'],'horizon_s':h,'v11_iou':iou,'v13_iou':iou2,'gain':iou2-iou,'v11_mae':mae,'v13_mae':mae2})
        print('Scored new layout',Path(ep['name']).name,flush=True)
    ext=pd.DataFrame(external)
    ext_per=ext.groupby(['episode','horizon_s'],as_index=False)[['v11_iou','v13_iou','gain','v11_mae','v13_mae']].mean()
    ext_summary=[]
    for h,g in ext_per.groupby('horizon_s'):
        ci=eval11.paired_bootstrap(g.gain.to_numpy(),seed=int(h*1000)+130)
        ext_summary.append({'horizon_s':float(h),'episodes':len(g),'v11_iou':float(g.v11_iou.mean()),'v13_iou':float(g.v13_iou.mean()),'mean_paired_gain':float(g.gain.mean()),'episodes_improved':int((g.gain>0).sum()),'bootstrap_95ci_low':ci[0],'bootstrap_95ci_high':ci[1],'v11_mae':float(g.v11_mae.mean()),'v13_mae':float(g.v13_mae.mean())})
    macro=ext_per.groupby('episode').gain.mean();macro_ci=eval11.paired_bootstrap(macro.to_numpy(),seed=913)
    ext_per.to_csv(out/'new_track_per_episode.csv',index=False);pd.DataFrame(ext_summary).to_csv(out/'new_track_summary.csv',index=False)
    (out/'new_track_results.json').write_text(json.dumps({'new_root':str(args.new_root),'episodes':len(new_eps),'macro_paired_gain':float(macro.mean()),'macro_bootstrap_95ci':macro_ci,'by_horizon':ext_summary,'protocol':'V13 frozen after validation selection; external episodes were excluded from training, command calibration, and model selection.'},indent=2),encoding='utf-8')
    print('\nFrozen V11 vs V13 on reserved new layouts');print(pd.DataFrame(ext_summary).to_string(index=False,float_format=lambda x:f'{x:.4f}'));print(f'Macro paired gain {macro.mean():+.4f}; episode bootstrap 95% CI [{macro_ci[0]:+.4f}, {macro_ci[1]:+.4f}]');print('Output',out.resolve())
if __name__=='__main__':main()
