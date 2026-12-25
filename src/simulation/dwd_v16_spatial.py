"""V16. Frozen V15 control plus a spatial, action-conditioned residual.
Run from Dreams-Within-Dreams. Uses only the saved V14 development split.
Assumes known planned wheel commands and the original episode camera calibration.
"""
import argparse, hashlib, json, os, random
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import dwd_v11_matched as matched

exp = matched.experiment
v10, v11, v13 = matched.v10, matched.v11, matched.v13
H, W = 45, 80
MH, MW = 23, 40

def grids(past, trajectory, cam):
    """Inverse sample previous ground features at current cell centres."""
    y,x = np.mgrid[:MH,:MW]
    u,v = (x+.5)/MW, (y+.5)/MH
    identity = np.stack([2*u-1,2*v-1],-1)
    if cam is None:
        return np.repeat(identity[None],4,axis=0).astype('f')
    fw,fh,fx,fy,cx,cy,mf,ml,height,plane = cam
    pos,ang = trajectory
    rot = np.exp(1j*ang)
    origin = pos + (mf+1j*ml)*rot
    z = fy*(height-plane)/np.maximum(v*fh-cy,1e-6)
    body = z*(1-1j*(u*fw-cx)/fx)
    road = (v*fh>cy) & (z>.05) & (z<100)
    result = []
    for i,j in zip(past,past[1:]):
        p = (origin[j]+body*rot[j]-origin[i])*np.conj(rot[i])
        depth = np.maximum(p.real,.05)
        uv = np.stack([2*(cx-fx*p.imag/depth)/fw-1,
                       2*(cy+fy*(height-plane)/depth)/fh-1],-1)
        uv[p.real<=.05] = 3
        result.append(np.where(road[...,None],uv,identity))
    return np.asarray(result,dtype='f')

def ordered(data,i,j):
    # Preserve every command interval up to the chosen target timestamp.
    a = data.iloc[i:j+1]
    dt = np.diff(a.sim_time_s.to_numpy(float))
    return np.column_stack([a.u_left.to_numpy()[:-1],a.u_right.to_numpy()[:-1],
                            dt,np.cumsum(dt)]).astype('f')

@torch.no_grad()
def build(folder,name,read,meta,control,device,bs,sig):
    ep = v10.load_episode(name,read)
    ep['read'] = read
    if sig is not None and exp.signature(ep)!=sig:
        raise ValueError('V14 telemetry changed for '+name)
    traj,cams,scenes,pts = exp.build_inputs([ep],meta['calibration_forward'],
                                           meta['calibration_turn'],'cache')
    base = v10.WindowSet([ep],{0})
    if not len(base):
        raise ValueError('No windows in '+name)
    ds = v13.PointWindows(base,[ep],traj,cams,pts,scenes)
    outputs = []
    for batch in DataLoader(ds,batch_size=bs,collate_fn=v13.collate):
        rgb,o,ha,fa,_,prior,p,ids = batch
        outputs.append(control(*(a.to(device) for a in (rgb,o,ha,fa,prior,p,ids))).cpu())
    records = []
    for _,past,future,_,_ in base.rows:
        records.append((past,future,grids(past,traj[name],scenes[name]),
                        [ordered(ep['data'],past[-1],j) for j in future]))
    # Read real high-resolution originals. Keep only one episode open for writing.
    folder.mkdir(parents=True,exist_ok=True)
    frames = np.lib.format.open_memmap(folder/'rgb.npy',mode='w+',dtype='uint8',
                                       shape=(len(ep['data']),270,480,3))
    for idx,path in enumerate(ep['data'].image):
        with read(str(path)) as f, Image.open(f) as im:
            frames[idx] = np.asarray(im.convert('RGB').resize((480,270),Image.Resampling.BILINEAR))
    frames.flush()
    del frames
    commands = [a for row in records for a in row[3]]
    lengths = np.array([len(a) for a in commands]).reshape(-1,3)
    seq = np.zeros((len(commands),lengths.max(),4),'f')
    for idx,a in enumerate(commands):
        seq[idx,:len(a)] = a
    np.savez(folder/'temp.npz',past=[r[0] for r in records],future=[r[1] for r in records],
             grid=[r[2] for r in records],actions=seq.reshape(len(records),3,-1,4),
             lengths=lengths,masks=ep['masks'],prior=np.asarray(ds.geom),
             logits=torch.cat(outputs).numpy(),enabled=int(scenes[name] is not None))
    os.replace(folder/'temp.npz',folder/'data.npz')

class Windows(Dataset):
    def __init__(self):
        self.rows,self.items,self.names = [],[],[]
    def add(self,folder,name):
        with np.load(folder/'data.npz') as data:
            d = dict(data)
        d['rgb'] = np.load(folder/'rgb.npy',mmap_mode='r')
        self.rows.extend((len(self.items),i) for i in range(len(d['past'])))
        self.items.append(d)
        self.names.append(name)
        return int(d['enabled'])
    def __len__(self):
        return len(self.rows)
    def __getitem__(self,index):
        ei,i = self.rows[index]
        d = self.items[ei]
        past = d['past'][i]
        return (d['rgb'][past],d['masks'][past],d['grid'][i],d['actions'][i],
                d['lengths'][i],d['prior'][i],d['logits'][i],d['masks'][d['future'][i]],ei)

def collate(rows):
    cols = list(zip(*rows))
    length = max(x.shape[1] for x in cols[3])
    cols[3] = [np.pad(a,((0,0),(0,length-a.shape[1]),(0,0))) for a in cols[3]]
    return tuple(torch.as_tensor(np.stack(c)) for c in cols)

def block(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.GroupNorm(4,b),nn.SiLU())

class Spatial(nn.Module):
    def __init__(self,width,align):
        super().__init__()
        self.width,self.align = width,align
        self.visual = nn.Sequential(block(3,12,2),block(12,20,2),block(20,24))
        self.fuse = block(25,24,2)
        self.gates = nn.Conv2d(48,48,3,padding=1)
        self.candidate = nn.Conv2d(48,24,3,padding=1)
        self.action = nn.GRU(4,16,batch_first=True)
        self.modulate = nn.Linear(16,48)
        self.decoder = nn.Sequential(block(24+24+3,32),block(32,16),nn.Conv2d(16,2,1))
        # Exact V15 predictions before optimization.
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self,rgb,mask,grid,actions,lengths,prior,base):
        b,t = rgb.shape[:2]
        x = rgb.flatten(0,1).permute(0,3,1,2).float()/127.5-1
        if self.width==160:
            x = F.interpolate(x,(90,160),mode='bilinear',align_corners=False,antialias=True)
            # Same encoder and receptive field, different input detail.
            x = F.interpolate(x,(270,480),mode='bilinear',align_corners=False)
        f = F.adaptive_avg_pool2d(self.visual(x),(H,W))
        o = mask.flatten(0,1).float().unsqueeze(1)/255
        maps = self.fuse(torch.cat([f,o],1)).reshape(b,t,24,MH,MW)
        state = torch.zeros_like(maps[:,0])
        for i in range(t):
            if i and self.align:
                state = F.grid_sample(state.float(),grid[:,i-1],align_corners=False)
            current = maps[:,i]
            reset,update = self.gates(torch.cat([current,state],1)).sigmoid().chunk(2,1)
            candidate = self.candidate(torch.cat([current,reset*state],1)).tanh()
            state = state + update*(candidate-state)
        seq,_ = self.action(actions.flatten(0,1))
        context = seq[torch.arange(b*3,device=x.device),lengths.flatten()-1]
        scale,shift = self.modulate(context).reshape(b*3,48,1,1).chunk(2,1)
        mem = state.repeat_interleave(3,0)*(1+scale.tanh())+shift
        mem = F.interpolate(mem,(H,W),mode='bilinear',align_corners=False)
        latest = f.reshape(b,t,24,H,W)[:,-1].repeat_interleave(3,0)
        g = prior.reshape(-1,1,H,W).float()/255
        initial = base.flatten(0,1)
        now = o.reshape(b,t,1,H,W)[:,-1].repeat_interleave(3,0)
        delta,gate = self.decoder(torch.cat([mem,latest,g,initial.tanh(),now],1)).float().chunk(2,1)
        return (initial+gate.sigmoid()*delta).reshape_as(base)

@torch.no_grad()
def evaluate(model,loader,device):
    model.eval()
    rows = []
    for batch in loader:
        *inputs,target,ids = batch
        raw = model(*(a.to(device) for a in inputs))
        truth = target.to(device).unsqueeze(2)>127
        if not torch.isfinite(raw).all():
            raise ValueError('Nonfinite validation output')
        scores = []
        for logits in (inputs[-1].to(device), raw):
            pred = logits>0
            axes = (2,3,4)
            scores.extend([((pred&truth).sum(axes)+1)/((pred|truth).sum(axes)+1),
                           (pred!=truth).float().mean(axes)])
        data = torch.stack(scores,-1).cpu().numpy()
        for idx,values in zip(ids.tolist(),data):
            for h,(a,b,c,d) in zip((.2,.5,1.),values):
                rows.append((loader.dataset.names[idx],h,a,b,c,d,c-a))
    df = pd.DataFrame(rows,columns=['episode','horizon_s','control_iou','control_mae',
                                    'v16_iou','v16_mae','gain'])
    detail = df.groupby(['episode','horizon_s'],as_index=False).mean(numeric_only=True)
    summary = detail.groupby('horizon_s').mean(numeric_only=True)
    summary['wins'] = detail.gain.gt(0).groupby(detail.horizon_s).sum()
    return detail,summary

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v15-run',type=Path,default=Path('v15_shape_20261214_200328_881036'))
    ap.add_argument('--cache',type=Path,default=Path('dataset_cache/v16'))
    ap.add_argument('--width',type=int,choices=[160,480],default=480)
    ap.add_argument('--epochs',type=int,default=6)
    ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--no-align',action='store_true')
    ap.add_argument('--no-amp',action='store_true')
    ap.add_argument('--rebuild',action='store_true',help='Rebuild after changing raw files or preprocessing')
    args = ap.parse_args()
    if args.epochs<0 or args.batch_size<1:
        ap.error('Use epochs >= 0 and batch size >= 1')
    ckpt = args.v15_run/'control.pt'
    if not ckpt.exists() or not (args.v15_run/'run.json').exists():
        ap.error('Supply --v15-run pointing to the folder containing control.pt and run.json')
    run = Path(json.loads((args.v15_run/'run.json').read_text())['reference'])
    meta = json.loads((run/'run_metadata.json').read_text())
    split = pd.read_csv(run/'episode_split.csv')
    if split.telemetry_sha256.duplicated().any() or set(split.split)!={'train','validation'}:
        raise ValueError('Invalid episode split')
    if (v10.IMG_W,v10.IMG_H,v10.MASK_W,v10.MASK_H)!=(160,90,W,H):
        raise ValueError('Restore original V10 constants for frozen control')
    seed = int(meta['seed'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    amp = device=='cuda' and not args.no_amp
    print('Device',device,'| RGB detail',args.width,'| AMP',amp,'| V14',run,flush=True)
    control = v13.PointHybrid()
    control.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True))
    control.to(device).eval()
    key = hashlib.sha256(ckpt.read_bytes()+(run/'run_metadata.json').read_bytes()+b'v16a').hexdigest()[:16]
    readers = dict(v10.discover([Path(r) for r in meta['training_roots']]))
    sets = {role:Windows() for role in ['train','validation']}
    enabled = 0
    for n,row in enumerate(split.itertuples(index=False),1):
        folder = args.cache/key/row.telemetry_sha256
        hit = all((folder/p).is_file() for p in ['data.npz','rgb.npy']) and not args.rebuild
        print(f'{n}/{len(split)} | {"cached" if hit else "preparing"} | {row.episode}',flush=True)
        if not hit:
            if row.episode not in readers:
                raise FileNotFoundError('Missing V14 episode '+row.episode)
            if (folder/'data.npz').exists():
                (folder/'data.npz').unlink()
            build(folder,row.episode,readers[row.episode],meta,control,device,args.batch_size,row.telemetry_sha256)
        enabled += sets[row.split].add(folder,row.episode)
    del control
    print('Geometry enabled',enabled,'/',len(split),flush=True)
    if not enabled:
        raise RuntimeError('All geometry disabled. Check track_camera and the V11 evaluator version.')
    for role,ds in sets.items():
        print(role,len(ds.names),'episodes',len(ds),'windows')
        if len(ds)!=meta[role+'_windows'] or len(ds.names)!=meta[role+'_episodes']:
            raise ValueError('Window or episode count differs from V14')
    out = Path('v16_spatial_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Output',out.resolve(),flush=True)
    settings = dict(vars(args),seed=seed,v14=str(run),control_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                    geometry_enabled=enabled,selection='episode mean validation IoU at 1 second')
    (out/'config.json').write_text(json.dumps(settings,default=str,indent=2))
    split.to_csv(out/'episode_split.csv',index=False)
    opts = dict(batch_size=args.batch_size,collate_fn=collate,num_workers=0,pin_memory=device=='cuda')
    train = DataLoader(sets['train'],shuffle=True,generator=torch.Generator().manual_seed(seed),**opts)
    val = DataLoader(sets['validation'],**opts)
    model = Spatial(args.width,not args.no_align).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda',enabled=amp)
    best,history = -1.,[]
    for epoch in range(args.epochs+1):
        losses = []
        if epoch:
            model.train()
            for step,batch in enumerate(train,1):
                *inputs,target,_ = batch
                y = target.to(device).float().unsqueeze(2)/255
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device,enabled=amp):
                    logits = model(*(a.to(device) for a in inputs))
                loss = v11.hybrid_loss(logits.float(),y)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss. Try --no-amp')
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                scaler.step(opt)
                scaler.update()
                losses.append(loss.item())
                if step%250==0:
                    print(f'Epoch {epoch} batch {step}/{len(train)}',flush=True)
        detail,summary = evaluate(model,val,device)
        score = float(summary.loc[1.,'v16_iou'])
        if epoch==0:
            print('Frozen control baseline',summary.control_iou.round(4).to_dict(),flush=True)
            if detail.gain.abs().max()>1e-6:
                raise RuntimeError('Initial output differs from frozen control')
        if score>best:
            best,best_epoch = score,epoch
            torch.save(model.state_dict(),out/'spatial.pt')
            detail.to_csv(out/'validation_episodes.csv',index=False)
            summary.to_csv(out/'comparison.csv')
            (out/'best.json').write_text(json.dumps(dict(epoch=epoch,iou_1s=score)))
        history.append(dict(epoch=epoch,loss=float(np.mean(losses)) if losses else None,
                            iou_02=summary.loc[.2,'v16_iou'],iou_05=summary.loc[.5,'v16_iou'],iou_1s=score))
        pd.DataFrame(history).to_csv(out/'training.csv',index=False)
        print(f'Epoch {epoch}/{args.epochs} | validation IoU {summary.v16_iou.round(4).tolist()} | best 1s {best:.4f}',flush=True)
    print('Development only | best epoch',best_epoch)
    print(pd.read_csv(out/'comparison.csv').round(4).to_string(index=False))
    print('Output',out.resolve())

if __name__=='__main__':
    main()
