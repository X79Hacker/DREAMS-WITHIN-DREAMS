"""Image-conditioned future-outline predictor.

Reads episode folders or zip archives under the supplied roots. Trains two small
models using the same split and data: concatenation fusion and contour-to-image
cross-attention. Current/past RGB frames and outlines plus recent/future commands
are inputs. Future VISOMETRA outlines are targets. Splits are by episode.

Example:
  python dwd_v10_image_outline.py "C:\\world model" "C:\\world model1" "C:\\world models"
"""
from pathlib import Path
from datetime import datetime
import argparse, hashlib, json, zipfile, random
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader


IMG_W,IMG_H=160,90
MASK_W,MASK_H=80,45
HISTORY_SEC=np.array([.8,.6,.4,.2,0.],np.float32)
HORIZONS=np.array([.2,.5,1.0],np.float32)


def csv_read(read,name):
    with read(name) as f:
        return pd.read_csv(f,encoding='utf-8-sig')


def episode_data(read,label):
    d=csv_read(read,'data.csv')[['image','sim_time_s','gt_x_m','gt_y_m','gt_yaw_deg']].copy()
    c=csv_read(read,'commands.csv')
    if not {'sim_time_s','pwm_left','pwm_right'}<=set(c):
        raise ValueError('commands.csv lacks sim_time_s/pwm_left/pwm_right')
    c=c.sort_values('sim_time_s').drop_duplicates('sim_time_s')
    d=d.dropna(subset=['image']).sort_values('sim_time_s').reset_index(drop=True)
    c=c.rename(columns={'sim_time_s':'command_time_s','pwm_left':'cmd_left','pwm_right':'cmd_right'})
    d=pd.merge_asof(d,c[['command_time_s','cmd_left','cmd_right']],
                    left_on='sim_time_s',right_on='command_time_s',direction='backward')
    d=d.dropna(subset=['sim_time_s','gt_x_m','gt_y_m','gt_yaw_deg','cmd_left','cmd_right']).reset_index(drop=True)
    if len(d)<20: raise ValueError('too few aligned frames')
    d['u_left']=d.cmd_left.astype(float)/255.
    d['u_right']=d.cmd_right.astype(float)/255.
    if (d.sim_time_s.diff().dropna()<=0).any(): raise ValueError('Non-increasing frame times')
    return d


def discover(roots):
    result=[]
    for root in roots:
        if not root.is_dir(): raise SystemExit('Missing data folder '+str(root))
        for p in sorted(root.rglob('data.csv')):
            result.append((str(p.parent),lambda n,p=p.parent:(p/n).open('rb')))
        for p in sorted(root.rglob('*.zip')):
            try:
                z=zipfile.ZipFile(p)
                for n in z.namelist():
                    if n=='data.csv' or n.endswith('/data.csv'):
                        prefix=n[:-8]
                        result.append((str(p)+'/'+prefix,lambda name,z=z,prefix=prefix:z.open(prefix+name)))
            except Exception as e: print('Archive skipped',p,e)
    return result


def outline_masks(read,images):
    ft=csv_read(read,'visometra/fourier.csv')
    by_image={}
    for (name,region,path),g in ft.groupby(['image','region_id','path_id'],dropna=False):
        spec=np.zeros(256,np.complex64)
        freq=g.frequency.to_numpy().astype(int)
        valid=(freq>=-128)&(freq<128)
        spec[freq[valid]%256]=g.real.to_numpy()[valid]+1j*g.imaginary.to_numpy()[valid]
        xy=np.fft.ifft(spec)*256
        by_image.setdefault(str(name),[]).append(xy)
    masks=[]
    for name in images:
        canvas=Image.new('L',(IMG_W,IMG_H),0)
        draw=ImageDraw.Draw(canvas)
        for curve in by_image.get(str(name),[]):
            pts=[(float(np.clip(x.real*IMG_W/1920,0,IMG_W-1)),
                  float(np.clip(x.imag*IMG_H/1080,0,IMG_H-1))) for x in curve
                 if np.isfinite(x.real) and np.isfinite(x.imag)]
            if len(pts)>1: draw.line(pts,fill=255,width=1)
        canvas=canvas.resize((MASK_W,MASK_H),Image.Resampling.NEAREST)
        masks.append(np.asarray(canvas,dtype=np.uint8))
    return masks


def load_episode(name,read):
    d=episode_data(read,name)
    masks=outline_masks(read,d.image.tolist())
    rgb=[]; keep=[]
    for i,relative in enumerate(d.image):
        try:
            with read(str(relative)) as f:
                im=Image.open(f).convert('RGB').resize((IMG_W,IMG_H),Image.Resampling.BILINEAR)
            rgb.append(np.asarray(im,dtype=np.uint8));keep.append(i)
        except Exception:
            pass
    if len(keep)<20: raise ValueError('too few readable RGB frames')
    d=d.iloc[keep].reset_index(drop=True)
    rgb=np.stack(rgb)
    masks=np.stack([masks[i] for i in keep])
    if not np.any(masks): raise ValueError('no Fourier outlines')
    return dict(name=name,data=d,rgb=rgb,masks=masks)


def nearest_index(times,target):
    j=int(np.searchsorted(times,target))
    if j<=0:return 0
    if j>=len(times):return len(times)-1
    return j-1 if target-times[j-1]<=times[j]-target else j


class WindowSet(Dataset):
    def __init__(self,episodes,indices):
        self.episodes=episodes;self.rows=[]
        for ei,ep in enumerate(episodes):
            if ei not in indices:continue
            d=ep['data'];times=d.sim_time_s.to_numpy()
            anchors=np.arange(times[0]+.8,times[-1]-1.0,.4)
            for a in anchors:
                i=nearest_index(times,a)
                past=[nearest_index(times,times[i]-q) for q in HISTORY_SEC]
                future=[nearest_index(times,times[i]+q) for q in HORIZONS]
                if any(times[j]<=times[i] for j in future) or len(set(future))<3:continue
                ha=[]
                for k,idx in enumerate(past):
                    dt=0. if k==0 else max(0.,times[idx]-times[past[k-1]])
                    ha.append([d.u_left.iloc[idx],d.u_right.iloc[idx],min(dt,1.)])
                fa=[]
                for j,h in zip(future,HORIZONS):
                    lo=np.searchsorted(times,times[i],side='left');hi=np.searchsorted(times,times[j],side='right')
                    fa.append([float(d.u_left.iloc[lo:hi].mean()),float(d.u_right.iloc[lo:hi].mean()),float(h)])
                self.rows.append((ei,past,future,np.asarray(ha,np.float32),np.asarray(fa,np.float32)))
    def __len__(self):return len(self.rows)
    def __getitem__(self,n):
        ei,past,future,ha,fa=self.rows[n];ep=self.episodes[ei]
        rgb=torch.from_numpy(ep['rgb'][past].copy()).permute(0,3,1,2).float()/255.
        rgb=(rgb-.5)/.5
        outline=torch.from_numpy(ep['masks'][past].copy()).float()[:,None]/255.
        target=torch.from_numpy(ep['masks'][future].copy()).float()[:,None]/255.
        return rgb,outline,torch.from_numpy(ha),torch.from_numpy(fa),target


class ConvBlock(nn.Module):
    def __init__(self,cin,cout,stride=1):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(cin,cout,3,stride,1,bias=False),
            nn.BatchNorm2d(cout),nn.ReLU(inplace=True),
            nn.Conv2d(cout,cout,3,1,1,bias=False),nn.BatchNorm2d(cout),nn.ReLU(inplace=True))
    def forward(self,x):return self.net(x)


class ImageOutlineNet(nn.Module):
    """Spatial U-Net decoder with a persistence residual and optional cross-attention."""
    def __init__(self,attention=False):
        super().__init__();self.attention=attention
        self.e1=ConvBlock(4,32,2)
        self.e2=ConvBlock(32,64,2)
        self.e3=ConvBlock(64,96,2)
        self.e4=ConvBlock(96,128,2)
        if attention:
            self.contour_tokens=nn.Conv2d(1,96,8,8,padding=(4,0))
            self.cross=nn.MultiheadAttention(96,4,batch_first=True)
            self.cross_norm=nn.LayerNorm(96)
        self.time_enc=nn.Sequential(nn.Conv2d(4,16,5,2,2),nn.ReLU(),
            nn.Conv2d(16,32,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
        self.temporal=nn.GRU(35,64,batch_first=True)
        self.context=nn.Sequential(nn.Linear(67,128),nn.ReLU())
        self.d3=ConvBlock(128+96,96)
        self.d2=ConvBlock(96+64,64)
        self.d1=ConvBlock(64+32,32)
        self.out=nn.Conv2d(32,1,1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)

    def forward(self,rgb,outline,hist_action,future_action):
        b,t=rgb.shape[:2]
        flat_rgb=rgb.reshape(b*t,3,IMG_H,IMG_W)
        flat_outline=outline.reshape(b*t,1,MASK_H,MASK_W)
        up_outline=nn.functional.interpolate(flat_outline,size=(IMG_H,IMG_W),mode='nearest')
        e1=self.e1(torch.cat([flat_rgb,up_outline],dim=1))
        e2=self.e2(e1);e3=self.e3(e2);e4=self.e4(e3)
        if self.attention:
            q=self.contour_tokens(up_outline).flatten(2).transpose(1,2)
            kv=e3.flatten(2).transpose(1,2)
            attended,_=self.cross(q,kv,kv,need_weights=False)
            e3=e3+self.cross_norm(attended+q).transpose(1,2).reshape(b*t,96,12,20)
            e4=self.e4(e3)
        temporal_features=self.time_enc(torch.cat([flat_rgb,up_outline],dim=1))
        temporal_features=temporal_features.reshape(b,t,32)
        z=torch.cat([temporal_features,hist_action],dim=-1)
        _,state=self.temporal(z);hidden=state[-1]
        current=outline[:,-1]
        outputs=[]
        for k in range(future_action.shape[1]):
            ctx=self.context(torch.cat([hidden,future_action[:,k]],dim=-1)).reshape(b,128,1,1)
            bottleneck=e4.reshape(b,t,128,6,10)[:,-1]+ctx
            u=nn.functional.interpolate(bottleneck,size=(12,20),mode='bilinear',align_corners=False)
            u=self.d3(torch.cat([u,e3.reshape(b,t,96,12,20)[:,-1]],dim=1))
            u=nn.functional.interpolate(u,size=(23,40),mode='bilinear',align_corners=False)
            u=self.d2(torch.cat([u,e2.reshape(b,t,64,23,40)[:,-1]],dim=1))
            u=nn.functional.interpolate(u,size=(45,80),mode='bilinear',align_corners=False)
            u=self.d1(torch.cat([u,e1.reshape(b,t,32,45,80)[:,-1]],dim=1))
            delta=self.out(u)
            base_mask=nn.functional.interpolate(current,size=(MASK_H,MASK_W),mode='nearest')
            base_logits=torch.where(base_mask>.5,2.,-2.)
            outputs.append(base_logits+delta)
        return torch.stack(outputs,dim=1)


def loss_fn(logits,target):
    # Balanced per-pixel BCE plus overlap loss for thin outlines.
    pos=target.sum((1,2,3,4),keepdim=True);neg=target.numel()/target.shape[0]-pos
    weight=(neg/(pos+1)).clamp(1,20)
    bce=nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none')
    bce=(bce*torch.where(target>0,weight,torch.ones_like(target))).mean()
    prob=logits.sigmoid()
    inter=(prob*target).sum((2,3,4));den=prob.sum((2,3,4))+target.sum((2,3,4))
    dice=1-(2*inter+1)/(den+1)
    return bce+dice.mean()


@torch.no_grad()
def evaluate(model,loader,device):
    model.eval();rows=[]
    for rgb,outline,ha,fa,target in loader:
        rgb=rgb.to(device);outline=outline.to(device);ha=ha.to(device);fa=fa.to(device);target=target.to(device)
        prob=model(rgb,outline,ha,fa).sigmoid()
        for k,h in enumerate(HORIZONS):
            pred=prob[:,k]>.5;truth=target[:,k]>.5;persist=outline[:,-1]>.5
            def iou(a,b):
                inter=(a&b).sum((1,2,3)).float();union=(a|b).sum((1,2,3)).float()
                return ((inter+1)/(union+1)).mean().item()
            rows.append(dict(horizon_s=float(h),iou=iou(pred,truth),
                             persistence_iou=iou(persist,truth),
                             pixel_mae=(pred.float()-truth.float()).abs().mean().item()))
    if not rows:return {}
    return pd.DataFrame(rows).groupby('horizon_s').mean().to_dict('index')


def train_variant(name,attention,train_loader,val_loader,test_loader,device,out,epochs):
    model=ImageOutlineNet(attention).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    best=float('inf');best_state=None;history=[]
    for epoch in range(1,epochs+1):
        model.train();ls=[]
        for rgb,o,ha,fa,y in train_loader:
            rgb=rgb.to(device);o=o.to(device);ha=ha.to(device);fa=fa.to(device);y=y.to(device)
            opt.zero_grad(set_to_none=True);logits=model(rgb,o,ha,fa);loss=loss_fn(logits,y)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();ls.append(loss.item())
        val=evaluate(model,val_loader,device)
        score=float(np.mean([1-val[h]['iou'] for h in val]))
        history.append(dict(epoch=epoch,train_loss=np.mean(ls),validation_loss=score))
        print(f'{name} epoch {epoch}/{epochs} train {np.mean(ls):.4f} val_loss {score:.4f}',flush=True)
        if score<best:
            best=score;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state);model.eval()
    pd.DataFrame(history).to_csv(out/(name+'_training.csv'),index=False)
    torch.save(best_state,out/(name+'_model.pt'))
    return model,best


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('roots',nargs='*',type=Path,default=[Path(r'C:\world model'),Path(r'C:\world model1'),Path(r'C:\world models')])
    ap.add_argument('--epochs',type=int,default=12);ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    device='cuda' if torch.cuda.is_available() else 'cpu';print('Device',device)
    out=Path.cwd()/('v10_image_outline_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir()
    loaded=[];seen=set()
    for n,(label,read) in enumerate(discover(args.roots),1):
        print(f'Load {n} {label}',flush=True)
        try:
            ep=load_episode(label,read)
            values=ep['data'][['sim_time_s','gt_x_m','gt_y_m','gt_yaw_deg']].to_numpy(float)
            sig=hashlib.sha256(values.tobytes()).hexdigest()
            if sig in seen:print('Duplicate skipped');continue
            seen.add(sig);loaded.append(ep)
            print('  frames',len(ep['data']),'RGB and contours loaded')
        except Exception as exc:print('  skipped',exc)
    if len(loaded)<10:raise SystemExit('Need at least 10 compatible episodes')
    order=np.random.permutation(len(loaded));n=len(order)
    ntest=max(2,int(round(.15*n)));nval=max(2,int(round(.15*n)))
    test_ids=set(order[:ntest]);val_ids=set(order[ntest:ntest+nval]);train_ids=set(order[ntest+nval:])
    train=WindowSet(loaded,train_ids);val=WindowSet(loaded,val_ids);test=WindowSet(loaded,test_ids)
    if not len(train) or not len(val) or not len(test):raise SystemExit('Too few windows. Check episode lengths.')
    print(f'Episodes train/validation/test {len(train_ids)}/{len(val_ids)}/{len(test_ids)}; windows {len(train)}/{len(val)}/{len(test)}')
    (out/'split.json').write_text(json.dumps(dict(train=[loaded[i]['name'] for i in sorted(train_ids)],
        validation=[loaded[i]['name'] for i in sorted(val_ids)],test=[loaded[i]['name'] for i in sorted(test_ids)],
        image_size=[IMG_W,IMG_H],mask_size=[MASK_W,MASK_H],history_sec=HISTORY_SEC.tolist(),
        horizons_sec=HORIZONS.tolist(),seed=args.seed),indent=2))
    train_loader=DataLoader(train,batch_size=args.batch_size,shuffle=True,num_workers=0,pin_memory=device=='cuda')
    val_loader=DataLoader(val,batch_size=args.batch_size,shuffle=False,num_workers=0)
    test_loader=DataLoader(test,batch_size=args.batch_size,shuffle=False,num_workers=0)
    results=[]
    for name,att in [('concat',False),('cross_attention',True)]:
        model,best=train_variant(name,att,train_loader,val_loader,test_loader,device,out,args.epochs)
        validation=evaluate(model,val_loader,device);results.append(dict(model=name,best_val_loss=best,val=validation))
        print(name,'validation',validation)
    chosen=min(results,key=lambda x:x['best_val_loss'])
    model=ImageOutlineNet(chosen['model']=='cross_attention').to(device)
    model.load_state_dict(torch.load(out/(chosen['model']+'_model.pt'),map_location=device,weights_only=True))
    test_metrics=evaluate(model,test_loader,device)
    (out/'results.json').write_text(json.dumps(dict(selected=chosen['model'],validation=results,test=test_metrics),indent=2))
    print('Selected using validation only:',chosen['model'])
    print('Held-out test metrics',test_metrics)
    print('Persistence IoU is a simple baseline. Higher IoU is better.')
    print('Output',out.resolve())


if __name__=='__main__':main()
