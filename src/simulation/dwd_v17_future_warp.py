"""V17: frozen V16 + a gated correction trained on projected spatial memory.
Run beside dwd_v16_spatial.py in Dreams-Within-Dreams. Development data only.
Assumes known wheel command plans and fixed level camera/flat ground calibration.
The projection mask denotes geometric support, not object occlusion.
"""
import argparse
import copy
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import dwd_v16_spatial as v16

H, W = 45, 80
HORIZONS = (.2, .5, 1.)
DEFAULT_RUN = 'v16_spatial_20261214_211657_585461'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def camera(read):
    # Same flat-plane convention as V16. Only static calibration is used here.
    with read('data.csv') as f:
        frames = pd.read_csv(f, usecols=['image','sim_time_s'], encoding='utf-8-sig')
    first = frames.dropna().sort_values('sim_time_s').image.iloc[0]
    with read('depth/frames/'+Path(str(first)).name+'.json') as f:
        c = json.load(f)['camera']
    with read('depth/image-samples.csv') as f:
        y = pd.read_csv(f,usecols=['world_y_m'],encoding='utf-8-sig').world_y_m.to_numpy(float)
    if (not len(y) or not np.isfinite(y).all() or np.ptp(y)>.001
            or any(c.get('D',[])) or any(c.get('mount_yaw_pitch_roll_deg',[]))):
        raise ValueError('Camera or plane disagrees with enabled V16 geometry')
    return (c['width'],c['height'],c['fx'],c['fy'],c['cx'],c['cy'],
            *c['mount_body_xyz_m'],float(np.median(y)))


def future_grid(actions,lengths,cam,meta):
    """For a future pixel, find its sampling position in current camera memory.
    Commands are left/right, dt, elapsed. All motion is relative to the anchor.
    No future images, recorded poses or future boundary labels enter the warp.
    """
    n = len(actions)
    grid = np.zeros((n,3,H,W,2),np.float32)
    valid = np.zeros((n,3,1,H,W),np.uint8)
    if cam is None:
        return grid,valid
    fw,fh,fx,fy,cx,cy,mf,ml,height,plane = cam
    h = height-plane
    if h<=0 or fx<=0 or fy<=0:
        raise ValueError('Invalid ground-plane calibration')
    a,b = meta['calibration_forward']
    c,d = meta['calibration_turn']
    y,x = np.mgrid[:H,:W]
    u,v = (x+.5)*fw/W,(y+.5)*fh/H
    z = fy*h/np.maximum(v-cy,1e-8)
    ground = (v>cy)&(z>.05)&(z<100)
    ray = z*(1-1j*(u-cx)/fx)
    offset = complex(mf,ml)
    for i in range(n):
        for k in range(3):
            left,right,dt,_ = actions[i,k,:int(lengths[i,k])].astype(float).T
            if not len(dt) or np.any(dt<=0) or not np.isfinite([left,right,dt]).all():
                raise ValueError('Invalid wheel commands or interval')
            yaw = (c*(right-left)+d)*dt
            angle = np.cumsum(yaw)
            speed = a*(left+right)/2+b
            pos = np.sum(speed*dt*np.exp(1j*(angle-.5*yaw)))
            # Transform future ground points into the anchor camera coordinates.
            local = pos + (ray+offset)*np.exp(1j*angle[-1])-offset
            depth = np.maximum(local.real,.05)
            sx = (cx-fx*local.imag/depth)/fw
            sy = (cy+fy*h/depth)/fh
            ok = (ground & (local.real>.05) & (local.real<100)
                  & (sx>=.5/W) & (sx<=1-.5/W) & (sy>=.5/H) & (sy<=1-.5/H))
            grid[i,k,ok] = np.stack((2*sx[ok]-1,2*sy[ok]-1),axis=-1)
            valid[i,k,0] = ok
    return grid,valid


@torch.no_grad()
def prepare(folder,old,name,read,model,meta,device,batch_size):
    dataset = v16.Windows()
    enabled = dataset.add(old,name)
    data = dataset.items[0]
    cam = camera(read) if enabled else None
    grid,valid = future_grid(data['actions'],data['lengths'],cam,meta)
    folder.mkdir(parents=True,exist_ok=True)
    # Capture the action-modulated ConvGRU memory before V16's decoder.
    states = []
    def capture(module,inputs):
        if inputs[0].shape[1]!=51:
            raise RuntimeError('Unexpected V16 decoder layout')
        states.append(inputs[0][:,:24].reshape(-1,3,24,H,W).half().cpu().numpy())
    hook = model.decoder.register_forward_pre_hook(capture)
    logits,targets = [],[]
    try:
        for batch in DataLoader(dataset,batch_size=batch_size,collate_fn=v16.collate):
            *inputs,target,_ = batch
            logits.append(model(*(x.to(device) for x in inputs)).cpu().numpy())
            targets.append(target.numpy())
    finally:
        hook.remove()
    mem = np.concatenate(states)
    z = np.concatenate(logits)
    if not np.isfinite(mem).all() or not np.isfinite(z).all():
        raise ValueError('Nonfinite V16 features for '+name)
    np.save(folder/'pending.npy',mem)
    np.savez(folder/'pending.npz',grid=grid,valid=valid,base=z,
             target=np.concatenate(targets),enabled=int(enabled))
    os.replace(folder/'pending.npy',folder/'memory.npy')
    os.replace(folder/'pending.npz',folder/'inputs.npz')


class Features(Dataset):
    def __init__(self):
        self.names,self.data,self.rows = [],[],[]

    def add(self,folder,name):
        with np.load(folder/'inputs.npz',allow_pickle=False) as f:
            data = dict(f)
        data['memory'] = np.load(folder/'memory.npy',mmap_mode='r')
        n = len(data['base'])
        if data['memory'].shape!=(n,3,24,H,W) or not n:
            raise ValueError('Incomplete cached features for '+name)
        self.rows.extend((len(self.names),j) for j in range(n))
        self.names.append(name)
        self.data.append(data)
        return int(data['enabled'])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        ei,j = self.rows[i]
        d = self.data[ei]
        return (d['memory'][j].copy(),d['grid'][j],d['valid'][j],
                d['base'][j],d['target'][j],ei)


class Correction(nn.Module):
    """Both variants see identical support, logit, horizon and channel count."""
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(v16.block(27,32),v16.block(32,16),nn.Conv2d(16,2,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer('times',torch.tensor(HORIZONS).float().view(1,3,1,1,1))

    def forward(self,memory,grid,valid,base,warp=True):
        x = memory.flatten(0,1).float()
        if warp:
            x = F.grid_sample(x,grid.flatten(0,1),mode='bilinear',align_corners=False)
        mask = valid.flatten(0,1).float()
        logits = base.flatten(0,1)
        horizon = self.times.expand_as(base).flatten(0,1)
        delta,gate = self.head(torch.cat([x*mask,mask,logits.tanh(),horizon],1)).chunk(2,1)
        return (logits+mask*gate.sigmoid()*delta).reshape_as(base)


def unpack(batch,device):
    mem,grid,valid,base,target,idx = batch
    return tuple(x.to(device) for x in (mem,grid,valid,base)),target.to(device).float().unsqueeze(2)/255,idx


@torch.no_grad()
def evaluate(heads,loader,device):
    for head in heads.values():
        head.eval()
    records = []
    for batch in loader:
        inputs,y,ids = unpack(batch,device)
        truth = y>.5
        outputs = {'v16':inputs[-1]}
        for label,model in heads.items():
            outputs[label] = model(*inputs,warp=(label=='v17'))
        metrics = {}
        for label,prediction in outputs.items():
            if not torch.isfinite(prediction).all():
                raise ValueError('Nonfinite '+label+' validation logits')
            pred = prediction>0
            dims = (2,3,4)
            metrics[label+'_iou'] = (((pred&truth).sum(dims)+1)/((pred|truth).sum(dims)+1)).cpu().numpy()
            metrics[label+'_mae'] = (pred!=truth).float().mean(dims).cpu().numpy()
        metrics['valid_fraction'] = inputs[2].float().mean((2,3,4)).cpu().numpy()
        for i,ei in enumerate(ids.tolist()):
            for k,h in enumerate(HORIZONS):
                records.append(dict(episode=loader.dataset.names[ei],horizon_s=h,
                                    **{key:float(m[i,k]) for key,m in metrics.items()}))
    return pd.DataFrame(records).groupby(['episode','horizon_s'],as_index=False).mean(numeric_only=True)


def compare(detail):
    results = []
    for h,group in detail.groupby('horizon_s'):
        row = dict(horizon_s=h,episodes=len(group),**group.mean(numeric_only=True).drop('horizon_s').to_dict())
        for reference in ('v16','unwarped'):
            gain = group.v17_iou-group[reference+'_iou']
            lo,hi = v16.exp.eval11.paired_bootstrap(gain.to_numpy(),seed=117)
            row.update({f'gain_vs_{reference}':gain.mean(),f'wins_vs_{reference}':int((gain>0).sum()),
                        f'low_vs_{reference}':lo,f'high_vs_{reference}':hi})
        results.append(row)
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v16-run',type=Path,default=Path(DEFAULT_RUN))
    parser.add_argument('--cache',type=Path,default=Path('dataset_cache/v17'))
    parser.add_argument('--v16-cache',type=Path)
    parser.add_argument('--epochs',type=int,default=6)
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--rebuild',action='store_true',help='Refresh V17 features from the V16 cache')
    args = parser.parse_args()
    if args.epochs<1 or args.batch_size<1:
        parser.error('Use positive values for epochs and batch size')
    run = args.v16_run
    if not (run/'spatial.pt').is_file():
        parser.error('Supply --v16-run with the completed V16 folder containing spatial.pt')
    cfg = json.loads((run/'config.json').read_text())
    v14 = Path(cfg['v14'])
    meta_bytes = (v14/'run_metadata.json').read_bytes()
    meta = json.loads(meta_bytes)
    control = (Path(cfg['v15_run'])/'control.pt').read_bytes()
    if digest(control)!=cfg['control_sha256']:
        raise ValueError('V15 control checkpoint differs from the one used for V16')
    split = pd.read_csv(run/'episode_split.csv')
    if split.telemetry_sha256.duplicated().any() or split.episode.duplicated().any() or set(split.split)!={'train','validation'}:
        raise ValueError('Invalid V16 development split')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Device',device,'| frozen V16',run,'| development only',flush=True)
    key = digest(control+meta_bytes+b'v16a')[:16]
    source = (args.v16_cache or Path(cfg['cache']))/key
    weights = digest((run/'spatial.pt').read_bytes())
    feature_key = digest((key+weights+str(cfg['width'])+str(cfg['no_align'])+'v17_01').encode())[:20]
    cache = args.cache/feature_key
    model = v16.Spatial(int(cfg['width']),not cfg['no_align'])
    model.load_state_dict(torch.load(run/'spatial.pt',map_location='cpu',weights_only=True))
    model.requires_grad_(False).to(device).eval()
    sets = {'train':Features(),'validation':Features()}
    readers = None
    enabled = 0
    for n,row in enumerate(split.itertuples(index=False),1):
        old,folder = source/row.telemetry_sha256,cache/row.telemetry_sha256
        hit = all((folder/p).is_file() for p in ('inputs.npz','memory.npy')) and not args.rebuild
        if not hit:
            if not all((old/p).is_file() for p in ('data.npz','rgb.npy')):
                raise FileNotFoundError('Missing V16 development cache at '+str(old)+
                    '. Use --v16-cache with the original dataset_cache/v16 path.')
            if readers is None:
                readers = dict(v16.v10.discover([Path(r) for r in meta['training_roots']]))
            if row.episode not in readers:
                raise FileNotFoundError('Missing original camera metadata for '+row.episode)
            if (folder/'inputs.npz').exists():
                (folder/'inputs.npz').unlink()
            print(f'Preparing frozen features {n}/{len(split)} | {row.split}',flush=True)
            prepare(folder,old,row.episode,readers[row.episode],model,meta,device,args.batch_size)
        elif n%20==0 or n==len(split):
            print(f'Cached {n}/{len(split)}',flush=True)
        enabled += sets[row.split].add(folder,row.episode)
    del model
    print('Geometry enabled',enabled,'/',len(split))
    if enabled!=cfg['geometry_enabled']:
        raise RuntimeError('Geometry coverage differs from saved V16 run')
    for role,dataset in sets.items():
        print(role,len(dataset.names),'episodes',len(dataset),'windows',flush=True)
        if len(dataset)!=meta[role+'_windows'] or len(dataset.names)!=meta[role+'_episodes']:
            raise ValueError('Window or episode mismatch in '+role)
        if not any(d['valid'].any() for d in dataset.data):
            raise ValueError('No valid projections in '+role)

    out = Path('v17_future_warp_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Output',out.resolve(),flush=True)
    config = dict(vars(args),v16_sha256=weights,feature_key=feature_key,geometry_enabled=enabled,
                  selection='Best 1 s validation IoU for each head, including frozen epoch 0',
                  task='Planned command conditioned forecasting, V16 development split only')
    (out/'config.json').write_text(json.dumps(config,default=str,indent=2))
    split.to_csv(out/'episode_split.csv',index=False)
    torch.manual_seed(args.seed)
    head = Correction()
    heads = {'unwarped':copy.deepcopy(head).to(device),'v17':head.to(device)}
    optim = {k:torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=1e-4) for k,m in heads.items()}
    options = dict(batch_size=args.batch_size,num_workers=0,pin_memory=device=='cuda')
    train = DataLoader(sets['train'],shuffle=True,generator=torch.Generator().manual_seed(args.seed),**options)
    val = DataLoader(sets['validation'],**options)
    history,best,epochs = [],{},{}
    for epoch in range(args.epochs+1):
        losses = {k:[] for k in heads}
        if epoch:
            for m in heads.values():
                m.train()
            for step,batch in enumerate(train,1):
                inputs,target,_ = unpack(batch,device)
                for label,m in heads.items():
                    opt = optim[label]
                    opt.zero_grad(set_to_none=True)
                    logits = m(*inputs,warp=(label=='v17'))
                    loss = v16.v11.hybrid_loss(logits,target)
                    if not torch.isfinite(loss):
                        raise RuntimeError('Nonfinite loss for '+label)
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    losses[label].append(loss.item())
                if step%300==0:
                    print(f'Epoch {epoch} | batch {step}/{len(train)}',flush=True)
        detail = evaluate(heads,val,device)
        means = detail.groupby('horizon_s').mean(numeric_only=True)
        if epoch==0:
            saved = pd.read_csv(run/'validation_episodes.csv')
            keys = ['episode','horizon_s']
            joined = detail.merge(saved[keys+['v16_iou']],on=keys,how='outer',validate='one_to_one',
                                  suffixes=('_now','_saved'),indicator=True)
            diff = (joined.v16_iou_now-joined.v16_iou_saved).abs().max()
            print('V16 baseline',means.v16_iou.round(4).tolist(),'| max episode IoU drift',diff,flush=True)
            print('Projection coverage by horizon',means.valid_fraction.round(3).tolist(),flush=True)
            if not joined['_merge'].eq('both').all() or not np.isfinite(diff) or diff>0.0005:
                raise RuntimeError('V16 reproduction mismatch. Check cache and checkpoint before training.')
        row = {'epoch':epoch}
        for label,m in heads.items():
            scores = means[label+'_iou']
            row[label+'_loss'] = np.mean(losses[label]) if epoch else None
            for h in HORIZONS:
                row[f'{label}_{h}s'] = scores.loc[h]
            if scores.loc[1.]>best.get(label,-1):
                best[label],epochs[label] = float(scores.loc[1.]),epoch
                torch.save(m.state_dict(),out/(label+'.pt'))
            print(f'{label:9} epoch {epoch}/{args.epochs} | IoU '+
                  ' '.join(f'{s:.4f}' for s in scores)+' | best 1s %.4f'%best[label],flush=True)
        history.append(row)
        pd.DataFrame(history).to_csv(out/'training.csv',index=False)
        (out/'best.json').write_text(json.dumps(dict(epochs=epochs,iou_1s=best),indent=2))
    for label,m in heads.items():
        m.load_state_dict(torch.load(out/(label+'.pt'),map_location=device,weights_only=True))
    detail = evaluate(heads,val,device)
    summary = compare(detail)
    detail.to_csv(out/'validation_episodes.csv',index=False)
    summary.to_csv(out/'comparison.csv',index=False)
    print('Validation only | selected epochs',epochs,'| 0 means unchanged V16')
    print(summary[['horizon_s','v16_iou','unwarped_iou','v17_iou','gain_vs_v16','wins_vs_v16',
                   'gain_vs_unwarped','wins_vs_unwarped']].round(4).to_string(index=False))
    print('Positive gains favor V17. Episode bootstrap intervals are descriptive after selection.')
    print('Output',out.resolve())


if __name__=='__main__':
    main()
