"""V19C | 160 vs 320 output-resolution ablation on frozen V16 features in the V17 cache.
Run beside dwd_v19a.py and dwd_v17_future_warp.py. Development data only.
Known command plans, static camera calibration, flat road. No external test.
"""
import argparse, json, os
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.spatial import cKDTree
import dwd_v19a as audit
import dwd_v17_future_warp as warp

METHODS = ('direct160','direct320')
RUN = 'v17_future_warp_20261214_232312_632935'
block = warp.v16.block


def priors(masks, past, future, cam, trajectory):
    """Project past cells only. Future locations use integrated wheel commands."""
    _, h, w = masks.shape
    out = np.zeros((*future.shape,h,w),np.uint8)
    if cam is None:
        return out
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
        world = np.concatenate([points[j] for j in history])
        for k,j in enumerate(future[i]):
            local = (world-pos[j])*np.exp(-1j*theta[j])-offset
            local = local[(local.real>.05)&(local.real<100)]
            x = (cx-fx*local.imag/local.real)*w/fw
            y = (cy+fy*(height-plane)/local.real)*h/fh
            ok = (x>=0)&(x<w)&(y>=0)&(y<h)
            out[i,k,y[ok].astype(int),x[ok].astype(int)] = 1
    return out


def build(path,row,read,meta,past,future,legacy,enabled):
    d = audit.session(row.episode,read,row.telemetry_sha256)
    if len(d)!=len(legacy):
        raise ValueError('Frame order mismatch '+row.episode)
    cam = warp.camera(read) if enabled else None
    traj = warp.v16.v11.estimated_trajectory(d,meta['calibration_forward'],meta['calibration_turn'])
    names = d.image.astype(str).tolist()
    ids = np.unique(np.concatenate([past.ravel(),future.ravel()]))
    curves = audit.curves_for(read,{names[j] for j in ids})
    arrays = {'direct160':np.zeros((len(d),90,160),np.uint8),
              'direct320':np.zeros((len(d),180,320),np.uint8)}
    refs = set(np.unique(future)) if row.split=='validation' else set()
    for j in ids:
        lines = curves.get(names[j],[])
        fine = audit.draw(lines,160)
        check = np.asarray(fine.resize((80,45),audit.Image.Resampling.NEAREST))>0
        if not np.array_equal(check,legacy[j]>0):
            raise ValueError(f'Legacy raster mismatch {row.episode}, frame {j}')
        arrays['direct160'][j] = np.asarray(fine)>0
        arrays['direct320'][j] = np.asarray(audit.draw(lines,320))>0
        if j in refs:
            ref = audit.points(np.asarray(audit.draw(lines,1920))>0)
            arrays[f'ref{j}'] = ref.astype('f')
    for m in METHODS:
        mask = arrays[m]
        arrays[m+'_prior'] = priors(mask,past,future,cam,traj)
    tmp = path.with_suffix('.pending.npz')
    np.savez_compressed(tmp,**arrays)
    os.replace(tmp,path)


class Windows(Dataset):
    def __init__(self):
        self.episodes,self.rows = [],[]

    def add(self,row,old,features,cache,read,meta,rebuild):
        with np.load(old/'data.npz',allow_pickle=False) as a:
            past,future = a['past'],a['future']
            legacy = (a["masks"]>127).astype(np.uint8)
            enabled = bool(a['enabled'])
        n = len(past)
        if past.shape!=(n,5) or future.shape!=(n,3) or np.any(future<=past[:,-1:]):
            raise ValueError('Unexpected time windows '+row.episode)
        with np.load(features/'inputs.npz',allow_pickle=False) as a:
            data = {k:a[k] for k in ('base','grid','valid')}
            if bool(a['enabled'])!=enabled or not np.array_equal(
                    a['target'].reshape(n,3,45,80)>0,legacy[future]>0):
                raise ValueError('V16/V17 cache mismatch '+row.episode)
        key = warp.digest(past.tobytes()+future.tobytes()+legacy.tobytes())[:12]
        path = cache/f'{row.split}_{row.telemetry_sha256}_{key}.npz'
        path.parent.mkdir(parents=True,exist_ok=True)
        if rebuild or not path.exists():
            build(path,row,read,meta,past,future,legacy,enabled)
        with np.load(path,allow_pickle=False) as a:
            data.update(dict(a))
        data.update(legacy80=legacy,past=past,future=future,name=row.episode,
                    mem=np.load(features/'memory.npy',mmap_mode='r'),
                    rgb=np.load(old/'rgb.npy',mmap_mode='r'))
        if data['mem'].shape!=(n,3,24,45,80) or data['rgb'].shape!=(len(legacy),270,480,3):
            raise ValueError('Unexpected RGB or memory shape '+row.episode)
        self.rows.extend((len(self.episodes),i) for i in range(n))
        self.episodes.append(data)
        return int(enabled)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        e,i = self.rows[index]
        d = self.episodes[e]
        p,f = d['past'][i],d['future'][i]
        return (e,i,d['rgb'][p[-1]].copy(),d['mem'][i].copy(),d['grid'][i],
                d['valid'][i],d['base'][i],
                {m:(d[m][p],d[m+'_prior'][i],d[m][f]) for m in METHODS})


def shared(batch,device):
    _,_,rgb,mem,grid,valid,base,_ = batch
    rgb = rgb.to(device).permute(0,3,1,2).float()/127.5-1
    mem = mem.to(device).flatten(0,1).float()
    grid = grid.to(device).flatten(0,1).float()
    ok = valid.to(device).reshape(-1,1,45,80).float()
    moved = F.grid_sample(mem,grid,align_corners=False)*ok
    base = base.to(device).reshape(-1,1,45,80).float().tanh()
    return rgb,torch.cat([mem,moved,ok,base],1)


class Decoder(nn.Module):
    """Identical parameters for all grids. The full-size branch keeps thin edges."""
    def __init__(self):
        super().__init__()
        self.rgb = nn.Sequential(block(3,12,3),block(12,12))
        self.context = nn.Sequential(block(50,32),block(32,16))
        self.edge = nn.Sequential(block(18,16),block(16,16))
        self.decode = nn.Sequential(block(32,24),block(24,12),nn.Conv2d(12,1,1))

    def forward(self,rgb,context,hist,prior):
        b,_,h,w = hist.shape
        visual = F.adaptive_avg_pool2d(self.rgb(rgb),(h,w))
        skip = torch.cat([visual,hist],1).repeat_interleave(3,0)
        edge = self.edge(torch.cat([skip,prior.reshape(-1,1,h,w)],1))
        coarse = F.interpolate(self.context(context),(h,w),mode='bilinear',align_corners=False)
        return self.decode(torch.cat([edge,coarse],1)).reshape(b,3,1,h,w)


@torch.no_grad()
def evaluate(models,loader,device,out):
    for model in models.values():
        model.eval()
    rows = []
    for step,batch in enumerate(loader,1):
        rgb,ctx = shared(batch,device)
        predictions = {}
        for m,model in models.items():
            hist,prior,_ = batch[-1][m]
            z = model(rgb,ctx,hist.to(device).float(),prior.to(device).float())
            if not torch.isfinite(z).all():
                raise ValueError('Nonfinite validation logits')
            predictions[m] = (z[:,:,0]>0).cpu().numpy()
        for b,(ei,i) in enumerate(zip(batch[0].tolist(),batch[1].tolist())):
            d = loader.dataset.episodes[ei]
            for k,j in enumerate(d['future'][i]):
                ref = d[f'ref{j}']
                if not len(ref):
                    continue
                tree = cKDTree(ref)
                for m in METHODS:
                    pred = predictions[m][b,k]
                    gt = d[m][j].astype(bool)
                    union = (pred|gt).sum()
                    stats = audit.measure(pred,ref,tree)
                    rows.append(dict(episode=d['name'],window=i,frame=int(j),method=m,
                                     horizon_s=warp.HORIZONS[k],
                                     native_iou=(pred & gt).sum()/union if union else 1.,**stats))
        if step%40==0 or step==len(loader):
            print(f'HD evaluation {step}/{len(loader)}',flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out/'window_metrics.csv',index=False)
    cols = ['f1_24','f1_12','precision_24','coverage_24','chamfer_hd_px',
            'gap95_hd_px','empty_prediction','native_iou']
    ep = df.groupby(['episode','method','horizon_s'])[cols].mean()
    ep.to_csv(out/'episodes.csv')
    summary = ep.groupby(['method','horizon_s']).mean()
    summary.to_csv(out/'summary.csv')
    print('Development only | native IoU uses different targets. Compare HD F1 and Chamfer.')
    print(summary.round(4).to_string())
    pairs = []
    for a,b in zip(METHODS,METHODS[1:]):
        delta = ep.xs(b,level='method')-ep.xs(a,level='method')
        for h in (*warp.HORIZONS,'macro'):
            q = delta.groupby('episode').mean() if h=='macro' else delta.xs(h,level='horizon_s')
            x = q.f1_24.to_numpy()
            boots = np.random.default_rng(42).choice(x,(10000,len(x))).mean(1)
            lo,hi = np.quantile(boots,[.025,.975])
            pairs.append(dict(before=a,after=b,horizon=h,episodes=len(q),gain_f1_24=x.mean(),
                              wins=int((x>0).sum()),low=lo,high=hi,gain_f1_12=q.f1_12.mean(),
                              chamfer_reduction_px=-q.chamfer_hd_px.mean()))
    result = pd.DataFrame(pairs)
    result.to_csv(out/'paired.csv',index=False)
    print('Positive gains and reductions favor the later method. Descriptive episode bootstrap.')
    print(result.round(5).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path(RUN))
    parser.add_argument('--epochs',type=int,default=4)
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--rebuild',action='store_true',help='Rebuild only V19C mask and prior caches')
    parser.add_argument('--resume',type=Path,help='Continue a V19C run directory from its last full epoch')
    args = parser.parse_args()
    if args.epochs<1 or args.batch_size<1:
        parser.error('Epochs and batch size must be positive')
    cfg = json.loads((args.run/'config.json').read_text())
    v16 = Path(cfg['v16_run'])
    cfg16 = json.loads((v16/'config.json').read_text())
    raw = (Path(cfg16['v14'])/'run_metadata.json').read_bytes()
    meta = json.loads(raw)
    ctrl = (Path(cfg16['v15_run'])/'control.pt').read_bytes()
    if warp.digest(ctrl)!=cfg16['control_sha256']:
        raise ValueError('Changed V15 control')
    source = Path(cfg.get('v16_cache') or cfg16['cache'])/warp.digest(ctrl+raw+b'v16a')[:16]
    features = Path(cfg['cache'])/cfg['feature_key']
    split = pd.read_csv(args.run/'episode_split.csv')
    if (split.telemetry_sha256.duplicated().any() or split.episode.duplicated().any()
            or set(split.split)!={'train','validation'}):
        raise ValueError('Invalid development split')
    settings = dict(experiment='V19C direct160 vs direct320',methods=list(METHODS),
                    feature_key=cfg['feature_key'],split_sha=warp.digest((args.run/'episode_split.csv').read_bytes()),
                    seed=args.seed,batch_size=args.batch_size,epochs=args.epochs,
                    source_run=str(args.run.resolve()),threshold=.5,primary='macro f1_24')
    out = args.resume or Path('v19c_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    if args.resume:
        if json.loads((out/'config.json').read_text())!=settings:
            raise ValueError('Use original arguments when resuming')
    else:
        out.mkdir()
        (out/'config.json').write_text(json.dumps(settings,indent=2))
        split.to_csv(out/'episode_split.csv',index=False)
    print('Output',out.resolve(),flush=True)
    cache = Path('dataset_cache/v19c_01')/cfg['feature_key']
    cache.mkdir(parents=True,exist_ok=True)
    readers = dict(audit.V.discover([Path(r) for r in meta['training_roots']]))
    sets = {s:Windows() for s in ('train','validation')}
    enabled = 0
    for i,r in enumerate(split.itertuples(index=False),1):
        print(f'Preparing {i}/{len(split)} {r.split} {Path(r.episode).name}',flush=True)
        sig = r.telemetry_sha256
        enabled += sets[r.split].add(r,source/sig,features/sig,cache,readers[r.episode],meta,args.rebuild)
    for s,data in sets.items():
        print(s,len(data.episodes),'episodes',len(data),'windows')
        if len(data)!=meta[s+'_windows'] or len(data.episodes)!=meta[s+'_episodes']:
            raise ValueError('Development manifest differs from V14')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Geometry enabled',enabled,'/',len(split),'| device',device,flush=True)
    models,opts = {},{}
    for m in METHODS:
        torch.manual_seed(args.seed)
        models[m] = Decoder().to(device)
        opts[m] = torch.optim.AdamW(models[m].parameters(),lr=.001,weight_decay=.0001)
    start,history = 0,[]
    if args.resume:
        state = torch.load(out/'last.pt',map_location='cpu',weights_only=True)
        start,history = state['epoch'],state['history']
        for m in METHODS:
            models[m].load_state_dict(state['models'][m])
            opts[m].load_state_dict(state['opts'][m])
    for epoch in range(start+1,args.epochs+1):
        loader = DataLoader(sets['train'],batch_size=args.batch_size,shuffle=True,
                            generator=torch.Generator().manual_seed(args.seed+epoch))
        sums = dict.fromkeys(METHODS,0.)
        for step,batch in enumerate(loader,1):
            rgb,ctx = shared(batch,device)
            for m in METHODS:
                hist,prior,target = [t.to(device).float() for t in batch[-1][m]]
                opts[m].zero_grad(set_to_none=True)
                logits = models[m](rgb,ctx,hist,prior)
                loss = warp.v16.v11.hybrid_loss(logits,target.unsqueeze(2))
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite loss '+m)
                loss.backward()
                nn.utils.clip_grad_norm_(models[m].parameters(),2.)
                opts[m].step()
                sums[m] += loss.item()*len(rgb)
            if step%250==0 or step==len(loader):
                print(f'Epoch {epoch}/{args.epochs} | {step}/{len(loader)}',flush=True)
        history.append(dict(epoch=epoch,**{m:sums[m]/len(sets['train']) for m in METHODS}))
        print('Train losses',history[-1],flush=True)
        torch.save(dict(epoch=epoch,history=history,models={m:v.state_dict() for m,v in models.items()},
                        opts={m:v.state_dict() for m,v in opts.items()}),out/'pending.pt')
        os.replace(out/'pending.pt',out/'last.pt')
        pd.DataFrame(history).to_csv(out/'training.csv',index=False)
    evaluate(models,DataLoader(sets['validation'],batch_size=args.batch_size),device,out)
    print('Saved',out.resolve())


if __name__=='__main__':
    main()
