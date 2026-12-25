"""V28 matched sparse history study. Frozen V24 future poses and command-aligned history."""
import copy, os
import json
import argparse, hashlib
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import dwd_v19a as audit
import dwd_v17_future_warp as warp
import dwd_v19c as v19
import dwd_v21 as v21
import dwd_v22c as motion
import dwd_v22d as v22d

from torch import nn
import torch.nn.functional as F

class History(v19.Windows):
    def __getitem__(self,index):
        item=list(super().__getitem__(index))
        e,i=item[:2]
        d=self.episodes[e]
        j=d['lookup'][i]
        seq=np.unpackbits(d['packed'][j],axis=-1)
        hist,_,target=item[-1]['direct320']
        item[-1]['direct320']=(hist,seq[-5:].max(0),target)
        item[-1]['aligned']=seq
        item[4]=d['forecast_grid'][j]
        item[5]=d['forecast_valid'][j]
        return tuple(item)

class Dual(v21.Memory):
    def __init__(self):
        super().__init__()
        self.mix=nn.Sequential(nn.Conv2d(20,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,8,1))
        self.variant='dual'

    def encode(self,seq):
        b,t,k,h,w=seq.shape
        x=self.encoder(F.max_pool2d(seq.reshape(-1,1,h,w),2))
        m=x.new_zeros(b*k,8,h//2,w//2)
        for frame in x.reshape(b,t,k,8,h//2,w//2).unbind(1):
            frame=frame.flatten(0,1)
            r,u=self.gates(torch.cat([frame,m],1)).sigmoid().chunk(2,1)
            m=m+u*(self.proposal(torch.cat([frame,r*m],1)).tanh()-m)
        return m

    def forward(self,z,seq,prior,ctx):
        recent=seq[:,-5:]
        if self.variant=='recent': return super().forward(z,recent,prior,ctx)
        b,t,k,h,w=seq.shape
        emb=self.time(torch.arange(k,device=z.device)).repeat(b,1)[:,:,None,None].expand(-1,-1,h//2,w//2)
        if self.variant=='ordered':
            m=self.encode(seq)
        else:
            short=self.encode(recent)
            long=self.encode(seq[:,:4])
            gate=self.mix(torch.cat([short,long,emb],1)).sigmoid()
            m=short+gate*(long-short)
        valid=F.interpolate(ctx[:,-2:-1],size=(h,w),mode='nearest')
        cues=torch.cat([z.flatten(0,1).clamp(-8,8)/8,prior.reshape(-1,1,h,w),valid,
                        recent.mean(1).reshape(-1,1,h,w)],1)
        raw=self.fuse(torch.cat([m,emb,F.avg_pool2d(cues,2)],1))
        delta,g=F.interpolate(raw,(h,w),mode='bilinear',align_corners=False).chunk(2,1)
        return z+(3*delta.tanh()*g.sigmoid()).reshape_as(z)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--epochs',type=int,default=4)
    ap.add_argument('--v24-run', type=Path, default=Path('v24_noise_robust_20261215_154853_330717'), help='V24 output directory containing best.pt')
    ap.add_argument('--batch-size', type=int, default=2)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if args.batch_size < 1: ap.error('Positive batch size required')
    print('Loading frozen models and development split...',flush=True)
    v24_path = args.v24_run / 'best.pt'
    if not v24_path.is_file():
        ap.error('V24 run folder must contain best.pt')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    v24_state = torch.load(v24_path, map_location='cpu', weights_only=True)
    v21_run, motion_run = Path(v24_state['v21_run']), Path(v24_state['motion_run'])
    cfg21 = motion.config(v21_run)
    v19run = Path(cfg21['v19c_run'])
    cfg19 = motion.config(v19run)
    v17run = Path(cfg19['source_run'])
    cfg17 = motion.config(v17run)
    cfg16 = motion.config(Path(cfg17['v16_run']))
    raw_meta = (Path(cfg16['v14']) / 'run_metadata.json').read_bytes()
    meta = __import__('json').loads(raw_meta)
    control = (Path(cfg16['v15_run']) / 'control.pt').read_bytes()
    if warp.digest(control) != cfg16['control_sha256']:
        raise ValueError('V15 control checkpoint changed')

    split = pd.read_csv(v17run / 'episode_split.csv')
    held_out = set(split.telemetry_sha256.astype(str))
    v19_state = torch.load(v19run / 'last.pt', map_location='cpu', weights_only=True)
    v21_state = torch.load(v21_run / 'last.pt', map_location='cpu', weights_only=True)
    original_motion = torch.load(motion_run / 'last.pt', map_location='cpu', weights_only=True)
    if Path(original_motion['source_run']).resolve() != v19run.resolve():
        raise ValueError('V22C and V24 use different V19C decoder runs')

    baseline = v19.Decoder().to(device).eval()
    baseline.load_state_dict(v19_state['models']['direct320'])
    baseline.requires_grad_(False)
    memory = v21.Memory().to(device).eval()
    memory.load_state_dict(v21_state['heads']['ordered'])
    memory.requires_grad_(False)
    new_net = motion.Motion(v24_state['odometry']['cal'].cpu().numpy()).to(device).eval()
    new_net.load_state_dict(v24_state['odometry'])

    if args.epochs<1: ap.error('Positive epochs required')
    if set(split.split)!={'train','validation'} or len(held_out)!=len(split):
        raise ValueError('Invalid development split')
    new_net.requires_grad_(False)
    source=Path(cfg16['cache'])/warp.digest(control+raw_meta+b'v16a')[:16]
    features=Path(cfg17['cache'])/cfg17['feature_key']
    cache=Path('dataset_cache/v19c_01')/cfg17['feature_key']
    readers=dict(audit.V.discover([Path(x) for x in meta['training_roots']]))
    out=Path('v28_memory_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Output',out.resolve(),device,flush=True)
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    sets={key:History() for key in ('train','validation')}
    manifest=[]
    for n,row in enumerate(split.itertuples(index=False),1):
        print('Preparing',n,'/',len(split),row.split,flush=True)
        ds=sets[row.split]
        read=readers[row.episode]
        old_cache=source/row.telemetry_sha256
        feature_cache=features/row.telemetry_sha256
        start=len(ds.rows)
        ds.add(row, old_cache, feature_cache, cache, read, meta, False)
        with np.load(old_cache/'data.npz', allow_pickle=False) as saved:
            enabled = bool(saved['enabled'])
        d = ds.episodes[-1]
        data = audit.session(row.episode, read, row.telemetry_sha256)
        cam = warp.camera(read) if enabled else None
        trajectory = warp.v16.v11.estimated_trajectory(
            data, meta['calibration_forward'], meta['calibration_turn'])
        past, future = d['past'], d['future']
        if np.any(np.diff(past,axis=1)<0):
            raise ValueError('History out of order')
        examples, intervals = motion.examples(data, past[:, -1], future)
        p, commands, idx, _ = motion.batch(examples, device)
        with torch.no_grad():
            poses = new_net(p, commands, idx, 'odometry').cpu().numpy().astype(float)
        if not np.isfinite(poses).all(): raise ValueError('Bad forecast')
        grid,valid = v22d.grids(poses,cam)

        del ds.rows[start:]
        times=data.sim_time_s.to_numpy(float)
        keep=[]
        older=[]
        for i,tail in enumerate(past):
            anchor=tail[-1]
            wanted=times[anchor]-np.array([3.8,2.8,1.8,1.2])
            if wanted[0]<times[0]-1e-6: continue
            ids=np.array([audit.V.nearest_index(times,q) for q in wanted])
            if np.max(np.abs(times[ids]-wanted))>.15 or np.any(np.diff(times[np.r_[ids,tail]])<=0): continue
            keep.append(i)
            older.append([*ids,anchor])
        manifest.append(dict(episode=row.episode,split=row.split,geometry=enabled,total=len(past),eligible=len(keep)))
        if not keep: continue
        # project uses the last frame as anchor. Remove the duplicate anchor from older history.
        recent=v22d.project(d['direct320'],past[keep],cam,trajectory,poses[keep])
        early=v22d.project(d['direct320'],np.asarray(older),cam,trajectory,poses[keep])
        if not np.array_equal(early[:,-1],recent[:,-1]): raise ValueError('Anchor mismatch')
        d.update(packed=np.concatenate([early[:,:4],recent],axis=1),
                 forecast_grid=grid[keep],forecast_valid=valid[keep],lookup={i:j for j,i in enumerate(keep)})
        ds.rows.extend((len(ds.episodes)-1,i) for i in keep)
    pd.DataFrame(manifest).to_csv(out/'manifest.csv',index=False)
    train,val=sets['train'],sets['validation']
    for key,ds in sets.items():
        print(key,len(ds),'windows',len(set(e for e,i in ds.rows)),'episodes',flush=True)
        if not len(ds): raise ValueError('No eligible windows')
    torch.manual_seed(args.seed)
    template=Dual().to(device)
    heads={k:copy.deepcopy(template) for k in ('recent','ordered','dual')}
    for k,net in heads.items(): net.variant=k
    opts={k:torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001) for k,m in heads.items()}
    history=[]
    for epoch in range(1,args.epochs+1):
        order=np.random.default_rng(args.seed+epoch).permutation(len(train))
        stats={'epoch':epoch}
        for mode,head in heads.items():

            head.train()
            loader=DataLoader(train,batch_size=args.batch_size,sampler=order.tolist(),num_workers=0)
            losses=[]
            for step,batch in enumerate(loader,1):
                target=batch[-1]['direct320'][2].to(device).float().unsqueeze(2)
                opt=opts[mode]
                opt.zero_grad(set_to_none=True)
                logits=v21.forward(batch,device,baseline,head,'ordered')
                loss=warp.v16.v11.hybrid_loss(logits,target)
                if not torch.isfinite(loss): raise ValueError('Invalid loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),2.,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.item())
                if step%250==0 or step==len(loader):
                    print(epoch,mode,step,'/',len(loader),flush=True)
            stats[mode]=float(np.mean(losses))
        print(stats,flush=True)
        history.append(stats)
        torch.save(dict(epoch=epoch,history=history,heads={k:v.state_dict() for k,v in heads.items()},
                        v24_run=str(args.v24_run)),out/'pending.pt')
        os.replace(out/'pending.pt',out/'last.pt')
    scores={}
    loader=DataLoader(val,batch_size=args.batch_size,num_workers=0)
    for label,head in heads.items():
        print('Scoring',label,flush=True)
        ep=v21.score(baseline,head.eval(),label,loader,device,out/label)
        if len(ep)!=3*len(set(e for e,i in val.rows)) or not np.isfinite(ep.to_numpy()).all():
            raise ValueError('Incomplete metrics')
        scores[label]=ep
    means=pd.concat(scores,names=['model']).groupby(['model','horizon_s']).mean()
    means.to_csv(out/'means.csv')
    print(means.round(5).to_string())
    rows=[]

    for label,ref in [('dual','ordered'),('dual','recent'),('ordered','recent')]:
        diff=scores[label]-scores[ref]
        if diff.isna().any().any(): raise ValueError('Unmatched episodes')
        for h in (*warp.HORIZONS,'macro'):
            g=diff.groupby(level='episode').mean() if h=='macro' else diff.xs(h,level='horizon_s')
            x=g.f1_24.to_numpy()
            lo,hi=np.quantile(np.random.default_rng(args.seed).choice(x,(10000,len(x))).mean(1),[.025,.975])
            rows.append(dict(model=label,reference=ref,horizon=h,f1_24_gain=x.mean(),low=lo,high=hi,
                wins=int((x>0).sum()),f1_12_gain=g.f1_12.mean(),chamfer_reduction=-g.chamfer_hd_px.mean(),
                gap95_reduction=-g.gap95_hd_px.mean()))
    report=pd.DataFrame(rows)
    report.to_csv(out/'paired.csv',index=False)
    print('Development only. Positive gains favor model over reference. Primary: dual vs ordered at 1 s.')
    print(report.round(6).to_string(index=False))
    print('Output',out.resolve())

if __name__=='__main__': main()
