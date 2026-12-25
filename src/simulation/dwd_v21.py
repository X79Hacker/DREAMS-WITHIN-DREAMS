"""V21 aligned outline memory. Frozen V19C plus paired residual heads."""
import argparse, json, os
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from scipy.spatial import cKDTree
import dwd_v19a as audit
import dwd_v17_future_warp as warp
import dwd_v19c as v19

DEFAULT_V19C = Path('v19c_20261215_004034_473452')

class Windows(v19.Windows):
    def add(self,row,old,features,cache,read,meta,rebuild):
        enabled=super().add(row,old,features,cache,read,meta,rebuild)
        d=self.episodes[-1]
        p,f=d['past'],d['future']
        key=warp.digest(p.tobytes()+f.tobytes()+d['direct320'].tobytes()+d['direct320_prior'].tobytes())[:20]
        path=cache/('aligned_v21_'+key+'.npy')
        if not path.exists():
            session=audit.session(row.episode,read,row.telemetry_sha256)
            traj=v19.warp.v16.v11.estimated_trajectory(session,meta['calibration_forward'],meta['calibration_turn'])
            cam=warp.camera(read) if enabled else None
            packed=[]
            for k in range(5):
                mask=v19.priors(d['direct320'],p[:,k:k+1],f,cam,traj)
                packed.append(np.packbits(mask,axis=-1))
            data=np.stack(packed,axis=1)
            if not np.array_equal(np.bitwise_or.reduce(data,axis=1),np.packbits(d['direct320_prior'],axis=-1)):
                raise ValueError('Projection mismatch '+row.episode)
            tmp=path.with_suffix('.pending.npy')
            np.save(tmp,data)
            os.replace(tmp,path)
        d['aligned']=np.load(path,mmap_mode='r')
    def __getitem__(self,index):
        item=super().__getitem__(index)
        e,i=item[:2]
        item[-1]['aligned']=np.unpackbits(self.episodes[e]['aligned'][i],axis=-1)
        return item

class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Conv2d(1,8,3,padding=1)
        self.gates=nn.Conv2d(16,16,3,padding=1)
        self.proposal=nn.Conv2d(16,8,3,padding=1)
        self.time=nn.Embedding(3,4)
        self.fuse=nn.Sequential(nn.Conv2d(16,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,2,1))
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)
    def forward(self,z,seq,prior,ctx):
        b,t,k,h,w=seq.shape
        x=F.max_pool2d(seq.reshape(-1,1,h,w),2)
        x=self.encoder(x).reshape(b,t,k,8,h//2,w//2)
        m=x.new_zeros(b*k,8,h//2,w//2)
        for frame in x.unbind(1):
            frame=frame.flatten(0,1)
            r,u=self.gates(torch.cat([frame,m],1)).sigmoid().chunk(2,1)
            cand=self.proposal(torch.cat([frame,r*m],1)).tanh()
            m=m+u*(cand-m)
        emb=self.time(torch.arange(k,device=z.device)).repeat(b,1)[:,:,None,None].expand(-1,-1,h//2,w//2)
        valid=F.interpolate(ctx[:,-2:-1],size=(h,w),mode='nearest')
        cues=torch.cat([z.flatten(0,1).clamp(-8,8)/8,prior.reshape(-1,1,h,w),valid,seq.mean(1).reshape(-1,1,h,w)],1)
        raw=self.fuse(torch.cat([m,emb,F.avg_pool2d(cues,2)],1))
        delta,gate=F.interpolate(raw,(h,w),mode='bilinear',align_corners=False).chunk(2,1)
        return z+(3*delta.tanh()*gate.sigmoid()).reshape_as(z)

def forward(batch,device,baseline,head,mode):
    rgb,ctx=v19.shared(batch,device)
    hist,prior,target=batch[-1]['direct320']
    prior=prior.to(device).float()
    with torch.no_grad():
        z=baseline(rgb,ctx,hist.to(device).float(),prior)
    if head is None: return z
    seq=batch[-1]['aligned'].to(device).float()
    if mode=='union': seq=prior[:,None].expand_as(seq)
    if mode=='reverse': seq=seq.flip(1)
    return head(z,seq,prior,ctx)

def score(baseline,head,mode,loader,device,out):
    rows=[]
    out.mkdir()
    with torch.no_grad():
        for step,batch in enumerate(loader,1):
            z=forward(batch,device,baseline,head,mode)
            pred=(z[:,:,0]>0).cpu().numpy()
            for b,(ei,i) in enumerate(zip(batch[0].tolist(),batch[1].tolist())):
                d=loader.dataset.episodes[ei]
                for k,j in enumerate(d['future'][i]):
                    ref=d[f'ref{j}']
                    if not len(ref): continue
                    tree=cKDTree(ref)
                    mask=d['direct320'][j].astype(bool)
                    union=(pred[b,k]|mask).sum()
                    stats=audit.measure(pred[b,k],ref,tree)
                    rows.append(dict(episode=d['name'],window=i,frame=int(j),
                                     horizon_s=float(warp.HORIZONS[k]),
                                     native_iou=(pred[b,k]&mask).sum()/union if union else 1.,
                                     **stats))
            if step%40==0 or step==len(loader):
                print(f'{mode} validation {step}/{len(loader)}',flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False)
    cols=['f1_24','f1_12','precision_24','coverage_24','chamfer_hd_px','gap95_hd_px','native_iou']
    ep=df.groupby(['episode','horizon_s'])[cols].mean()
    ep.to_csv(out/'episodes.csv')
    return ep


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v19c-run',type=Path,default=DEFAULT_V19C)
    ap.add_argument('--epochs',type=int,default=4)
    ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    if args.epochs<1 or args.batch_size<1: ap.error('Use positive epochs and batch size')
    run=args.v19c_run
    if not (run/'last.pt').is_file(): ap.error('V19C folder must contain last.pt')
    cfg=json.loads((run/'config.json').read_text())
    source_run=Path(cfg['source_run'])
    cfg17=json.loads((source_run/'config.json').read_text())
    v16run=Path(cfg17['v16_run']);cfg16=json.loads((v16run/'config.json').read_text())
    meta_path=Path(cfg16['v14'])/'run_metadata.json';raw=meta_path.read_bytes();meta=json.loads(raw)
    ctrl=(Path(cfg16['v15_run'])/'control.pt').read_bytes()
    if warp.digest(ctrl)!=cfg16['control_sha256']: raise ValueError('V15 control changed')
    source=Path(cfg16['cache'])/warp.digest(ctrl+raw+b'v16a')[:16]
    features=Path(cfg17['cache'])/cfg17['feature_key']
    split=pd.read_csv(source_run/'episode_split.csv')
    if set(split.split)!={'train','validation'}: raise ValueError('Expected original development split')
    state=torch.load(run/'last.pt',map_location='cpu',weights_only=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    baseline=v19.Decoder().to(device).eval()
    baseline.load_state_dict(state['models']['direct320'])
    torch.manual_seed(args.seed)
    baseline.requires_grad_(False)
    model=Memory().to(device)
    control=Memory().to(device)
    control.load_state_dict(model.state_dict())
    heads={'union':control,'ordered':model}
    optimizer=torch.optim.AdamW([p for net in heads.values() for p in net.parameters()],lr=.001,weight_decay=.0001)
    out=Path('v21_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Output',out.resolve(),flush=True)
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    cache=Path('dataset_cache/v19c_01')/cfg17['feature_key']
    readers=dict(audit.V.discover([Path(r) for r in meta['training_roots']]))
    sets={s:Windows() for s in ('train','validation')}
    for n,r in enumerate(split.itertuples(index=False),1):
        print(f'Loading cached {r.split} {n}/{len(split)} {Path(r.episode).name}',flush=True)
        sets[r.split].add(r,source/r.telemetry_sha256,features/r.telemetry_sha256,
                          cache,readers[r.episode],meta,False)
    if len(sets['train'])!=meta['train_windows'] or len(sets['validation'])!=meta['validation_windows']:
        raise ValueError('Development split size differs from original V14 manifest')
    print('Device',device,'| training windows',len(sets['train']),
          '| validation windows',len(sets['validation']),flush=True)
    history=[]
    for epoch in range(1,args.epochs+1):
        loader=DataLoader(sets['train'],batch_size=args.batch_size,shuffle=True,
                          generator=torch.Generator().manual_seed(args.seed+epoch))
        losses={name:[] for name in heads}
        for step,batch in enumerate(loader,1):
            target=batch[-1]['direct320'][2].to(device).float().unsqueeze(2)
            optimizer.zero_grad(set_to_none=True)
            for mode,net in heads.items():
                logits=forward(batch,device,baseline,net,mode)
                loss=v19.warp.v16.v11.hybrid_loss(logits,target)
                if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.)
                losses[mode].append(loss.item())
            optimizer.step()
            if step%250==0 or step==len(loader): print('Epoch',epoch,step,len(loader),flush=True)
        row={k:float(np.mean(v)) for k,v in losses.items()}
        history.append(row)
        print(row,flush=True)
        torch.save(dict(epoch=epoch,history=history,heads={k:v.state_dict() for k,v in heads.items()},
                        optimizer=optimizer.state_dict()),out/'pending.pt')
        os.replace(out/'pending.pt',out/'last.pt')
    loader=DataLoader(sets['validation'],batch_size=args.batch_size)
    scores={}
    for mode,net in [('baseline',None),('union',control),('ordered',model),('reverse',model)]:
        if net is not None: net.eval()
        scores[mode]=score(baseline,net,mode,loader,device,out/mode)
    rows=[]
    for ref in ('baseline','union','reverse'):
        diff=scores['ordered']-scores[ref]
        if diff.isna().any().any(): raise ValueError('Unmatched or missing metrics')
        for h in (*warp.HORIZONS,'macro'):
            g=diff.groupby('episode').mean() if h=='macro' else diff.xs(h,level='horizon_s')
            x=g.f1_24.to_numpy();boots=np.random.default_rng(42).choice(x,(10000,len(x))).mean(1)
            rows.append(dict(reference=ref,horizon=h,episodes=len(g),f1_24_gain=x.mean(),
                ci_low=np.quantile(boots,.025),ci_high=np.quantile(boots,.975),
                wins=int((x>0).sum()),f1_12_gain=g.f1_12.mean(),
                chamfer_reduction_px=-g.chamfer_hd_px.mean(),gap95_change=g.gap95_hd_px.mean()))
    result=pd.DataFrame(rows);result.to_csv(out/'paired.csv',index=False)
    print('Validation only | positive F1 gain favors ordered V21')
    print(result.round(5).to_string(index=False))
    print('Output',out.resolve())

if __name__=='__main__': main()
