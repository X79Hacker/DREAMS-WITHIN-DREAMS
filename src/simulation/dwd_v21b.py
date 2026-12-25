"""V21B matched 5/10/20 observation study. Run beside dwd_v21.py."""
from pathlib import Path
from datetime import datetime
import argparse, json, os, copy
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import dwd_v21 as v21
from dwd_v21 import v19, warp, audit

LENGTHS=(5,10,20)

class Study(v19.Windows):
    def __init__(self):
        super().__init__()
        self.spans=[]
        self.counts=[]

    def add(self,row,old,features,cache,read,meta,rebuild):
        start=len(self.rows)
        enabled=super().add(row,old,features,cache,read,meta,rebuild)
        del self.rows[start:]
        e=len(self.episodes)-1
        d=self.episodes[e]
        p,f=d['past'],d['future']
        data=audit.session(row.episode,read,row.telemetry_sha256)
        t=data.sim_time_s.to_numpy(dtype=float)
        if len(t)!=len(d['direct320']) or not np.isfinite(t).all() or (np.diff(t)<0).any():
            raise ValueError('Invalid frame timeline '+row.episode)
        keep=[]; histories=[]
        for i,tail in enumerate(p):
            anchor=t[tail[-1]]
            desired=anchor-np.arange(19,-1,-1)*.2
            if desired[0]<t[0]-1e-6: continue
            prefix=[audit.V.nearest_index(t,q) for q in desired[:15]]
            ids=np.asarray(prefix+tail.tolist(),dtype=int)
            if (np.diff(t[ids])<=0).any() or np.max(np.abs(t[ids]-desired))>.15: continue
            keep.append(i)
            histories.append(ids)
            self.spans.append(dict(split=row.split,episode=row.episode,window=i,
                **{f'seconds_{n}':anchor-t[ids[-n]] for n in LENGTHS}))
        self.counts.append(dict(split=row.split,episode=row.episode,original=len(p),
                                eligible=len(keep),geometry=bool(enabled)))
        if not keep: return
        hist=np.stack(histories)
        future=f[keep]
        key=warp.digest(hist.tobytes()+future.tobytes()+d['direct320_prior'][keep].tobytes()
                        +json.dumps(meta,sort_keys=True).encode())[:16]
        path=cache/f'v21b_{row.telemetry_sha256}_{key}.npy'
        if rebuild or not path.exists():
            # The V19C cache rendered only indices needed by its own windows.
            names=data.image.astype(str).tolist()
            ids=np.unique(hist)
            curves=audit.curves_for(read,{names[j] for j in ids})
            masks=np.zeros_like(d['direct320'])
            for j in ids:
                masks[j]=np.asarray(audit.draw(curves.get(names[j],[]),320))>0
            traj=warp.v16.v11.estimated_trajectory(data,meta['calibration_forward'],meta['calibration_turn'])
            cam=warp.camera(read) if enabled else None
            packed=np.empty((len(keep),20,3,180,40),dtype=np.uint8)
            for k in range(20):
                projected=v19.priors(masks,hist[:,k:k+1],future,cam,traj)
                packed[:,k]=np.packbits(projected,axis=-1)
            if not np.array_equal(np.bitwise_or.reduce(packed[:,-5:],axis=1),
                                  np.packbits(d['direct320_prior'][keep],axis=-1)):
                raise ValueError('Five-frame projection mismatch '+row.episode)
            tmp=path.with_suffix('.pending.npy')
            np.save(tmp,packed)
            os.replace(tmp,path)
        d['aligned']=np.load(path,mmap_mode='r',allow_pickle=False)
        d['lookup']={i:j for j,i in enumerate(keep)}
        self.rows.extend((e,i) for i in keep)

    def __getitem__(self,index):
        item=super().__getitem__(index)
        e,i=item[:2]
        d=self.episodes[e]
        item[-1]['aligned']=np.unpackbits(d['aligned'][d['lookup'][i]],axis=-1)
        return item

class Tail(torch.nn.Module):
    def __init__(self,net,n):
        super().__init__()
        self.net,self.n=net,n
    def forward(self,z,seq,prior,ctx):
        return self.net(z,seq[:,-self.n:],prior,ctx)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v19c-run',type=Path,default=v21.DEFAULT_V19C)
    ap.add_argument('--epochs',type=int,default=4)
    ap.add_argument('--batch-size',type=int,default=2)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--resume',type=Path,help='Existing V21B output directory')
    ap.add_argument('--rebuild',action='store_true')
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
    if split.telemetry_sha256.duplicated().any(): raise ValueError('Duplicate telemetry in split')
    initial=v21.Memory().to(device)
    heads={str(n):copy.deepcopy(initial) for n in LENGTHS}
    opt=torch.optim.AdamW([p for m in heads.values() for p in m.parameters()],lr=.001,weight_decay=.0001)
    out=args.resume or Path('v21b_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    config=dict(v19c_run=str(run.resolve()),seed=args.seed,batch_size=args.batch_size,
                epochs=args.epochs,split_hash=warp.digest((source_run/'episode_split.csv').read_bytes()),
                baseline_hash=warp.digest((run/'last.pt').read_bytes()),primary='1s f1_24',lengths=list(LENGTHS))
    history=[]
    if args.resume:
        if json.loads((out/'config.json').read_text())!=config: ap.error('Resume with original settings and checkpoints')
        if (out/'last.pt').exists():
            ck=torch.load(out/'last.pt',map_location='cpu',weights_only=True)
            for k,m in heads.items(): m.load_state_dict(ck['heads'][k])
            opt.load_state_dict(ck['optimizer'])
            history=ck['history']
    else:
        out.mkdir()
        (out/'config.json').write_text(json.dumps(config,indent=2))
    print('Output',out.resolve(),'Device',device,flush=True)
    cache=Path('dataset_cache/v19c_01')/cfg17['feature_key']
    readers=dict(audit.V.discover([Path(r) for r in meta['training_roots']]))
    sets={s:Study() for s in ('train','validation')}
    for n,r in enumerate(split.itertuples(index=False),1):
        print('Preparing',n,'/',len(split),r.split,Path(r.episode).name,flush=True)
        sets[r.split].add(r,source/r.telemetry_sha256,features/r.telemetry_sha256,
                          cache,readers[r.episode],meta,args.rebuild)
    counts=pd.DataFrame(sets['train'].counts+sets['validation'].counts)
    counts.to_csv(out/'eligibility.csv',index=False)
    print(counts.groupby('split')[['original','eligible']].sum())
    spans=pd.DataFrame(sets['train'].spans+sets['validation'].spans)
    spans.to_csv(out/'windows.csv',index=False)
    if min(map(len,sets.values()))==0: raise ValueError('No matched windows in a split. See eligibility.csv')
    print('Median elapsed seconds',spans.groupby('split')[['seconds_5','seconds_10','seconds_20']].median())
    signature=warp.digest((out/'windows.csv').read_bytes())
    if history and ck['windows']!=signature: raise ValueError('Matched windows changed')
    for epoch in range(len(history)+1,args.epochs+1):
        loader=DataLoader(sets['train'],batch_size=args.batch_size,shuffle=True,
                          generator=torch.Generator().manual_seed(args.seed+epoch))
        losses={k:[] for k in heads}
        for step,batch in enumerate(loader,1):
            with torch.no_grad():
                rgb,ctx=v19.shared(batch,device)
                hist,prior,target=[x.to(device).float() for x in batch[-1]['direct320']]
                z=baseline(rgb,ctx,hist,prior)
                seq=batch[-1]['aligned'].to(device).float()
            opt.zero_grad(set_to_none=True)
            for k,m in heads.items():
                logits=m(z,seq[:,-int(k):],prior,ctx)
                loss=warp.v16.v11.hybrid_loss(logits,target.unsqueeze(2))
                if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
                losses[k].append(loss.item())
            opt.step()
            if step%100==0 or step==len(loader): print('Epoch',epoch,'batch',step,'/',len(loader),flush=True)
        history.append(dict(epoch=epoch,**{k:float(np.mean(v)) for k,v in losses.items()}))
        print(history[-1],flush=True)
        torch.save(dict(epoch=epoch,history=history,heads={k:m.state_dict() for k,m in heads.items()},
                        windows=signature,optimizer=opt.state_dict()),out/'pending.pt')
        os.replace(out/'pending.pt',out/'last.pt')
        pd.DataFrame(history).to_csv(out/'training.csv',index=False)
    loader=DataLoader(sets['validation'],batch_size=args.batch_size)
    report=out/('validation_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    report.mkdir()
    scores={}
    for key in ['baseline','5','10','20']:
        net=None if key=='baseline' else Tail(heads[key],int(key)).eval()
        scores[key]=v21.score(baseline,net,key,loader,device,report/key)
        if len(scores[key])!=3*int(((counts.split=='validation')&(counts.eligible>0)).sum()):
            raise ValueError('Incomplete episode or horizon coverage')
    means=pd.concat(scores,names=['history']).groupby(['history','horizon_s']).mean()
    means.to_csv(report/'means.csv')
    print(means.round(5).to_string())
    rows=[]
    for method,ref in [('5','baseline'),('10','5'),('20','5'),('20','10')]:
        diff=scores[method]-scores[ref]
        if not np.isfinite(diff.to_numpy()).all(): raise ValueError('Missing or nonfinite metrics')
        for h in (*warp.HORIZONS,'macro'):
            g=diff.groupby('episode').mean() if h=='macro' else diff.xs(h,level='horizon_s')
            x=g.f1_24.to_numpy()
            boots=np.random.default_rng(42).choice(x,(10000,len(x))).mean(1)
            rows.append(dict(method=method,reference=ref,horizon=h,episodes=len(g),f1_24_gain=x.mean(),
                ci_low=np.quantile(boots,.025),ci_high=np.quantile(boots,.975),wins=int((x>0).sum()),
                f1_12_gain=g.f1_12.mean(),chamfer_reduction_px=-g.chamfer_hd_px.mean(),
                gap95_change=g.gap95_hd_px.mean()))
    result=pd.DataFrame(rows)
    result.to_csv(report/'paired.csv',index=False)
    print('Development only | positive F1 gains favor method')
    print(result.round(5).to_string(index=False))
    best=max(heads,key=lambda k:means.loc[(k,1.0),'f1_24'])
    print('Highest validation 1s F1@24 among memory lengths:',best,'frames')
    print('Report',report.resolve())

if __name__=='__main__':
    main()
