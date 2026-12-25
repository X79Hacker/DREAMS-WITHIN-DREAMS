"""Frozen motion comparison on the previously evaluated world model6 cohort."""
import argparse, hashlib, json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import torch
import pandas as pd
import numpy as np
import dwd_v22c as m

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path,nargs='?',default=Path(r'C:\world model6'))
    ap.add_argument('--run',type=Path,default=Path('v22c_20261215_141420_884980'))
    ap.add_argument('--expected',type=int,default=20)
    args=ap.parse_args()
    if not args.root.is_dir(): ap.error('Missing data folder '+str(args.root))
    file=args.run/'last.pt'
    if not file.is_file(): ap.error('Missing checkpoint '+str(file))
    ck=torch.load(file,map_location='cpu',weights_only=True)
    v17=Path(m.config(Path(ck['source_run']))['source_run'])
    cfg=m.config(Path(m.config(v17)['v16_run']))
    meta=json.loads((Path(cfg['v14'])/'run_metadata.json').read_text())
    excluded=set(pd.read_csv(v17/'episode_split.csv').telemetry_sha256)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    nets={}
    for name in ('commands','odometry'):
        state=ck['models'][name]
        model=m.Motion(state['cal'].numpy())
        model.load_state_dict(state)
        nets[name]=model.to(device).eval()
    if not torch.equal(nets['commands'].cal,nets['odometry'].cal):
        raise ValueError('Linear calibration mismatch')
    out=Path('v22c_external_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Frozen V22C epoch',ck['epoch'],device,'Output',out.resolve(),flush=True)
    (out/'protocol.json').write_text(json.dumps(dict(root=str(args.root.resolve()),
        checkpoint=str(file.resolve()),sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        epoch=ck['epoch'],expected=args.expected,device=device),indent=2))
    seen=set()
    results=[]
    manifest=[]
    for name,read in m.audit.V.discover([args.root]):
        ep=m.audit.V.load_episode(name,read)
        sig=m.warp.v16.exp.signature(ep)
        if sig in excluded: raise ValueError('Development overlap '+name)
        if sig in seen:
            print('Duplicate skipped',name)
            continue
        seen.add(sig)
        print('Scoring',len(seen),'/',args.expected,Path(name).name,flush=True)
        d=ep['data']
        windows=m.audit.V.WindowSet([ep],{0}).rows
        if not windows: raise ValueError('No windows '+name)
        anchors=np.array([r[1][-1] for r in windows])
        future=np.array([r[2] for r in windows])
        cache=Path('dataset_cache/v19c_external/v16')/hashlib.sha256(name.encode()).hexdigest()/'data.npz'
        if cache.exists():
            with np.load(cache,allow_pickle=False) as saved:
                if not (np.array_equal(anchors,saved['past'][:,-1]) and np.array_equal(future,saved['future'])):
                    raise ValueError('V21 window mismatch '+name)
        rows,_=m.examples(d,anchors,future)
        p,c,idx,_=m.batch(rows,device)
        preds={key:net(p,c,idx,key).cpu().numpy() for key,net in nets.items()}
        preds['linear']=nets['commands'](p,c,idx,'linear').cpu().numpy()
        records=m.evaluate(SimpleNamespace(episode=name),read,meta,d,anchors,future,preds)
        if not records: raise ValueError('No eligible points '+name)
        results.extend(records)
        manifest.append(dict(episode=name,signature=sig,windows=len(rows),cache_checked=cache.exists(),
                             scored_window_horizons=len(records)//4))
        pd.DataFrame(manifest).to_csv(out/'manifest.csv',index=False)
        del ep,windows
    if len(seen)!=args.expected or not seen:
        raise ValueError(f'Expected {args.expected} unique episodes, got {len(seen)}')
    df=pd.DataFrame(results)
    df.to_csv(out/'windows.csv',index=False)
    ep=df.groupby(['method','horizon','episode'])[['xy_cm','yaw_deg','error_px']].mean()
    ep.to_csv(out/'episodes.csv')
    if len(ep)!=12*len(seen) or not np.isfinite(ep.to_numpy()).all():
        raise ValueError('Incomplete metrics. Check episodes.csv')
    means=ep.groupby(level=[0,1]).mean()
    means.to_csv(out/'means.csv')
    print('External comparison | lower is better | odometry uses past simulator poses')
    print(means.round(5).to_string())
    report=[]
    for method,ref in [('linear','original'),('commands','original'),('commands','linear'),('odometry','commands'),('odometry','original')]:
        diff=ep.loc[ref]-ep.loc[method]
        if not np.isfinite(diff.to_numpy()).all(): raise ValueError('Missing paired metrics')
        for h,g in diff.groupby(level=0):
            x=g.error_px.to_numpy()
            lo,hi=np.quantile(np.random.default_rng(42).choice(x,(10000,len(x))).mean(1),[.025,.975])
            report.append(dict(method=method,reference=ref,horizon=h,episodes=len(x),gain_px=x.mean(),
                               low=lo,high=hi,wins=int((x>1e-6).sum()),gain_cm=g.xy_cm.mean(),gain_deg=g.yaw_deg.mean()))
    paired=pd.DataFrame(report)
    paired.to_csv(out/'paired.csv',index=False)
    print('Positive gains favor method | point reprojection only')
    print(paired.round(5).to_string(index=False))
    print('Output',out.resolve())

if __name__=='__main__':
    main()
