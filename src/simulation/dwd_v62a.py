"""V62A future-label oracle displacement audit (not deployable prediction). Requires existing dwd_v61a.py and dependencies."""
import argparse,json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi

METHODS=('frozen','calibrated','oracle_snap_5cm','oracle_snap_10cm','oracle_snap_20cm','oracle_shift_10cm','oracle_delete_fp','oracle_fill_fn')

def refine(z,threshold,truth,valid):
    # Oracle arms use future labels ONLY for diagnostic upper-bound interventions.
    p=z>=threshold; t=truth&valid; q=p&valid
    out=dict(frozen=z>=0,calibrated=p)
    if t.any():
        d,ix=ndi.distance_transform_edt(~t,return_indices=True)
    else:
        d=np.full(p.shape,np.inf);ix=None
    for radius in (1,2,4):
        move=q&~t&(d<=radius); r=q.copy();r[move]=False
        if move.any():r[tuple(ix[:,move])]=True
        out[f'oracle_snap_{radius*5}cm']=r
    best=q.copy();best_score=2*(q&t).sum()/max(1,q.sum()+t.sum())
    for dy in range(-2,3):
        for dx in range(-2,3):
            if dx*dx+dy*dy>4 or (dx==0 and dy==0):continue
            r=ndi.shift(q.astype(np.uint8),(dy,dx),order=0,mode='constant',cval=0,prefilter=False).astype(bool)&valid
            score=2*(r&t).sum()/max(1,r.sum()+t.sum())
            if score>best_score:best,best_score=r,score
    out['oracle_shift_10cm']=best
    out['oracle_delete_fp']=q&t
    out['oracle_fill_fn']=q|t
    return out

def self_test():
    z=np.full((15,15),-2.);z[3:12,7]=1.;t=np.zeros_like(z,dtype=bool);t[3:12,6]=True;v=np.ones_like(t)
    r=refine(z,.5,t,v);assert np.array_equal(r['oracle_snap_5cm'],t);assert np.array_equal(r['oracle_shift_10cm'],t)
    assert not r['oracle_delete_fp'].any();assert r['oracle_fill_fn'].sum()==18
    r=refine(z,.5,np.zeros_like(t),v);assert np.array_equal(r['oracle_snap_10cm'],z>=.5)
    print('Oracle displacement synthetic tests passed')

def main():
    import dwd_v61a as v
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path,required=True,help='Completed V61A directory');ap.add_argument('--smoke',action='store_true');ap.add_argument('--cpu',action='store_true');ap.add_argument('--batch-size',type=int,default=8);args=ap.parse_args()
    if args.batch_size<1:ap.error('Positive batch size required')
    self_test();v.a.self_test();source=args.run.resolve();run=source.parent
    cfg=json.loads((source/'protocol.json').read_text());assert not cfg['args']['smoke'] and cfg['budget']==1024
    device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    tr,va,seeds,motion,cal,expected,ref,hashes=v.load_source(run,args,device)
    files=[source/'protocol.json',source/'windows.csv']+[source/f'seed_{s}'/'thresholds.json' for s in seeds]
    hashes.update({str(p):v.a.sha(p) for p in files})
    data=v.prepare(va,cal,motion,args.smoke);keys=[r[3] for r in data]
    assert len(keys)==len(set(keys)) and set(keys)<=expected and (args.smoke or set(keys)==expected)
    v.audit(data,ref,seeds,args.batch_size)
    old=pd.read_csv(source/'windows.csv');old=old[(old.method=='frozen_calibrated')&(old.task=='perimeter')].set_index(['seed','episode','anchor','target','horizon','region']);assert old.index.is_unique
    out=source/('v62a_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    rows=[];diagnostics=[];drift=0
    with torch.inference_mode():
        for seed in seeds:
            net=v.init_nets(run,seed,device)['frozen'].eval();threshold=float(json.loads((source/f'seed_{seed}'/'thresholds.json').read_text())['frozen'])
            for start in range(0,len(data),args.batch_size):
                ids=range(start,min(start+args.batch_size,len(data)));x,u,y,masks=v.batch(data,ids,device,True);z=net(x,u)[:,0].cpu().numpy();yy=y.cpu().numpy();assert np.isfinite(z).all()
                for i,idx in enumerate(ids):
                    sig,anchor,target,h=data[idx][3];truth=yy[i,0]>0;valid=yy[i,2]>0
                    # Future labels and validity are used only by explicitly named oracle arms.
                    preds=refine(z[i],threshold,truth,valid)
                    for name,p in preds.items():
                        for region,m in masks.items():
                            ct=v.b.counts(p,truth,m[i]);rows.append(dict(seed=seed,episode=sig,anchor=anchor,target=target,horizon=h,method=name,task='perimeter',region=region,**ct))
                            if name=='calibrated':
                                r=old.loc[(seed,sig,anchor,target,h,region)];assert int(r.truth)==ct['truth'] and int(r.valid_cells)==ct['valid_cells'];drift=max(drift,abs(int(r.pred)-ct['pred']),abs(int(r.tp)-ct['tp']))
                        fp=p&valid&~truth;fn=truth&valid&~p;d=ndi.distance_transform_edt(~(truth&valid)) if (truth&valid).any() else np.full(p.shape,np.inf)
                        dp=ndi.distance_transform_edt(~(p&valid)) if (p&valid).any() else np.full(p.shape,np.inf)
                        diagnostics.append(dict(fn=int(fn.sum()),fn_within_10cm=int((fn&(dp<=2)).sum()),fn_beyond_10cm=int((fn&(dp>2)).sum()),fp_within_5cm=int((fp&(d<=1)).sum()),fp_within_20cm=int((fp&(d<=4)).sum()),seed=seed,episode=sig,anchor=anchor,target=target,horizon=h,method=name,fp=int(fp.sum()),fp_within_10cm=int((fp&(d<=2)).sum()),fp_beyond_10cm=int((fp&(d>2)).sum()),components=ndi.label(p&valid,structure=np.ones((3,3)))[1]))
            del net
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False);pd.DataFrame(diagnostics).to_csv(out/'diagnostics.csv',index=False)
    ep=v.b.summarize(df);metrics=v.b.METRICS+['fp','pred','truth'];avg=ep.groupby(['episode','horizon','task','region','method'])[metrics].mean().reset_index();avg.to_csv(out/'episodes.csv',index=False)
    summary=avg.groupby(['horizon','task','region','method'])[metrics].mean();summary.to_csv(out/'summary.csv');print(summary.xs((2.,'perimeter','historical_only'),level=('horizon','task','region')).round(4));print(summary.xs(('perimeter','full'),level=('task','region')).dice.unstack().round(4))
    rng=np.random.default_rng(6102);pairs=[]
    for (h,task,region),g in avg.groupby(['horizon','task','region']):
        for metric in metrics:
            p=g.pivot(index='episode',columns='method',values=metric)
            for name in METHODS:
                if name=='calibrated':continue
                delta=(p['calibrated']-p[name] if metric=='fp' else p[name]-p['calibrated']).dropna().to_numpy(copy=True);n=len(delta)
                if not n:continue
                if metric in v.b.METRICS:delta=delta*100
                lo,hi=np.percentile(delta[rng.integers(0,n,(5000,n))].mean(1),[2.5,97.5]);pairs.append(dict(horizon=h,region=region,metric=metric,method=name,episodes=n,wins=int((delta>0).sum()),gain=delta.mean(),low=lo,high=hi))
    paired=pd.DataFrame(pairs);paired.to_csv(out/'paired.csv',index=False);print(paired[(paired.horizon==2)&(paired.region=='historical_only')&paired.metric.isin(['dice','recall','precision','fp'])].round(4).to_string(index=False))
    assert all(v.a.sha(p)==h for p,h in hashes.items());(out/'protocol.json').write_text(json.dumps(dict(source=str(source),seeds=seeds,smoke=args.smoke,primary='oracle_snap_10cm vs calibrated, 2s historical Dice; diagnostic only',source_sha256=hashes,replay_count_drift=int(drift)),indent=2));print('Calibrated replay count drift',drift,'; compare same-run arms. Development only. All oracle arms use future truth and are NOT deployable. Saved',out)

if __name__=='__main__':main()
