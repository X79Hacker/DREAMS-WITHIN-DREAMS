"""Frozen V56A held-out evaluation. No training or threshold selection."""
import argparse, json, hashlib
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
import dwd_v56a as b

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return pd.read_csv(p,dtype=str,keep_default_na=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True,help='Completed three-seed V56A directory')
    p.add_argument('--cpu',action='store_true')
    p.add_argument('--gallery',action='store_true')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--confirm-test',action='store_true',help='Explicitly authorize opening held-out test data')
    args=p.parse_args()
    if not args.confirm_test: p.error('Pass --confirm-test to open the reserved test set.')
    if args.batch_size<1:p.error('Positive batch size required')
    run=args.run.resolve(); base=run.parent; original=base.parent
    cfg=json.loads((run/'args.json').read_text())
    if cfg.get('smoke') or cfg['arch']!='v52' or set(cfg['seeds'])!={56,57,58}:
        raise ValueError('Expected completed three-seed V52 V56A run')
    dev=read(run/'split.csv'); source=read(original/'split.csv'); prior=read(base/'split.csv')
    for df in (dev,source,prior):
        if df.sha256.duplicated().any() or df.groupby('group').role.nunique().max()>1:raise ValueError('Split overlap')
    cols=['sha256','group','role','family','status','path']
    def records(df):return set(map(tuple,df[cols].to_numpy()))
    if records(dev)!=records(prior) or not records(dev)<=records(source):raise ValueError('Development manifest mismatch')
    test=source[(source.role=='test')&(source.status=='native_candidate')].copy()
    if set(test.family.str.lower())!={'offsetneck','asymy'} or len(test)!=8:raise ValueError('Unexpected test cohort; inspect original split')
    if set(test.sha256)&set(dev.sha256) or set(test.group)&set(source.loc[source.role!='test','group']):raise ValueError('Held-out overlap')
    files=[run/f'seed_{s}'/'matched.pt' for s in cfg['seeds']]
    for s,f in zip(cfg['seeds'],files):
        loss=pd.read_csv(f.parent/'loss.csv')
        if list(loss.epoch)!=list(range(1,cfg['epochs']+1)) or set(loss.seed)!={s}:raise ValueError('Incomplete training '+str(s))
        if not f.is_file():raise FileNotFoundError(f)
    protected=files+[original/'motion.npy',original/'split.csv',base/'split.csv',run/'split.csv',run/'args.json']
    hashes={str(f):digest(f) for f in protected}
    out=run/('v56b_test_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    (out/'protocol.json').write_text(json.dumps({'source_hashes':hashes,'seeds':cfg['seeds'],'threshold_logit':0,'primary':'2 s historical-only perimeter Dice','no_training':True,'test_families':['offsetneck','asymy']},indent=2))
    test.to_csv(out/'split.csv',index=False)
    device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    if device=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    cal=np.load(original/'motion.npy',allow_pickle=False)
    data=[];support=[]
    for r in test.itertuples(index=False):
        print('Held-out',r.family,r.episode,flush=True)
        items=b.a.read(r,cal)
        if not items:raise ValueError('Empty test episode '+r.path)
        if set(i[4][0] for i in items)!={r.sha256}:raise ValueError('Episode mismatch')
        if set(i[4][-1] for i in items)!={.5,1.,2.,3.,5.}:raise ValueError('Missing horizon '+r.path)
        data.extend(b.cache_current(items));support.append({'episode':r.sha256,'family':r.family,'windows':len(items)})
    pd.DataFrame(support).to_csv(out/'support.csv',index=False)
    expected={i[4] for i in data}
    if len(expected)!=len(data):raise ValueError('Duplicate windows')
    b.audit_current(data[:2],device)
    opts=SimpleNamespace(arch=cfg['arch'],batch_size=args.batch_size,gallery=args.gallery,smoke=False)
    results=[]
    for s,f in zip(cfg['seeds'],files):
        nets=b.models(s,cfg['arch'],device)
        state=torch.load(f,map_location=device,weights_only=True)
        if set(state)!=set(b.METHODS):raise ValueError('Checkpoint keys mismatch')
        for k,m in nets.items():m.load_state_dict(state[k],strict=True);m.eval()
        dest=out/f'seed_{s}';dest.mkdir()
        results.append(b.evaluate(data,nets,opts,s,device,dest,expected))
    windows=pd.concat(results,ignore_index=True)
    windows.to_csv(out/'windows.csv',index=False)
    b.report(windows,out)
    ep=b.summarize(windows)
    avg=ep.groupby(['episode','horizon','task','region','method'])[b.METRICS].mean().reset_index()
    avg=avg.merge(test[['sha256','family']],left_on='episode',right_on='sha256',validate='many_to_one')
    avg.to_csv(out/'family_episodes.csv',index=False)
    table=avg.groupby(['family','horizon','task','region','method'])[b.METRICS].mean()
    table.to_csv(out/'family_summary.csv')
    primary=avg[(avg.horizon==2)&(avg.task=='perimeter')&(avg.region=='historical_only')]
    paired=primary.pivot(index=['family','episode'],columns='method',values='dice')
    paired['gain_pp']=100*(paired.history-paired.current)
    print('Held-out primary by family (Dice):')
    print(paired.groupby(level='family').gain_pp.agg(['count','mean','min','max']).to_string())
    print('Episode intervals are descriptive; only two held-out families. No tuning on these results.')
    if any(digest(Path(f))!=h for f,h in hashes.items()):raise ValueError('Source file changed during evaluation')
    print('Frozen checkpoint and manifest integrity passed. Saved',out)

if __name__=='__main__':main()
