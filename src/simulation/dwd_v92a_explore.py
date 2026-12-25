"""V92a: frozen layout-disjoint external benchmark for Dreams Within Dreams.

Place beside original DWD scripts. No training, model selection or new codec.
Inventory and freeze BEFORE scoring. Same V89a and V91b source, V60a ridge
motion forecast, historical-only and full masks, asphalt perimeter/paint area
targets, planned future commands and anchor pose. Persistent geometry bytes
only; not total process RAM. No simulator-exported-world observation fallback.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

BUDGETS = (120, 256, 512)
SOURCE_HASHES = {
    'dwd_v89a.py': '0713423a2c02642a73418301822196c8ef968ccfe9d929f2d71da99100c33177',
    'dwd_v91b.py': '0cefcb9840cdb30c3a81443d3e2a269b992d799f96d2693c957f50587fe0a0b8',
}
# All previously discussed BEV3 visual attempts are conservatively excluded,
# together with every episode carrying their road ID or matching geometry.
VIEWED = {'mi3wxp','qwy1wx','gwgeti','whban8','ngxj8e'}
CORE = ('adaptive','stable_fixed','distance','polyline')
REQ = ('data.csv','metadata.json','world_model/index.json','visometra/fourier.csv',
       'depth/image-samples.csv')


def check(ok,msg):
    if not ok:
        raise RuntimeError(msg)


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for q in iter(lambda:f.read(1024*1024),b''):
            h.update(q)
    return h.hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write_json(p,obj):
    Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')


def read_rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def new_dir(path):
    path=Path(path).resolve()
    path.mkdir(parents=True,exist_ok=False)
    return path


def stamped(prefix):
    return Path(prefix+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))


def geom_info(p):
    # Exact ID + bytes and a supplementary 1 mm translation-normalized
    # unordered perimeter sample signature (not a proof of shape independence).
    gs=sorted(Path(p).glob('world_model/geometry/road_*.json'))
    check(len(gs)==1,'Expected exactly one road geometry: '+str(p))
    g=gs[0]; obj=read_json(g)
    parts=[np.asarray(x['polyline_xyz_m'],float)[:,:2] for x in obj['boundaries']
           if x['kind']=='perimeter']
    check(parts,'No perimeter in '+str(g))
    q=np.concatenate(parts)
    check(len(q)>0 and np.isfinite(q).all(),'Invalid geometry '+str(g))
    q=np.rint((q-q.min(axis=0))*1000).astype('<i8')
    q=np.unique(q,axis=0)
    shape=hashlib.sha256(q.tobytes()).hexdigest()
    return g.stem.split('_s100_')[0],sha(g),shape


def refs(args):
    return {k:str(getattr(args,k).resolve()) for k in
            ('reference_v78','prior_inventory','reference_v84','reference_v87')}


def completed(ref,budget=None):
    p=read_json(Path(ref)/'protocol.json')
    check(p.get('status')=='complete' and not p.get('smoke'),
          'Need complete non-smoke reference: '+str(ref))
    if budget is not None:
        check(p.get('packet_limit_bytes')==budget,'Reference budget mismatch')
    return p


def history(root,refs_):
    """No scoring. Collect earlier split and inventory identities and visuals."""
    ref=Path(refs_['reference_v78']); p=completed(ref)
    run=Path(p['run']).resolve()
    ip=read_json(Path(refs_['prior_inventory'])/'protocol.json')
    check(Path(ip['reference']).resolve()==ref and ip['split_sha256']==sha(run/'split.csv')
          and not ip['history_errors'],'Prior inventory provenance mismatch')
    old=read_rows(Path(refs_['prior_inventory'])/'inventory.csv')
    names=set(); ids=set(ip['known_roads']); hashes=set(); shapes=set(); csv_hashes=set()
    warnings=[]
    def mark(path,required=False):
        path=Path(path)
        names.add(path.name)
        if not path.is_dir():
            if required:warnings.append('Cannot inspect original split episode: '+str(path))
            return
        try:
            r,h,s=geom_info(path);ids.add(r);hashes.add(h);shapes.add(s)
        except Exception as e:
            if required:warnings.append(str(e))
        if (path/'data.csv').is_file():csv_hashes.add(sha(path/'data.csv'))
    for row in read_rows(run/'split.csv'):
        csv_hashes.add(row['sha256']);mark(row['path'],True)
    # V79 inventory contains prior development candidate layouts whether or not
    # they were included in a particular later run.
    for row in old:
        names.add(row['episode'])
        ids.update(x for x in row['road'].split(';') if x)
        hashes.update(x for x in row['geometry_sha256'].split(';') if x)
        mark(row['path'])
    # Prior split CSVs in the project also identify earlier experimental data.
    for f in sorted(Path.cwd().rglob('split.csv')):
        try:
            for r in read_rows(f):
                if r.get('role') and r.get('path'):
                    mark(r['path'])
                    if r.get('sha256'):csv_hashes.add(r['sha256'])
        except Exception as e:warnings.append(str(f)+': '+str(e))
    # Names appearing in prior V89 visual output file names or CSV rows.
    visual_text=[]
    for d in Path.cwd().glob('v89viz_*'):
        if not d.is_dir():continue
        for f in d.rglob('*'):
            if f.is_file():
                visual_text.append(f.name)
                if f.suffix.lower()=='.csv':visual_text.append(f.read_text(encoding='utf-8-sig'))
    eps=sorted({f.parent.resolve() for f in root.rglob('data.csv')
                if f.parent.name.startswith('robot_dataset_')})
    check(eps,'No extracted robot_dataset_*/data.csv under '+str(root))
    for ep in eps:
        if ep.name.rsplit('_',1)[-1] in VIEWED or any(ep.name in q for q in visual_text):
            mark(ep,True)
    return eps,names,ids,hashes,shapes,csv_hashes,warnings


def inventory(root,refs_):
    eps,names,ids,hashes,shapes,csv_hashes,warnings=history(root,refs_)
    rows=[]
    for ep in eps:
        r=dict(episode=ep.name,path=str(ep),layout='',geometry_sha256='',
               shape_signature='',data_sha256=sha(ep/'data.csv'))
        why=[]
        missing=[f for f in REQ if not (ep/f).is_file()]
        if missing:why.append('missing: '+', '.join(missing))
        try:
            rid,digest,shape=geom_info(ep)
            r.update(layout=rid,geometry_sha256=digest,shape_signature=shape)
            if rid in ids or digest in hashes or shape in shapes:why.append('known layout/geometry')
        except Exception as e:why.append(str(e))
        if ep.name in names or r['data_sha256'] in csv_hashes:why.append('known episode/data')
        r.update(status='blocked' if why else 'candidate',reason='; '.join(why))
        rows.append(r)
    # Any earlier known episode blocks all matching layouts/signatures.
    contaminated=[r for r in rows if 'known' in r['reason']]
    blocked_ids={r['layout'] for r in contaminated if r['layout']}
    blocked_shapes={r['shape_signature'] for r in contaminated if r['shape_signature']}
    for r in rows:
        if r['status']=='candidate' and (r['layout'] in blocked_ids or r['shape_signature'] in blocked_shapes):
            r.update(status='blocked',reason='layout shared with known episode')
    count=pd.Series([r['data_sha256'] for r in rows]).value_counts()
    name_count=pd.Series([r['episode'] for r in rows]).value_counts()
    for r in rows:
        if count[r['data_sha256']]>1 or name_count[r['episode']]>1:
            r.update(status='blocked',reason=r['reason']+'; duplicate copy/episode identity')
    return rows,warnings


def hash_tree(ep):
    """Complete content fingerprint, not just timestamps."""
    ep=Path(ep); records={}
    for p in sorted(ep.rglob('*')):
        if p.is_file():
            records[p.relative_to(ep).as_posix()]=sha(p)
    check(records,'No input files: '+str(ep))
    return records


def verify_files(hashes):
    for f,d in hashes.items():
        check(Path(f).is_file() and sha(f)==d,'Frozen file changed/missing: '+f)


def frozen_context(refs_):
    import torch
    import dwd_v89a as m
    import dwd_v91b as risk
    import dwd_v76b as h
    import dwd_v77a as original
    a,b,v,w,D=h.a,h.b,h.v,h.w,h.D
    D.LIMIT=256
    for name,mod in [('dwd_v89a.py',m),('dwd_v91b.py',risk)]:
        check(sha(mod.__file__)==SOURCE_HASHES[name],'Unexpected source: '+name)
    r78=Path(refs_['reference_v78']); p78=completed(r78)
    check(p78['exact_reference_checked'],'Require exact original V78 replay')
    r84=Path(refs_['reference_v84']);p84=completed(r84,256)
    r87=Path(refs_['reference_v87']);p87=completed(r87,256)
    check(Path(p84['reference']).resolve()==r78 and Path(p87['reference']).resolve()==r84,
          'Calibration reference chain mismatch')
    run=Path(p78['run']).resolve()
    split=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    cols=['sha256','role','group','family','path','status']
    check(set(split.role)=={'train','val'} and set(split.status)=={'native_candidate'}
          and not split.sha256.duplicated().any() and split.groupby('group').role.nunique().max()==1,
          'Original split invalid')
    train,val,seeds,nets,_,_,hashes,cal=a.load_run(run.parent,False,'cpu')
    del nets
    check(split[cols].sort_values('sha256').reset_index(drop=True).equals(
          pd.concat([train,val])[cols].sort_values('sha256').reset_index(drop=True)),
          'Original split mismatch')
    check(set(p78['train_sha'])==set(train.sha256) and set(p78['dev_sha'])==set(val.sha256),
          'Original split identity mismatch')
    lineage=set(pd.read_csv(run/'motion_train_windows.csv').episode)
    check(bool(lineage) and lineage<=set(train.sha256),'Predictor training lineage failed')
    with np.load(run/'motion_residual.npz',allow_pickle=False) as f:
        i=list(f['horizons']).index(2.)
        motion=tuple(f[k][i].copy() for k in ('means','stds','coefficients'))
    check(all(np.isfinite(x).all() for x in motion),'Invalid motion fit')
    fixed=float(read_json(r87/'compact_fits.json')['stable']['fixed_m'])
    fits=read_json(r84/'point_fits.json')
    offsets={'adaptive':fixed,'stable_fixed':fixed,'nominal':fixed,'uncertain':fixed,
             'distance':float(fits['distance']['fixed_m']),
             'polyline':float(fits['polyline']['fixed_m'])}
    check(all(math.isfinite(x) for x in offsets.values()),'Invalid offsets')
    # Retain original artifact provenance and all imported DWD source files.
    for q in (p78,p84,p87):
        verify_files(q['protected_hashes'])
        for f,d in q['protected_hashes'].items():
            check(f not in hashes or hashes[f]==d,'Conflicting original hashes: '+f)
            hashes[f]=d
    hashes={str(Path(f).resolve()):d for f,d in hashes.items()}
    for p in [r78/'protocol.json',r84/'protocol.json',r87/'protocol.json',
              r84/'point_fits.json',r87/'compact_fits.json',run/'split.csv',
              run/'motion_residual.npz',run/'motion_train_windows.csv',
              Path(refs_['prior_inventory'])/'protocol.json',
              Path(refs_['prior_inventory'])/'inventory.csv',Path(__file__)]:
        hashes[str(p.resolve())]=sha(p)
    for name,mod in list(sys.modules.items()):
        if name.startswith('dwd_') and getattr(mod,'__file__',None):
            p=Path(mod.__file__).resolve()
            if str(p) in hashes:check(sha(p)==hashes[str(p)],'Source provenance conflict: '+str(p))
            else:hashes[str(p)]=sha(p)
    verify_files(hashes)
    return SimpleNamespace(m=m,risk=risk,h=h,a=a,b=b,v=v,w=w,original=original,
                           torch=torch,cal=cal,motion=motion,offsets=offsets,
                           hashes=hashes,old_sha=set(split.sha256))


def load_episode(row,c):
    ep=Path(row['path'])
    rid,digest,shape=geom_info(ep)
    check((rid,digest,shape)==(row['layout'],row['geometry_sha256'],row['shape_signature']),
          'Geometry identity changed: '+str(ep))
    check(sha(ep/'data.csv')==row['data_sha256'] and row['data_sha256'] not in c.old_sha,
          'Episode identity overlap/change')
    r=SimpleNamespace(path=str(ep),episode=row['episode'],sha256=row['data_sha256'],
                      family=rid,group=rid,role='external_candidate',status='native_candidate')
    d,t,pos,yaw,cmd=c.v.telemetry(r)
    idx=c.v.load(ep/'world_model/index.json')
    records={c.v.key(z['image']):z for z in idx['records']}
    clouds=c.w.depth(ep,d,t,records)
    road=c.h.perimeter(ep,idx,[records[c.v.key(name)] for name in d.image])
    gs=sorted(ep.glob('world_model/geometry/road_*.json'))
    paint=c.m.raster(c.m.triangles(read_json(gs[0])))
    data=sorted([z for z in c.b.a.read(r,c.cal) if z[4][3]==2.],key=lambda z:z[4][1])
    check(len(d)==len(t)==len(pos)==len(yaw)==len(clouds),'Frame alignment mismatch')
    check(np.isfinite(pos).all() and np.isfinite(yaw).all() and np.isfinite(t).all(),
          'Invalid telemetry')
    check(len(road)>0 and len(paint)>0 and np.isfinite(paint).all(),'Missing benchmark truth')
    check(any(len(q) for q in clouds),'No native observation clouds')
    keys=[]
    for x,u,y,_,key in data:
        sig,i,j,dt=key
        check(sig==r.sha256 and 0<=i<j<len(t) and dt==2.,'Invalid native window key')
        f,move,angle,plan=c.a.get_input(t,pos,yaw,cmd,i,j,dt,c.cal)
        check(np.array_equal(u,plan),'Native future plan drift')
        keys.append([int(i),int(j)])
    check(keys and len({tuple(k) for k in keys})==len(keys),'No eligible or duplicate windows')
    check(all(keys[k][0]<=keys[k+1][0] for k in range(len(keys)-1)),'Window order drift')
    return SimpleNamespace(t=t,pos=pos,yaw=yaw,cmd=cmd,clouds=clouds,road=road,
                           paint=paint,data=data,keys=keys)


def arms_for(budget):
    return CORE+('nominal','uncertain') if budget==512 else CORE


def setup_budget(m,budget):
    m.BUDGET=budget;m.CAP=(budget-2)//4


def packet_update(c,name,p,q,pos,yaw):
    if name=='adaptive':return c.m.adaptive_update(p,q)
    if name=='stable_fixed':return c.m.stable_update(p,q)
    if name=='distance':return c.m.poly_update(p,q,'distance',pos,yaw)
    if name=='polyline':return c.m.poly_update(p,q)
    if name in ('nominal','uncertain'):return c.risk.risk_update(p,q,pos,yaw,name=='uncertain')
    raise ValueError(name)


def decode(c,name,p):
    return c.m.poly_decode(p) if name in ('distance','polyline') else c.m.compact_decode(p)


def self_test():
    import dwd_v89a as m
    import dwd_v91b as risk
    check(sha(m.__file__)==SOURCE_HASHES['dwd_v89a.py'],'V89a source hash mismatch')
    check(sha(risk.__file__)==SOURCE_HASHES['dwd_v91b.py'],'V91b source hash mismatch')
    c=SimpleNamespace(m=m,risk=risk)
    for budget in BUDGETS:
        setup_budget(m,budget)
        t=np.linspace(0,1,101)
        for name in arms_for(budget):
            p=bytes(2 if name in ('distance','polyline') else 6)
            check(packet_update(c,name,p,[],0j,0.)==p,'Empty packet')
            for k in range(3):
                q=np.r_[t+.1*k+1j*(1+.09*np.sin(3*t)),t+.1*k+3j]
                p1=packet_update(c,name,p,q,0j,0.)
                check(p1==packet_update(c,name,p,q,0j,0.),'Nondeterminism')
                check(packet_update(c,name,p1,[],0j,0.)==p1,'Empty update')
                z=decode(c,name,p1)
                check(0<len(z) and np.isfinite(z).all() and len(p1)<=budget,'Decode/cap')
                p=p1
            print(budget,name,'passed',len(p),'bytes',flush=True)
    risk.risk_test(512)
    m.paint_test()
    # Episode pairing and cluster bootstrap are synthetic, not BEV3 results.
    x=pd.DataFrame({'layout':['a','a','b','c','d','e'],'delta':[2.,2.,2.,2.,2.,2.]})
    lo,hi=ci(x.groupby('layout').delta.mean().to_numpy())
    check(lo==hi==2.,'Cluster interval regression')
    check(all(np.isnan(z) for z in ci(np.array([1.,2.]))),'Small-n interval convention')
    print('V92a frozen cores, causal recurrence, budget, empty, determinism and CI checks passed')


def run_episode(row,c,budgets,expected_keys=None):
    e=load_episode(row,c)
    if expected_keys is not None:check(e.keys==expected_keys,'Frozen window list changed')
    rows=[];timing=[];packets=[];poses_log=[]
    for budget in budgets:
        setup_budget(c.m,budget)
        names=arms_for(budget)
        state={name:bytes(2 if name in ('distance','polyline') else 6) for name in names}
        cursor=0
        for x,u,y,_,key in e.data:
            _,i,j,dt=key
            check(cursor<=i,'Noncausal update cursor')
            while cursor<i:
                q=np.asarray(e.clouds[cursor],complex).reshape(-1)
                check(np.isfinite(q).all(),'Invalid fresh geometry')
                for name in names:
                    tic=time.perf_counter_ns()
                    p=packet_update(c,name,state[name],q,e.pos[cursor],e.yaw[cursor])
                    ms=(time.perf_counter_ns()-tic)/1e6
                    check(len(p)<=budget and c.m.BUDGET==budget,'Geometry cap violation')
                    state[name]=p
                    timing.append(dict(episode=row['episode'],layout=row['layout'],
                        budget=budget,arm=name,frame=cursor,packet_bytes=len(p),ms=ms))
                cursor+=1
            info=dict(episode=row['episode'],layout=row['layout'],budget=budget,anchor=i,target=j)
            f,move,angle,plan=c.a.get_input(e.t,e.pos,e.yaw,e.cmd,i,j,dt,c.cal)
            check(np.array_equal(u,plan),'Native plan drift')
            res=c.a.predict(c.motion,f)
            pc=e.pos[i]+(move+complex(*res[:2]))*np.exp(1j*e.yaw[i])
            ph=e.yaw[i]+angle+res[2];tc,th=e.pos[j],e.yaw[j]
            check(np.isfinite(pc) and np.isfinite(ph),'Invalid learned pose')
            poses_log.append(dict(**info,position_cm=float(abs(pc-tc)*100),
                heading_deg=float(abs(np.rad2deg(np.angle(np.exp(1j*(ph-th))))))))
            masks={k:z[0] for k,z in c.b.region_masks(c.torch.from_numpy(x[None]),
                                                (y[2]>0)[None]).items()}
            reps={}
            for name in names:
                z=decode(c,name,state[name])
                check(np.isfinite(z).all(),'Decoded nonfinite geometry')
                packets.append(dict(**info,arm=name,packet_bytes=len(state[name]),decoded_points=len(z)))
                sub=c.m.grid(z)[1] if len(z) else z
                _,normal=c.original.features(z,e.pos[i])
                reps[name]=(z+c.offsets[name]*normal,sub)
            for reg in c.h.REGIONS:
                mask=masks[reg]
                for target_kind,truth,index in [('perimeter',e.road,0),('paint_area',e.paint,1)]:
                    ref=c.h.restrict(c.h.local(truth,tc,th),mask)
                    for pose,(center,angle_) in [('learned',(pc,ph)),('oracle',(tc,th))]:
                        for name in names:
                            z=reps[name][index]
                            pred=c.h.restrict(c.h.local(z,center,angle_),mask)
                            arm=name if index==0 else ('stable_grid' if name=='stable_fixed' else name+'_grid')
                            rows.append(dict(**info,region=reg,target_kind=target_kind,pose=pose,
                                             arm=arm,decoded_count=len(z),**c.h.continuous(pred,ref)))
        print(row['episode'],budget,'bytes',len(e.keys),'matched windows',flush=True)
    return rows,timing,packets,poses_log


def ci(values,seed=9201):
    values=np.asarray(values,float)
    if len(values)<5:return float('nan'),float('nan')
    rng=np.random.default_rng(seed)
    b=rng.choice(values,size=(10000,len(values)),replace=True).mean(axis=1)
    return tuple(np.percentile(b,[2.5,97.5]))


def report(out,rows,timing,packets,poses,c):
    w=pd.DataFrame(rows)
    match=['episode','layout','budget','anchor','target','region','target_kind','pose']
    check(not w.duplicated(match+['arm']).any(),'Duplicate scored window')
    for key,z in w.groupby(match,sort=False):
        expected=arms_for(key[2])
        if key[6]=='paint_area':expected=tuple('stable_grid' if k=='stable_fixed' else k+'_grid' for k in expected)
        check(set(z.arm)==set(expected) and z.ny.nunique()==1,'Unmatched scoring rows or targets')
    w.to_csv(out/'windows.csv',index=False)
    # Use identical V76b aggregation: sum within episodes then F1; separate
    # budgets and attach frozen layout identities.
    layout=w[['episode','layout']].drop_duplicates()
    check(not layout.episode.duplicated().any(),'Episode/layout ambiguity')
    ep=pd.concat([c.h.aggregate(g).assign(budget=int(k)) for k,g in w.groupby('budget')],
                 ignore_index=True).merge(layout,on='episode',validate='many_to_one')
    ep.to_csv(out/'episodes.csv',index=False)
    ep['F2p5_pct']=100*ep['F2.5']
    keys=['budget','target_kind','region','pose','arm']
    summary=ep.groupby(keys).F2p5_pct.agg(n_total='size',n='count',F2p5_pct='mean').reset_index()
    layouts=ep.groupby(keys+['layout']).F2p5_pct.agg(n='count',F2p5_pct='mean').reset_index()
    layouts.to_csv(out/'layouts.csv',index=False)
    ls=layouts.groupby(keys).F2p5_pct.agg(n_layouts='count',equal_layout_F2p5_pct='mean').reset_index()
    summary=summary.merge(ls,on=keys,validate='one_to_one')
    summary.to_csv(out/'summary.csv',index=False)
    pairs=[]
    for group,z in ep.groupby(keys[:-1]):
        p=z.pivot(index=['episode','layout'],columns='arm',values='F2p5_pct')
        budget,target,region,pose=group
        suffix='_grid' if target=='paint_area' else ''
        for arm in ['adaptive']+(['uncertain'] if budget==512 else []):
            arm+=suffix
            for ref in ['stable_grid' if suffix else 'stable_fixed','distance'+suffix,'polyline'+suffix]+(
                ['nominal'+suffix,'adaptive'+suffix] if arm.startswith('uncertain') else []):
                check(arm in p and ref in p,'Missing comparison arm')
                pair=p[[arm,ref]].dropna()
                delta=pair[arm]-pair[ref]
                by_layout=delta.groupby(level='layout').mean()
                elo,ehi=ci(delta.to_numpy());llo,lhi=ci(by_layout.to_numpy())
                pairs.append(dict(**dict(zip(keys[:-1],group)),arm=arm,reference=ref,
                  n_episodes=len(delta),n_layouts=len(by_layout),undefined_pairs=len(p)-len(delta),
                  delta_pp=delta.mean(),episode_low95=elo,episode_high95=ehi,
                  equal_layout_delta_pp=by_layout.mean(),layout_low95=llo,layout_high95=lhi,
                  wins=int((delta>1e-10).sum()),losses=int((delta< -1e-10).sum()),
                  ties=int((abs(delta)<=1e-10).sum())))
    df=pd.DataFrame(pairs);df.to_csv(out/'paired.csv',index=False)
    t=pd.DataFrame(timing);t.to_csv(out/'timing.csv',index=False)
    p=pd.DataFrame(packets);p.to_csv(out/'packet_bytes.csv',index=False)
    pd.DataFrame(poses).to_csv(out/'pose_errors.csv',index=False)
    bs=p.groupby(['budget','arm']).packet_bytes.agg(mean='mean',min='min',max='max').reset_index()
    bs['utilization_pct']=100*bs['mean']/bs.budget
    bs.to_csv(out/'packet_summary.csv',index=False)
    ts=t.groupby(['budget','arm']).ms.agg(mean='mean',median='median',p95=lambda x:x.quantile(.95),
                                            p99=lambda x:x.quantile(.99),max='max').reset_index()
    ts.to_csv(out/'timing_summary.csv',index=False)
    print('\nHistorical-only F1 at 2.5 cm (%) | equal episode and layout weights')
    print(summary[summary.region=='historical_only'].round(3).to_string(index=False))
    print('\nPaired historical-only differences (percentage points). Layout CIs use independent clusters; <5 layouts => NaN.')
    print(df[df.region=='historical_only'].round(3).to_string(index=False))
    print('\nActual bytes at anchors\n',bs.round(3).to_string(index=False))
    print('\nUpdate-only wall time (ms)\n',ts.round(3).to_string(index=False))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    for k in ('inventory','freeze','evaluate','self-test'):
        mode.add_argument('--'+k,action='store_true')
    ap.add_argument('--root',type=Path,default=Path(r'C:\BEV model3'))
    ap.add_argument('--out',type=Path)
    ap.add_argument('--inventory-dir',type=Path,default=Path('v92a_inventory'))
    ap.add_argument('--manifest',type=Path,default=Path('v92a_frozen/manifest.json'))
    ap.add_argument('--exploratory',action='store_true',help='Allow previously inspected layouts, not missing or duplicate data')
    ap.add_argument('--confirm-unseen',action='store_true',help='Confirm candidate layouts were not previously inspected/scored')
    ap.add_argument('--exclude-layout',action='append',default=[],help='Previously inspected layout or shape equivalent; repeat')
    ap.add_argument('--reference-v78',type=Path,default=Path('v78a_20261219_000949_883210'))
    ap.add_argument('--prior-inventory',type=Path,default=Path('v79a_inventory_20261219_012540_180299'))
    ap.add_argument('--reference-v84',type=Path,default=Path('v84a_b256_20261219_130908_606604'))
    ap.add_argument('--reference-v87',type=Path,default=Path('v87a_fix2_b256_20261219_224625_811024'))
    args=ap.parse_args()
    if args.self_test:return self_test()
    if args.inventory:
        rows,warnings=inventory(args.root.resolve(),refs(args))
        out=new_dir(args.out or 'v92a_inventory')
        pd.DataFrame(rows).to_csv(out/'inventory.csv',index=False)
        write_json(out/'protocol.json',dict(root=str(args.root.resolve()),refs=refs(args),
            warnings=warnings,inventory_sha256=sha(out/'inventory.csv'),note='No scores computed.'))
        d=pd.DataFrame(rows)
        print(d[['episode','layout','status','reason']].to_string(index=False))
        print('\n',d.groupby(['layout','status']).size().to_string())
        print('Training/history inspection warnings:',warnings)
        print('Saved',out);return
    if args.freeze:
        check(args.confirm_unseen != args.exploratory,'Choose exactly one of --confirm-unseen or --exploratory')
        ip=read_json(args.inventory_dir/'protocol.json')
        check(sha(args.inventory_dir/'inventory.csv')==ip['inventory_sha256'],'Inventory changed')
        check(not ip['warnings'],'Prior history incomplete; resolve inventory warnings first')
        check(ip['root']==str(args.root.resolve()) and ip['refs']==refs(args),'Inventory paths changed')
        rows,warnings=inventory(args.root.resolve(),refs(args))
        check(not warnings,'History inspection failed: '+str(warnings))
        original=read_rows(args.inventory_dir/'inventory.csv')
        check(original==rows,'Inventory changed; regenerate before freezing')
        exclude=set(args.exclude_layout)
        check(exclude<=set(r['layout'] for r in rows),'Unknown exclusion layout')
        excluded_shapes={r['shape_signature'] for r in rows if r['layout'] in exclude}
        allowed={'known layout/geometry','known episode/data','layout shared with known episode'}
        def eligible(r):
            return r['status']=='candidate' or (args.exploratory and
                bool(r['reason']) and set(r['reason'].split('; '))<=allowed)
        selected=[r for r in rows if eligible(r) and r['layout'] not in exclude
                  and r['shape_signature'] not in excluded_shapes]
        check(selected,'No eligible unseen candidate episodes. Collect fresh layouts; do not force inclusion.')
        # Guard against duplicate shape signatures assigned different layout IDs.
        byshape={}
        for r in selected:byshape.setdefault(r['shape_signature'],set()).add(r['layout'])
        check(all(len(v)==1 for v in byshape.values()),
              'Equivalent layout IDs in candidates; exclude duplicate layout(s) before freeze')
        c=frozen_context(refs(args))
        errors=[]
        for r in selected:
            print('Preflight (no scores):',r['episode'],flush=True)
            try:
                e=load_episode(r,c)
                r['windows']=e.keys
                del e
                r['files']=hash_tree(r['path'])
            except Exception as e:
                errors.append(dict(episode=r['episode'],error=repr(e)))
        if errors:
            for e in errors:print(e)
            raise RuntimeError('Native loader failed. Fix missing exports; no fallback/no silent exclusions.')
        out=new_dir(args.out or ('v92a_exploratory_frozen' if args.exploratory else 'v92a_frozen'))
        verify_files(c.hashes)
        manifest=dict(evaluation_type='exploratory_previously_inspected' if args.exploratory else 'unseen_candidate',status='frozen_before_scores',root=ip['root'],refs=ip['refs'],
            inventory_sha256=ip['inventory_sha256'],source_hashes=SOURCE_HASHES,
            protected_hashes=c.hashes,excluded_layouts=sorted(exclude),budgets=list(BUDGETS),
            episodes=selected,offsets=c.offsets,notes=[
                ('Previously inspected layouts: exploratory only, not independent validation.' if args.exploratory else 'Unseen candidate evaluation subject to provenance limitations.'),
                'Historical-only mask is an observed-support proxy, not ground-truth occlusion.',
                'Logged future PWM and intervals are supplied plans; simulator pose and semantic depth through anchor are privileged.',
                'V60a regularized linear motion residual; no neural controller used in these arms.',
                'Exact road IDs, file hashes, translation-normalized signatures and user review; geometric independence not proved.',
                'No tuning, selection or early stopping on evaluation outcomes. Layout bootstrap descriptive, no multiplicity adjustment.',
                'Geometry packet cap only; model parameters, working memory, and preprocessing are excluded.'])
        write_json(out/'manifest.json',manifest)
        (out/'manifest.sha256').write_text(sha(out/'manifest.json')+'\n',encoding='ascii')
        print('FROZEN',len(selected),'episodes /',len({r['layout'] for r in selected}),
              'layouts /',sum(len(r['windows']) for r in selected),'windows')
        print('Saved',out);return
    manifest=read_json(args.manifest)
    check((manifest.get('evaluation_type')=='exploratory_previously_inspected')==args.exploratory,'Use --exploratory for exploratory manifests only')
    check(sha(args.manifest)==args.manifest.with_name('manifest.sha256').read_text().strip(),
          'Manifest changed after freeze')
    check(manifest['status']=='frozen_before_scores' and manifest['budgets']==list(BUDGETS)
          and manifest['source_hashes']==SOURCE_HASHES,'Invalid frozen protocol')
    verify_files(manifest['protected_hashes'])
    c=frozen_context(manifest['refs'])
    check(c.offsets==manifest['offsets'] and c.hashes==manifest['protected_hashes'],
          'Frozen dependencies or offsets changed')
    self_test()
    out=new_dir(args.out or stamped('v92a_exploratory' if args.exploratory else 'v92a_external'))
    (out/'manifest.json').write_bytes(args.manifest.read_bytes())
    write_json(out/'protocol.json',dict(evaluation_type=manifest.get('evaluation_type','unseen_candidate'),status='running',manifest_sha256=sha(args.manifest),
        manifest=str(args.manifest.resolve()),budgets=list(BUDGETS),notes=manifest['notes']))
    rows=[];timing=[];packets=[];pose=[]
    for r in manifest['episodes']:
        check(hash_tree(r['path'])==r['files'],'Frozen episode files changed: '+r['episode'])
        a,b,d,e=run_episode(r,c,BUDGETS,r['windows'])
        rows.extend(a);timing.extend(b);packets.extend(d);pose.extend(e)
        check(hash_tree(r['path'])==r['files'],'Episode changed during evaluation')
    check(rows,'No results')
    verify_files(manifest['protected_hashes'])
    report(out,rows,timing,packets,pose,c)
    p=read_json(out/'protocol.json');p.update(status='complete',
        episodes=len(manifest['episodes']),layouts=len({r['layout'] for r in manifest['episodes']}),
        windows=sum(len(r['windows']) for r in manifest['episodes']))
    write_json(out/'protocol.json',p)
    print('Saved',out)


if __name__=='__main__':main()
