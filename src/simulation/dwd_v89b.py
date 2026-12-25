"""V89b: frozen V89a rate-distortion benchmark; no retraining.
Place alongside dwd_v89a.py and its original dependencies.
Geometry packets only are budgeted; predictor, telemetry, temporary workspace
and diagnostic unlimited history are not included. Original V89a is unchanged.
"""
import argparse, hashlib, json, sys, struct, time
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import dwd_v89a as m
from dwd_v89a import (check,original_xy,poly_update,poly_decode,stable_update,
    compact_decode,adaptive_update,grid,diagnostics,raster,triangles)
SHA='0713423a2c02642a73418301822196c8ef968ccfe9d929f2d71da99100c33177'
ARMS=['adaptive','stable_fixed','distance','polyline']
PAINT=['adaptive_grid','stable_grid','distance_grid','polyline_grid']

def self_test(budget):
    m.BUDGET=budget
    m.CAP=(budget-2)//4
    t=np.linspace(0,1,101)
    for name,fn,decode,empty in [
        ('adaptive',adaptive_update,compact_decode,bytes(6)),
        ('stable_fixed',stable_update,compact_decode,bytes(6)),
        ('distance',lambda p,q:poly_update(p,q,'distance',0j,0.),poly_decode,bytes(2)),
        ('polyline',poly_update,poly_decode,bytes(2))]:
        p=empty
        check(fn(p,[])==p,'Empty initial update')
        for k in range(6):
            q=np.r_[t+.1*k+1j*(1+.09*np.sin(3*t)),t+.1*k+3j,t*.35+2j]
            result=fn(p,q)
            check(result==fn(p,q) and fn(result,[])==result,'Non-deterministic update')
            z=decode(result)
            check(len(result)<=budget and len(z)>0 and np.isfinite(z).all(),'Budget/geometry')
            check(m.BUDGET==budget,'Budget mutated')
            p=result
        print(name, 'recurrence/determinism/empty/cap passed:',len(p),'bytes')
    m.paint_test()

def paired(delta,smoke):
    delta=np.asarray(delta,float)
    check(len(delta)>0 and np.isfinite(delta).all(),'Invalid paired deltas')
    n=len(delta)
    lo=hi=np.nan
    if n>=5 and not smoke:
        lo,hi=np.percentile(np.random.default_rng(87).choice(delta,(10000,n)).mean(1),[2.5,97.5])
    return dict(n=n,delta_pp=delta.mean(),low95=lo,high95=hi,
                wins=int((delta>0).sum()),losses=int((delta<0).sum()),ties=int((delta==0).sum()))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for flag,folder in [
        ('reference-v78','v78a_20261219_000949_883210'),
        ('inventory','v79a_inventory_20261219_012540_180299'),
        ('reference-v84','v84a_b256_20261219_130908_606604'),
        ('reference-v87','v87a_fix2_b256_20261219_224625_811024')]:
        ap.add_argument('--'+flag,type=Path,default=Path(folder))
    ap.add_argument('--budget',type=int,choices=[120,128,256,512,720,768,1024],default=120)
    ap.add_argument('--reference-v89',type=Path,help='Full original 256-byte V89a result directory')
    ap.add_argument('--run',type=Path)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    check(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==SHA,'Frozen V89a source differs')
    self_test(args.budget)
    if args.self_test:return
    import torch
    import dwd_v77a as original
    import dwd_v78a as replay
    import dwd_v76b as h
    a,b,v,w,D=h.a,h.b,h.v,h.w,h.D
    sha=replay.sha
    D.LIMIT=256
    reference=args.reference_v78.resolve()
    protocol=json.loads((reference/'protocol.json').read_text())
    check(protocol['status']=='complete' and not protocol['smoke'] and protocol['exact_reference_checked'],'Require full verified V78A run')
    if args.run is None:args.run=Path(protocol['run'])
    run = (args.run or D.DEFAULT).resolve()
    # V77A uses V60B split and the V56A parent loader. No new splits or test scanning.
    cols = ['sha256', 'role', 'group', 'family', 'path', 'status']
    split = pd.read_csv(run/'split.csv', dtype=str, keep_default_na=False)
    check(set(split.role)=={'train','val'} and set(split.status)=={'native_candidate'}
          and not split.sha256.duplicated().any() and split.groupby('group').role.nunique().max()==1
          and not any('bev model1' in s.lower() for s in split.path), 'Invalid V60B split')
    train, val, legacy_seeds, unused, refs, expected, hashes, cal = a.load_run(run.parent, False, 'cpu')
    del unused
    norm = lambda d: d[cols].sort_values('sha256').reset_index(drop=True)
    check(norm(split).equals(norm(pd.concat([train,val]))), 'Original split mismatch')
    files = [run/k for k in ('split.csv','motion_residual.npz','motion_train_windows.csv','windows.csv')]
    lineage = set(pd.read_csv(files[2]).episode)
    check(bool(lineage) and lineage <= set(train.sha256), 'Motion training lineage invalid')
    with np.load(files[1], allow_pickle=False) as f:
        i = list(f['horizons']).index(2.)
        motion = tuple(f[k][i] for k in ('means','stds','coefficients'))
    files += [run/f'seed_{s}'/'matched.pt' for s in legacy_seeds]
    check(str(run)==str(Path(protocol['run']).resolve()),'Run mismatch')
    check(set(protocol['dev_sha'])==set(val.sha256) and set(protocol['train_sha'])==set(train.sha256),'Split drift')
    files += [reference/'protocol.json',reference/'windows.csv',Path(__file__)]
    files += [Path(m.__file__) for name,m in list(sys.modules.items()) if name.startswith('dwd_') and getattr(m,'__file__',None)]
    hashes.update({str(f.resolve()):sha(f) for f in files})
    for f,digest in protocol['protected_hashes'].items():
        check(Path(f).is_file() and sha(f)==digest,'V78A protected input drift: '+f)
    hashes.update(protocol['protected_hashes'])
    check(args.reference_v84 is not None,'Supply --reference-v84')
    rd84=args.reference_v84.resolve()
    pr84=json.loads((rd84/'protocol.json').read_text())
    check(pr84['status']=='complete' and not pr84['smoke'] and pr84['packet_limit_bytes']==256,'Invalid V84 reference')
    check(Path(pr84['reference']).resolve()==reference,'V84 reference mismatch')
    for f,digest in pr84['protected_hashes'].items():
        check(Path(f).is_file() and sha(f)==digest,'V84 protected input drift: '+f)
    hashes.update(pr84['protected_hashes'])
    hashes.update({str(f):sha(f) for f in [rd84/'point_fits.json',rd84/'packet_bytes.csv',rd84/'protocol.json']})
    fits={k:(float(v['fixed_m']),np.asarray(v['coefficients'],float)) for k,v in json.loads((rd84/'point_fits.json').read_text()).items()}
    check(set(fits)=={'point_recent','point_coverage','fourier','polyline','action','distance'},'Fit names mismatch')
    check(all(np.isfinite(f) and c.shape==(5,) and np.isfinite(c).all() for f,c in fits.values()),'Invalid fits')
    from types import SimpleNamespace
    check(args.inventory is not None,'Supply --inventory V79A directory')
    inv=args.inventory.resolve()
    ip=json.loads((inv/'protocol.json').read_text())
    check(Path(ip['reference']).resolve()==reference and ip['split_sha256']==sha(run/'split.csv') and not ip['history_errors'],'Inventory reference mismatch')
    inventory=pd.read_csv(inv/'inventory.csv',dtype=str,keep_default_na=False)
    candidates=inventory[inventory.status=='review_candidate']
    check(len(candidates)>0 and not candidates.episode.duplicated().any(),'Invalid candidates')
    hashes.update({str(f):sha(f) for f in (inv/'protocol.json',inv/'inventory.csv')})
    rd=args.reference_v87.resolve()
    prot=json.loads((rd/'protocol.json').read_text())
    check(prot['status']=='complete' and not prot['smoke'] and prot['packet_limit_bytes']==256
          and Path(prot['reference']).resolve()==rd84,'Invalid V87a reference')
    for f,digest in prot['protected_hashes'].items():
        check(Path(f).is_file() and sha(f)==digest,'V87a protected file changed '+f)
    hashes.update(prot['protected_hashes'])
    for name in ('protocol.json','audit_windows.csv','packet_bytes.csv','compact_fits.json'):
        hashes[str(rd/name)]=sha(rd/name)
    fixed=float(json.loads((rd/'compact_fits.json').read_text())['stable']['fixed_m'])
    ids=['episode','layout','anchor','target']
    expected=pd.read_csv(rd/'packet_bytes.csv').set_index(ids)
    check(expected.index.is_unique,'Duplicate V87a windows')
    # Locate a complete 256-byte V89a reference without guessing among multiple runs.
    ref89=args.reference_v89
    if ref89 is None:
        found=[]
        for p in sorted(Path.cwd().glob('v89a_b256_*')):
            if (p/'protocol.json').is_file():
                q=json.loads((p/'protocol.json').read_text())
                if q.get('status')=='complete' and not q.get('smoke') and q.get('packet_limit_bytes')==256:
                    found.append(p)
        check(len(found)==1,'Supply --reference-v89 with the complete V89a 256-byte folder')
        ref89=found[0]
    ref89=ref89.resolve()
    p89=json.loads((ref89/'protocol.json').read_text())
    check(p89['status']=='complete' and not p89['smoke'] and p89['packet_limit_bytes']==256
          and Path(p89['reference']).resolve()==rd,'Invalid V89a reference')
    for f,digest in p89['protected_hashes'].items():
        check(Path(f).is_file() and sha(f)==digest,'V89a protected input drift: '+f)
    hashes.update(p89['protected_hashes'])
    for name in ('protocol.json','packet_bytes.csv','audit_windows.csv','paint_windows.csv','audit_episodes.csv','paint_episodes.csv'):
        hashes[str(ref89/name)]=sha(ref89/name)
    ref_packets=pd.read_csv(ref89/'packet_bytes.csv').set_index(ids)
    check(ref_packets.index.is_unique and set(ref_packets.index)==set(expected.index),'V89a window drift')
    out=Path(f'v89b_b{args.budget}_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    meta=dict(status='running',smoke=args.smoke,packet_limit_bytes=args.budget,reference=str(rd),
        reference_v89=str(ref89),v89a_sha256=SHA,protected_hashes=hashes,
        note='Frozen algorithms and motion; same fixed offsets and windows. Geometry cap only; raw history diagnostic excluded. Repeated development layouts, exploratory.')
    replay.write_json(out/'protocol.json',meta)
    def predict(t,pos,yaw,cmd,key,u):
        _,i,j,dt=key
        f,move,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,dt,cal)
        check(np.array_equal(u,plan),'Plan drift')
        res=a.predict(motion,f)
        pc=pos[i]+(move+complex(*res[:2]))*np.exp(1j*yaw[i])
        ph=yaw[i]+angle+res[2]
        return pc,ph
    rows=[];packets=[];paint_rows=[];alignment=[];timing=[];adaptive_log=[]
    for road_id,group in candidates.groupby('road',sort=True):
        for rr in (group.head(1) if args.smoke else group).itertuples(index=False):
            ep=Path(rr.path)
            gs=sorted(ep.glob('world_model/geometry/road_*.json'))
            check(len(gs)==1 and sha(gs[0])==rr.geometry_sha256 and gs[0].stem.split('_s100_')[0]==road_id,'Geometry changed')
            check(not rr.prior_roles and not rr.missing and rr.known_road_or_hash_overlap.lower()=='false','Candidate not eligible')
            r=SimpleNamespace(path=str(ep),episode=rr.episode,sha256=sha(ep/'data.csv'),family=road_id,group=road_id,role='external_candidate',status='native_candidate')
            check(r.sha256 not in set(train.sha256)|set(val.sha256),'Episode identity overlap')
            d,t,pos,yaw,cmd=v.telemetry(r)
            idx=v.load(ep/'world_model/index.json')
            records={v.key(z['image']):z for z in idx['records']}
            clouds=w.depth(ep,d,t,records)
            road=h.perimeter(ep,idx,[records[v.key(name)] for name in d.image])
            data=sorted([z for z in b.a.read(r,cal) if z[4][3]==2.],key=lambda z:z[4][1])
            road_tree=cKDTree(original_xy(road))
            paint=raster(triangles(json.loads(gs[0].read_text(encoding='utf-8-sig'))))
            md=np.median(road_tree.query(original_xy(paint))[0])*100
            print('Paint grid points',len(paint),'median perimeter distance (cm)',round(md,3),flush=True)
            cursor=0
            st=struct.pack('<Hhh',0,0,0)
            adaptive=st
            history=[]
            dist=poly=struct.pack('<H',0)
            for x,u,y,_,key in (data[:1] if args.smoke else data):
                sig,i,j,dt=key
                check(sig==r.sha256 and cursor<=i<j,'Window mismatch')
                while cursor<i:
                    cloud=np.asarray(clouds[cursor],complex)
                    history.append(cloud.copy())
                    log={}
                    def update(name,packet,fn):
                        tic=time.perf_counter_ns()
                        packet=fn(packet)
                        check(len(packet)<=args.budget,'Packet overflow: '+name)
                        timing.append(dict(episode=rr.episode,frame=cursor,arm=name,
                            packet_bytes=len(packet),ms=(time.perf_counter_ns()-tic)/1e6))
                        return packet
                    adaptive=update('adaptive',adaptive,lambda p:adaptive_update(p,cloud,log))
                    st=update('stable_fixed',st,lambda p:stable_update(p,cloud))
                    poly=update('polyline',poly,lambda p:poly_update(p,cloud))
                    dist=update('distance',dist,lambda p:poly_update(p,cloud,'distance',pos[cursor],yaw[cursor]))
                    adaptive_log.append(dict(episode=rr.episode,frame=cursor,**log))
                    cursor+=1
                info=dict(zip(ids,[rr.episode,road_id,i,j]))
                sizes=dict(stable_bytes=len(st),polyline_bytes=len(poly),distance_bytes=len(dist),adaptive_bytes=len(adaptive))
                check(tuple(info.values()) in expected.index,'Unexpected window')
                raw=np.concatenate(history) if history else np.empty(0,complex)
                raw=np.unique(raw)
                packets.append(dict(**info,**sizes,raw_points=len(raw)))
                snap,thin,_=grid(raw)
                arms=dict(raw_history=raw,snap_keep=snap,rounded_history=np.unique(snap))
                probes={}
                for tag,z,offset in [('raw',raw,fixed),('stable',compact_decode(st),fixed),
                                     ('adaptive',compact_decode(adaptive),fixed),
                                     ('distance',poly_decode(dist),fits['distance'][0]),
                                     ('polyline',poly_decode(poly),fits['polyline'][0])]:
                    if tag!='raw':
                        arms[tag+'_raw']=z
                        arms['stable_fixed' if tag=='stable' else tag]=z+offset*original.features(z,pos[i])[1]
                    sub=thin if tag=='raw' else grid(z)[1]
                    normal=original.features(sub,pos[i])[1]
                    arms[tag+'_grid']=sub
                    arms[tag+'_common']=sub+fixed*normal
                    probes[tag]=(sub,normal)
                pc,ph=predict(t,pos,yaw,cmd,key,u)
                tc,th=pos[j],yaw[j]
                poses=dict(learned=(pc,ph),oracle=(tc,th))
                masks={k:z[0] for k,z in b.region_masks(torch.from_numpy(x[None]),(y[2]>0)[None]).items()}
                for tag,(sub,normal) in probes.items():
                    alignment.append(dict(**info,arm=tag,**diagnostics(sub,pos[i],road_tree,road,normal,pc,ph,tc,th,masks['historical_only'],h)))
                for reg in h.REGIONS:
                    mask=masks[reg]
                    paint_ref=h.restrict(h.local(paint,tc,th),mask)
                    for pose,(center,angle) in poses.items():
                        for tag,(sub,_) in probes.items():
                            p=h.restrict(h.local(sub,center,angle),mask)
                            paint_rows.append(dict(**info,region=reg,target_kind='paint_area',arm=tag+'_grid',
                                pose=pose,decoded_count=len(sub),**h.continuous(p,paint_ref)))
                    ref=h.restrict(h.local(road,tc,th),mask)
                    for pose,(center,angle) in poses.items():
                        for name,z in arms.items():
                            pred=h.restrict(h.local(z,center,angle),mask)
                            rows.append(dict(**info,region=reg,target_kind='perimeter',arm=name,pose=pose,
                                             decoded_count=len(z),**h.continuous(pred,ref)))
            print(rr.episode,min(len(data),1) if args.smoke else len(data),flush=True)
    check(bool(rows),'No eligible evaluation windows')
    pk=pd.DataFrame(packets)
    observed=pk.set_index(ids).index
    check(observed.is_unique and (set(observed)<=set(expected.index) if args.smoke else set(observed)==set(expected.index)),'Development window drift')
    df=pd.DataFrame(rows); pw=pd.DataFrame(paint_rows)
    keys=ids+['region','target_kind','arm','pose']
    matched_reference={}
    for frame,filename in [(df,'audit_windows.csv'),(pw,'paint_windows.csv')]:
        new=frame.set_index(keys).sort_index()
        old=pd.read_csv(ref89/filename)
        old=old[old.arm.isin(frame.arm.unique())].set_index(keys).sort_index()
        check(new.index.is_unique and old.index.is_unique,'Duplicate metric keys')
        if args.smoke:old=old.loc[new.index]
        check(new.index.equals(old.index),'Reference metric windows drift')
        if args.budget==256:
            pd.testing.assert_frame_equal(new,old[new.columns],check_dtype=False,rtol=1e-10,atol=1e-10)
        matched_reference[filename]=old.reset_index()
        frame.to_csv(out/filename,index=False)
    bytecols=['stable_bytes','distance_bytes','polyline_bytes','adaptive_bytes']
    if args.budget==256:
        pd.testing.assert_frame_equal(pk.set_index(ids)[bytecols].sort_index(),
            ref_packets.loc[observed,bytecols].sort_index(),check_dtype=False)
    pk.to_csv(out/'packet_bytes.csv',index=False)
    fields=['episode','region','arm','pose','target_kind','nx','ny','d20_sum','e20_sum']+[p+str(tol) for tol in h.TOLS for p in ('px','ry')]
    comparisons=[]; cross=[]; summaries=[]
    for target,frame,arms,filename in [('asphalt',df,ARMS,'audit_episodes.csv'),('paint',pw,PAINT,'paint_episodes.csv')]:
        result=pd.concat([h.aggregate(g[fields]).assign(layout=k) for k,g in frame.groupby('layout')],ignore_index=True)
        result.to_csv(out/filename,index=False)
        hist=result[(result.region=='historical_only')&result.arm.isin(arms)]
        old_windows=matched_reference['audit_windows.csv' if target=='asphalt' else 'paint_windows.csv']
        old=pd.concat([h.aggregate(g[fields]).assign(layout=k) for k,g in old_windows.groupby('layout')],ignore_index=True)
        old=old[(old.region=='historical_only')&old.arm.isin(arms)]
        for pose,g in hist.groupby('pose'):
            wide=g.pivot(index=['layout','episode'],columns='arm',values='F2.5')*100
            ref=old[old.pose==pose].pivot(index=['layout','episode'],columns='arm',values='F2.5')*100
            ref=ref.loc[wide.index]
            check(not wide.isna().any().any() and not ref.isna().any().any(),'Missing paired results')
            for arm in arms:
                summaries.append(dict(target=target,pose=pose,arm=arm,budget=args.budget,n=len(wide),
                    F2p5_pct=wide[arm].mean(),F2p5_256_pct=ref[arm].mean()))
                cross.append(dict(target=target,pose=pose,arm=arm,budget=args.budget,reference_budget=256,
                                  **paired(wide[arm]-ref[arm],args.smoke)))
            for arm in arms[1:]:
                comparisons.append(dict(target=target,pose=pose,arm=arms[0],reference=arm,
                    **paired(wide[arms[0]]-wide[arm],args.smoke)))
    summary=pd.DataFrame(summaries)
    summary.to_csv(out/'budget_summary.csv',index=False)
    comp=pd.DataFrame(comparisons);comp.to_csv(out/'adaptive_paired.csv',index=False)
    pd.DataFrame(cross).to_csv(out/'budget_comparison.csv',index=False)
    pd.DataFrame(alignment).to_csv(out/'alignment_windows.csv',index=False)
    pd.DataFrame(adaptive_log).to_csv(out/'adaptive_frames.csv',index=False)
    tim=pd.DataFrame(timing);tim.to_csv(out/'frame_timing.csv',index=False)
    check(tim.packet_bytes.max()<=args.budget and pk[bytecols].max().max()<=args.budget,'Budget overflow')
    sizes=pk[bytecols].agg(['mean','min','max']).T
    sizes['mean_256']=ref_packets.loc[observed,bytecols].mean()
    sizes.to_csv(out/'packet_summary.csv')
    print('Historical F1 at 2.5 cm (%) | equal episode weights')
    print(summary.round(4).to_string(index=False))
    print('Anchor packet bytes');print(sizes.round(2).to_string())
    print('Frame update timing (ms)');print(tim.groupby('arm').ms.agg(['mean','median','max']).round(3).to_string())
    print(comp.round(3).to_string(index=False))
    check(all(sha(f)==digest for f,digest in hashes.items()),'Protected input changed')
    meta.update(status='complete',windows=len(pk),episodes=df.episode.nunique(),
        max_packet_bytes=int(tim.packet_bytes.max()),exact_256_replay=(args.budget==256))
    replay.write_json(out/'protocol.json',meta)
    print('Saved',out.resolve())

if __name__=='__main__':main()
