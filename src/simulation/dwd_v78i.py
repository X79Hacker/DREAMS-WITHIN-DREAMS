"""V78I visual geometry audit with inherited frozen robustness replay. Development only; no fitting or closed-loop control."""
import argparse, sys, json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

def check(ok,msg):
    if not ok: raise RuntimeError(msg)

def local(z,p,y):
    return (z-p)*np.exp(-1j*y)

def world(z,p,y):
    return z*np.exp(1j*y)+p

def displacement(z, ref, n, moved):
    # Fixed oracle nearest correspondence; normal oriented as V77A.
    good=abs(n)>0
    g=(z-ref)[good]; e=(moved-z)[good]; n=n[good]
    gn=(g*n.conj()).real; gt=(g*n.conj()).imag
    en=(e*n.conj()).real; et=(e*n.conj()).imag
    def mean(x): return float(np.mean(x)) if len(x) else np.nan
    return dict(normal_points=len(n),normal_cm=100*mean(gn),tangent_cm=100*mean(gt),
        abs_normal_cm=100*mean(abs(gn)),abs_tangent_cm=100*mean(abs(gt)),
        pose_normal_cm=100*mean(en),pose_tangent_cm=100*mean(et),
        cancellation_cm2=-20000*mean((g*e.conj()).real),
        geometry_mse_cm2=10000*mean(abs(g)**2),pose_mse_cm2=10000*mean(abs(e)**2),
        combined_mse_cm2=10000*mean(abs(g+e)**2))

def self_test():
    z=np.arange(40)*.025+.5j; ref=z+.06j; n=np.ones(len(z))*1j
    moved=world(local(z,-.06j,0),0j,0)
    d=displacement(z,ref,n,moved)
    check(np.isclose(d['normal_cm'],-6) and np.isclose(d['combined_mse_cm2'],0),'Cancellation test')
    check(np.isclose(d['cancellation_cm2'],72),'Cross term test')
    check(np.allclose(world(local(z,3+2j,.4),3+2j,.4),z),'Rigid transform test')
    check(displacement(z[:0],ref[:0],n[:0],z[:0])['normal_points']==0,'Empty test')
    print('Synthetic displacement, cancellation, transform and empty tests passed')

AGE_EDGES = (0., 1., 2., 4., 8., 16., np.inf)
AGE_LABELS = ('0-1s','1-2s','2-4s','4-8s','8-16s','16s+')

def observe(last, road_tree, cloud, time, radius):
    # Evaluation-only visibility proxy: a depth sample near a map point.
    for ids in road_tree.query_ball_point(original_xy(cloud), radius):
        last[ids] = time

def original_xy(z):
    z=np.asarray(z,complex)
    return np.column_stack((z.real,z.imag))

def age_mask(last, now, lo, hi):
    age=now-last
    return np.isfinite(last)&(age>=lo)&(age<hi)

def retention_self_test():
    road=np.array([0j,1+0j,2+0j]); last=np.full(3,-np.inf)
    tree=cKDTree(original_xy(road))
    observe(last,tree,np.array([0j,1+0j]),0.,.05)
    observe(last,tree,np.array([1+0j]),3.,.05)
    check(age_mask(last,4.,4.,8.).tolist()==[True,False,False],'Age bin test')
    check(age_mask(last,4.,1.,2.).tolist()==[False,True,False],'Refresh test')
    observe(last,tree,np.empty(0,complex),4.,.05)
    check(not age_mask(last,4.,0.,np.inf)[2],'Never seen test')
    print('Retention age, refresh, empty and never-seen tests passed')

def path_clearance(points, start, heading, distance):
    """Exact point-to-straight-segment distance, metres; empty means unknown."""
    points=np.asarray(points,complex)
    if not len(points):return np.nan
    z=(points-start)*np.exp(-1j*heading)
    return float(np.min(abs(z-np.clip(z.real,-distance,0.))))

def reverse_self_test():
    check(np.isclose(path_clearance([-0.5+.2j],0j,0.,1.),.2),'Side clearance')
    check(np.isclose(path_clearance([-1.3+0j],0j,0.,1.),.3),'Endpoint clearance')
    check(np.isnan(path_clearance([],0j,0.,1.)),'Unknown clearance')
    check(np.isclose(path_clearance([.5j-.2],0j,0.,1.),path_clearance([( .5j-.2)*np.exp(.7j)+2j],2j,.7,1.)),'Rotation invariance')
    print('Reverse segment clearance tests passed')

def visual(out, ep, image_name, key, start, heading, road, last, recent, arms, radius):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    folder=out/'visuals'; folder.mkdir(exist_ok=True)
    fig, axs=plt.subplots(2,3,figsize=(16,10),constrained_layout=True)
    ax=axs[0,0]; ax.axis('off'); ax.set_title('Anchor camera (display only)')
    name=Path(str(image_name)).name
    candidates=[ep/str(image_name),ep/name]+list(ep.rglob(name))
    image=next((f for f in candidates if f.is_file()),None)
    if image is not None:
        try: ax.imshow(plt.imread(image))
        except Exception:
            from PIL import Image
            ax.imshow(Image.open(image).convert('RGB'))
    else: ax.text(.5,.5,'Camera image not found: '+name,ha='center',wrap=True)
    def scatter(ax,z,**kw):
        z=local(np.asarray(z,complex),start,heading); ax.scatter(z.real,z.imag,**kw)
    def base(ax,title):
        ax.set_title(title); ax.set_aspect('equal'); ax.set_xlim(-2,2); ax.set_ylim(-2,2)
        ax.set_xlabel('Forward (m)'); ax.set_ylabel('Lateral (m)'); ax.grid(alpha=.2)
        ax.plot(0,0,'k^',markersize=8)
    ax=axs[0,1]; base(ax,'Reference perimeter + last depth cloud'); scatter(ax,road,s=3,c='0.65'); scatter(ax,recent,s=5,c='tab:blue')
    ax=axs[0,2]; base(ax,'Frozen 1 KiB decoded geometry'); scatter(ax,road,s=3,c='0.8'); scatter(ax,arms['fixed'],s=5,c='tab:orange',label='Fixed'); scatter(ax,arms['learned'],s=4,c='tab:blue',label='Learned'); ax.legend()
    ax=axs[1,0]; base(ax,'Previously observed reference (age proxy)'); scatter(ax,road,s=3,c='0.85'); scatter(ax,road[np.isfinite(last)],s=5,c='tab:green'); scatter(ax,recent,s=3,c='tab:blue')
    ax=axs[1,1]; base(ax,'Nominal reverse candidates (mean clearance)'); scatter(ax,road,s=3,c='0.75'); scatter(ax,arms['learned'],s=3,c='tab:blue')
    for distance in (.25,.5,1.):
        for offset in (-15.,0.,15.):
            angle=heading+np.radians(offset); end=-distance*np.exp(1j*np.radians(offset))
            f=path_clearance(arms['fixed'],start,angle,distance); l=path_clearance(arms['learned'],start,angle,distance)
            go=np.isfinite(f+l) and (f+l)/2>radius+.025
            ax.plot([0,end.real],[0,end.imag],color='tab:green' if go else 'tab:red',alpha=.65)
    ax=axs[1,2]; base(ax,'Learned point-to-reference error (cm)'); scatter(ax,road,s=3,c='0.85')
    z=arms['learned']
    if len(z) and len(road):
        err=cKDTree(original_xy(road)).query(original_xy(z))[0]*100
        zz=local(z,start,heading); sc=ax.scatter(zz.real,zz.imag,c=err,s=8,cmap='magma',vmin=0,vmax=20); fig.colorbar(sc,ax=ax,label='cm (clipped at 20)')
    fig.suptitle(f'{ep.name} | anchor {key[1]} | target {key[2]} | development only')
    fig.savefig(folder/f'{ep.name}_anchor_{key[1]:05d}.png',dpi=140); plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path)
    ap.add_argument('--reference-v78',type=Path)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--source-self-test',action='store_true')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--visual-stride',type=int,default=1)
    ap.add_argument('--observation-radius-cm',type=float,default=5.)
    ap.add_argument('--radius-m',type=float,required=False,default=.20,help='Assumed circular robot radius; replace with measured radius')
    args=ap.parse_args(); self_test(); retention_self_test(); reverse_self_test()
    check(np.isfinite(args.radius_m) and args.radius_m>0,'Invalid robot radius')
    check(np.isfinite(args.observation_radius_cm) and args.observation_radius_cm>0,'Invalid observation radius')
    if args.self_test:return
    check(args.visual_stride>0,"Invalid visual stride")
    import torch
    import dwd_v77a as original
    import dwd_v78a as replay
    import dwd_v76b as h
    a,b,c,p,v,w,D=h.a,h.b,h.c,h.p,h.v,h.w,h.D
    sha=replay.sha
    if args.source_self_test:
        replay.source_self_test(original,h);return
    check(args.reference_v78 is not None,'Supply --reference-v78 pointing to completed V78A output')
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
    checkpoint=reference/'exact/geometry_fit.npz'
    with np.load(checkpoint,allow_pickle=False) as f:
        coef=f['coefficients'].copy();fixed=float(f['fixed_m'])
    check(coef.shape==(5,) and np.isfinite(coef).all() and np.isfinite(fixed),'Invalid frozen fit')
    coef.setflags(write=False)
    files += [checkpoint,reference/'protocol.json',reference/'windows.csv',Path(__file__)]
    files += [Path(m.__file__) for name,m in list(sys.modules.items()) if name.startswith('dwd_') and getattr(m,'__file__',None)]
    hashes.update({str(f.resolve()):sha(f) for f in files})
    for f,digest in protocol['protected_hashes'].items():
        check(Path(f).is_file() and sha(f)==digest,'V78A protected input drift: '+f)
    hashes.update(protocol['protected_hashes'])
    out=Path('v78i_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    replay.write_json(out/'protocol.json',dict(status='running',reference=reference,smoke=args.smoke,packet_limit_bytes=1024,coefficients=coef.tolist(),fixed_m=fixed,protected_hashes=hashes))
    def windows(r):
        ep=Path(r.path)
        d,t,pos,yaw,cmd=v.telemetry(r)
        idx=v.load(ep/'world_model/index.json')
        records={v.key(z['image']):z for z in idx['records']}
        clouds=w.depth(ep,d,t,records)
        road=h.perimeter(ep,idx,[records[v.key(name)] for name in d.image])
        tree=cKDTree(original.xy(road))
        data=sorted([z for z in b.a.read(r,cal) if z[4][3]==2.],key=lambda z:z[4][1])
        if not data:
            print('WARNING: No eligible 2s windows for '+str(r.episode), flush=True)
            return
        raw=fine=p.empty();cursor=0
        last=np.full(len(road),-np.inf)
        for x,u,y,_,key in (data[:1] if args.smoke else data):
            sig,i,j,dt=key
            check(sig==r.sha256 and j>i and cursor<=i,'Window identity/clock')
            while cursor<i:
                q=np.asarray(clouds[cursor],complex);time=float(t[cursor])
                observe(last,tree,q,time,args.observation_radius_cm/100)
                raw=c.update(raw,q,time,1024,'fourier_residual')
                fine=D.update(fine,q,time,True)
                check(D.unpack(fine)[0]==raw and max(len(raw),len(fine))<=1024,'Packet replay or budget')
                cursor+=1
            check(c.decode(raw)[0]<t[i],'Historical packet includes anchor')
            coarse,q,_=h.packet_points(fine)
            X,n=original.features(q,pos[i])
            f,move,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,dt,cal)
            check(np.array_equal(u,plan),'Original plan drift')
            res=a.predict(motion,f)
            pc=pos[i]+(move+complex(*res[:2]))*np.exp(1j*yaw[i])
            ph=yaw[i]+angle+res[2]
            masks={k:z[0] for k,z in b.region_masks(torch.from_numpy(x[None]),(y[2]>0)[None]).items()}
            yield str(d.image.iloc[i]),pos[i],float(yaw[i]),last.copy(),float(t[i]),key,coarse,q,X,n,road,tree,[('learned',pc,ph),('oracle',pos[j],yaw[j])],masks,y,np.asarray(clouds[i-1],complex) if i else np.empty(0,complex)

    stress=[]; nav=[]; rows=[]; diagnostics=[]; seen=set(); coverage=[]; ablation=[]; age_displacements=[]
    for r in val.itertuples(index=False):
        for image_name,start,heading,last,now,key,coarse,q,X,n,road,tree,poses,masks,y,last_cloud in windows(r):
            check(key in expected and key not in seen,'Window drift');seen.add(key)
            for reg,mask in masks.items():
                for seed in legacy_seeds:
                    ref=refs[seed].loc[(*key,reg)]
                    check(mask.sum()==ref.valid_cells and ((y[0]>0)&mask).sum()==ref.truth,'Mask drift')
            _,pc,ph=poses[0];_,tc,th=poses[1]
            target=h.local(road,tc,th)
            arms=dict(coarse=coarse,detail=q,fixed=q+fixed*n,learned=original.correct(q,X,n,coef),oracle_map=road[tree.query(original.xy(q))[1]] if len(q) else q)
            if (len(seen)-1)%args.visual_stride==0:
                visual(out,Path(r.path),image_name,key,start,heading,road,last,last_cloud,arms,args.radius_m)
            # Candidate paths are fixed before looking at the reference map.
            # Anchor pose is supplied by telemetry, not predicted future pose.
            for distance in (.25,.5,1.):
                for offset in (-15.,0.,15.):
                    angle=heading+np.radians(offset)
                    truth=path_clearance(road,start,angle,distance)
                    for name,points in dict(one_frame=last_cloud,**{k:z for k,z in arms.items() if k!='oracle_map'}).items():
                        estimate=path_clearance(points,start,angle,distance)
                        # No observed obstacle is not a certificate of free space.
                        decision='hazard' if np.isfinite(estimate) and estimate<=args.radius_m else 'unknown'
                        nav.append(dict(episode=key[0],anchor=key[1],target=key[2],distance_m=distance,offset_deg=offset,arm=name,reference_clearance_m=truth,estimated_clearance_m=estimate,reference_hazard=bool(truth<=args.radius_m),decision=decision))
            # Perturb only the query pose; reference path remains at true anchor.
            # Stored world geometry is unchanged. This isolates query localization error.
            perturb=[('nominal',0.,0.,0.)]
            for cm in (-10.,-5.,-2.5,2.5,5.,10.):
                perturb.extend([(f'forward_{cm:g}cm',cm/100,0.,0.),(f'lateral_{cm:g}cm',0.,cm/100,0.)])
            for deg in (-5.,-2.,-1.,1.,2.,5.):
                perturb.append((f'yaw_{deg:g}deg',0.,0.,np.radians(deg)))
            for scenario,dx,dy,da in perturb:
                estimated_start=start+complex(dx,dy)*np.exp(1j*heading)
                for distance in (.25,.5,1.):
                    for offset in (-15.,0.,15.):
                        angle=heading+np.radians(offset)
                        truth=path_clearance(road,start,angle,distance)
                        check(np.isfinite(truth),'Unknown reference clearance')
                        f=path_clearance(arms['fixed'],estimated_start,angle+da,distance)
                        l=path_clearance(arms['learned'],estimated_start,angle+da,distance)
                        for name,estimate,margin in [('fixed',f,.03),('learned',l,.025),('mean',(f+l)/2,.025)]:
                            for radius in sorted(set([args.radius_m,max(.01,args.radius_m-.05),args.radius_m+.05])):
                                go=bool(np.isfinite(estimate) and estimate>radius+margin)
                                hazard=bool(truth<=radius)
                                stress.append(dict(episode=key[0],anchor=key[1],target=key[2],scenario=scenario,radius_m=radius,distance_m=distance,offset_deg=offset,arm=name,margin_m=margin,truth_m=truth,estimate_m=estimate,go=go,hazard=hazard,missed=go and hazard,false_stop=not go and not hazard,unknown=not np.isfinite(estimate)))
            scenarios=[('oracle',tc,th),('learned',pc,ph)]
            for cm in (-10,-5,-2.5,2.5,5,10):
                for axis,direction in [('forward',1),('lateral',1j)]:
                    scenarios.append((f'{axis}_{cm:g}cm',tc+direction*cm/100*np.exp(1j*th),th))
            for deg in (-5,-2,-1,1,2,5):scenarios.append((f'yaw_{deg:g}deg',tc,th+np.radians(deg)))
            for reg in h.REGIONS:
                mask=masks[reg]; kk=replay.mask_indices(p,target,mask); ref=target[kk]
                common=dict(episode=key[0],anchor=key[1],target=key[2],region=reg,target_kind='perimeter')
                if reg=='historical_only':
                    for mode,pp,hh in poses:
                        for name,points in dict(one_frame=last_cloud,**{k:z for k,z in arms.items() if k!='oracle_map'}).items():
                            ablation.append(dict(common,arm=name,pose=mode,**h.continuous(h.restrict(h.local(points,pp,hh),mask),ref)))
                for arm,z in arms.items():
                    for pose,pp,hh in poses:
                        rows.append(dict(common,arm=arm,pose=pose,**h.continuous(h.restrict(h.local(z,pp,hh),mask),h.restrict(target,mask))))
                    if arm=='oracle_map':continue
                    if reg!='historical_only':continue
                    # Map-derived age labels are evaluation-only, never fed to packet or correction.
                    base=coarse if arm=='coarse' else q
                    ii=replay.mask_indices(p,h.local(base,tc,th),mask)
                    zz=z[ii]
                    nearest=tree.query(original.xy(base[ii]))[1] if len(ii) else np.empty(0,dtype=int)
                    for label,lo,hi in zip(AGE_LABELS,AGE_EDGES[:-1],AGE_EDGES[1:]):
                        eligible=age_mask(last,now,lo,hi)
                        target_ids=kk[eligible[kk]]
                        if arm=='coarse':
                            coverage.append(dict(common,age=label,target_points=len(target_ids),historical_points=len(kk),never_observed=int((~np.isfinite(last[kk])).sum())))
                        if not len(target_ids):continue
                        sel=eligible[nearest]
                        selected=zz[sel]
                        if arm!='coarse' and len(selected):
                            ids=nearest[sel]
                            age_displacements.append(dict(common,age=label,arm=arm,**displacement(selected,road[ids],n[ii][sel],selected)))
                        if arm=='coarse':
                            # Single pre-anchor frame, no accumulated historical packet.
                            # Identical oracle-selected spatial support and age labels.
                            jj=replay.mask_indices(p,h.local(last_cloud,tc,th),mask)
                            recent=last_cloud[jj]
                            rid=tree.query(original.xy(recent))[1] if len(recent) else np.empty(0,dtype=int)
                            recent=recent[eligible[rid]]
                            for mode,pp,hh in poses:
                                diagnostics.append(dict(common,arm='one_frame',pose=mode,age=label,**h.continuous(h.local(recent,pp,hh),h.local(road[target_ids],tc,th))))
                        for mode,pp,hh in poses:
                            pred=h.local(selected,pp,hh)
                            ref=h.local(road[target_ids],tc,th)
                            diagnostics.append(dict(common,arm=arm,pose=mode,age=label,**h.continuous(pred,ref)))
        print('Dev',r.episode,len(seen),flush=True)
        if args.smoke and seen:break
    check(bool(seen) and (args.smoke or seen=={k for k in expected if k[3]==2.}),'Incomplete windows')
    df=pd.DataFrame(rows);df.to_csv(out/'replay_windows.csv',index=False)
    old=pd.read_csv(reference/'windows.csv');old=old[old.fit=='exact'].drop(columns='fit')
    keys=['episode','anchor','target','pose','region','target_kind','arm']
    if args.smoke:old=old.merge(df[keys],on=keys,how='inner')
    old=old.sort_values(keys).reset_index(drop=True);new=df[old.columns].sort_values(keys).reset_index(drop=True)
    check(old[keys].equals(new[keys]),'Replay identity mismatch')
    numeric=[k for k in old if k not in keys]
    check(np.allclose(old[numeric],new[numeric],atol=1e-8,rtol=1e-9,equal_nan=True),'Replay score drift')
    replay.write_json(out/'exact_replay.json',dict(rows=len(new),max_abs_diff=float(np.nanmax(abs(old[numeric].to_numpy()-new[numeric].to_numpy())))))
    pd.DataFrame(age_displacements).to_csv(out/'age_displacement_windows.csv',index=False)
    pd.DataFrame(ablation).to_csv(out/'ablation_windows.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
    dd=pd.DataFrame(diagnostics);dd.to_csv(out/'retention_windows.csv',index=False)
    if len(dd):
        fields=['episode','region','arm','pose','target_kind','nx','ny','d20_sum','e20_sum']+[prefix+str(t) for t in h.TOLS for prefix in ('px','ry')]
        ab=h.aggregate(pd.DataFrame(ablation)[fields]);ab.to_csv(out/'ablation_episodes.csv',index=False)
        ab.groupby(['pose','region','arm'])[list(replay.METRICS)].agg(['mean','count']).to_csv(out/'ablation_summary.csv')
        apairs=[]
        for (pose,region),g in ab.groupby(['pose','region']):
            for metric in replay.METRICS[:4]:
                wide=g.pivot(index='episode',columns='arm',values=metric)
                for arm in ('coarse','detail','fixed','learned'):
                    delta=(wide[arm]-wide.one_frame).dropna().to_numpy()*100
                    if not len(delta):continue
                    rng=np.random.default_rng(78);lo,hi=np.quantile(rng.choice(delta,(10000,len(delta))).mean(1),[.025,.975]) if len(delta)>1 else (np.nan,np.nan)
                    apairs.append(dict(pose=pose,region=region,metric=metric,arm=arm,n=len(delta),gain_pp=delta.mean(),wins=int((delta>0).sum()),lo=lo,hi=hi))
        pd.DataFrame(apairs).to_csv(out/'ablation_paired.csv',index=False)
        parts=[]
        for age,g in dd.groupby('age'):
            part=h.aggregate(g[fields]);part['age']=age;parts.append(part)
        ep=pd.concat(parts,ignore_index=True);ep.to_csv(out/'episodes.csv',index=False)
        ep.groupby(['age','pose','region','arm'])[list(replay.METRICS)].agg(['mean','count']).to_csv(out/'summary.csv')
        pairs=[]
        for (age,pose,region),g in ep.groupby(['age','pose','region']):
            for metric in replay.METRICS[:4]:
                wide=g.pivot(index='episode',columns='arm',values=metric)
                for baseline in ('fixed','detail','coarse','one_frame'):
                    delta=(wide.learned-wide[baseline]).dropna().to_numpy()*100
                    if not len(delta):continue
                    rng=np.random.default_rng(78);lo,hi=np.quantile(rng.choice(delta,(10000,len(delta))).mean(1),[.025,.975]) if len(delta)>1 else (np.nan,np.nan)
                    pairs.append(dict(age=age,pose=pose,region=region,metric=metric,reference=baseline,n=len(delta),gain_pp=delta.mean(),wins=int((delta>0).sum()),lo=lo,hi=hi))
        pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False)
    else:
        print('WARNING: No eligible age-labelled historical targets; inspect coverage.csv')
        pd.DataFrame().to_csv(out/'summary.csv',index=False)
        pd.DataFrame().to_csv(out/'paired.csv',index=False)
    nd=pd.DataFrame(nav);nd.to_csv(out/'reverse_candidates.csv',index=False)
    nd['detected']=nd.decision.eq('hazard')
    nd['tp']=nd.detected & nd.reference_hazard
    nd['fp']=nd.detected & ~nd.reference_hazard
    nd['fn']=~nd.detected & nd.reference_hazard
    nd['abs_error_cm']=100*abs(nd.estimated_clearance_m-nd.reference_clearance_m)
    ne=nd.groupby(['episode','arm']).agg(candidates=('arm','size'),hazards=('reference_hazard','sum'),tp=('tp','sum'),fp=('fp','sum'),fn=('fn','sum'),clearance_mae_cm=('abs_error_cm','mean'),finite_estimates=('estimated_clearance_m','count')).reset_index()
    ne['hazard_recall']=ne.tp/ne.hazards.replace(0,np.nan)
    ne['false_alarm_rate']=ne.fp/(ne.candidates-ne.hazards).replace(0,np.nan)
    ne.to_csv(out/'reverse_episodes.csv',index=False)
    ne.groupby('arm')[['hazard_recall','false_alarm_rate','clearance_mae_cm','finite_estimates']].agg(['mean','count']).to_csv(out/'reverse_summary.csv')
    pairs=[]
    for metric in ('hazard_recall','false_alarm_rate','clearance_mae_cm'):
        wide=ne.pivot(index='episode',columns='arm',values=metric)
        for arm in ('coarse','detail','fixed','learned'):
            delta=(wide[arm]-wide.one_frame).dropna().to_numpy()
            if len(delta):
                rng=np.random.default_rng(78);lo,hi=np.quantile(rng.choice(delta,(10000,len(delta))).mean(1),[.025,.975]) if len(delta)>1 else (np.nan,np.nan)
                pairs.append(dict(metric=metric,arm=arm,n=len(delta),delta=delta.mean(),lo=lo,hi=hi))
    pd.DataFrame(pairs).to_csv(out/'reverse_paired.csv',index=False)
    st=pd.DataFrame(stress)
    st.to_csv(out/'stress_candidates.csv',index=False)
    def summarize(frame,groups):
        ep=frame.groupby(groups+['episode']).agg(n=('go','size'),hazards=('hazard','sum'),missed=('missed','sum'),false_stops=('false_stop','sum'),go=('go','sum'),unknown=('unknown','sum')).reset_index()
        ep['recall']=1-ep.missed/ep.hazards.replace(0,np.nan)
        ep['false_alarm']=ep.false_stops/(ep.n-ep.hazards).replace(0,np.nan)
        ep['go_rate']=ep.go/ep.n
        ep['unsafe_all']=ep.missed/ep.n
        ep['unsafe_go']=ep.missed/ep.go.replace(0,np.nan)
        metrics=['recall','false_alarm','go_rate','unsafe_all','unsafe_go']
        summary=ep.groupby(groups)[metrics].mean().reset_index().merge(ep.groupby(groups)[['n','hazards','missed','false_stops','go','unknown']].sum().reset_index(),on=groups)
        return ep,summary
    groups=['scenario','radius_m','arm']
    ep,summary=summarize(st,groups)
    ep.to_csv(out/'stress_episodes.csv',index=False)
    summary.to_csv(out/'stress_summary.csv',index=False)
    nominal=st[(st.scenario=='nominal') & (st.radius_m==args.radius_m)]
    _,sub=summarize(nominal,['distance_m','offset_deg','arm'])
    sub.to_csv(out/'path_summary.csv',index=False)
    pairs=[]
    for (scenario,radius),g in ep.groupby(['scenario','radius_m']):
        for metric in ['recall','false_alarm','go_rate','unsafe_all','unsafe_go']:
            wide=g.pivot(index='episode',columns='arm',values=metric)
            for baseline in ['fixed','learned']:
                z=(wide['mean']-wide[baseline]).dropna().to_numpy()*100
                if len(z):
                    lo,hi=np.quantile(np.random.default_rng(78).choice(z,(10000,len(z))).mean(1),[.025,.975]) if len(z)>1 else (np.nan,np.nan)
                    pairs.append(dict(scenario=scenario,radius_m=radius,baseline=baseline,metric=metric,n=len(z),delta_pp=z.mean(),lo=lo,hi=hi))
    pd.DataFrame(pairs).to_csv(out/'stress_paired.csv',index=False)
    replay.write_json(out/'stress_protocol.json',dict(policy='mean clearance + 2.5cm; fixed +3cm; learned +2.5cm',scope='Development only; query pose perturbation only, not map corruption; no depth noise, independent test, or closed-loop validation',radius_m=args.radius_m,scenarios=19,packet_limit_bytes=1024))
    check(all(sha(f)==digest for f,digest in hashes.items()),'Protected input changed')
    replay.write_json(out/'protocol.json',dict(status='complete',smoke=args.smoke,reference=reference,development_windows=len(seen),packet_limit_bytes=1024,coefficients=coef.tolist(),fixed_m=fixed,protected_hashes=hashes,observation_radius_cm=args.observation_radius_cm,age_bins=AGE_LABELS,robot_radius_m=args.radius_m,reverse_distances_m=[.25,.5,1.],reverse_offsets_deg=[-15,0,15],reverse_note='Offline straight swept-circle perimeter hazard proxy using telemetry anchor pose. Unknown is not safe. No closed-loop navigation, no collision simulation, no verified optical invisibility.',note='One-frame baseline uses uncompressed last pre-anchor depth cloud; not byte-matched; no age-conditioned inference or fitting. Development only; age since last pre-anchor depth sample within radius of map point; map-derived labels are evaluation only; not proof of optical invisibility or packet item age; empty target bins omitted; paired bootstrap descriptive.'))
    print('Saved',out.resolve(),flush=True)

if __name__=='__main__':main()
