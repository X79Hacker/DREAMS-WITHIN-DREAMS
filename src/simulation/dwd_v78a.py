"""V78A: exact V77A geometry replay + five matched training-resampling fits.
Not neural retraining: V77A is a deterministic 5-feature ridge estimator.
Run from the existing Dreams-Within-Dreams project, beside dwd_v77a.py.
No test access; no existing run outputs/checkpoints are modified.
"""
import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

SEEDS = (42, 123, 2026, 3407, 7777)
ARMS = ('coarse', 'detail', 'fixed', 'learned', 'oracle_map')
METRICS = ('F1.25', 'F2.5', 'F5', 'F10', 'pred_to_ref_cm20', 'ref_to_pred_cm20')
KEYS = ['pose', 'region', 'target_kind']
PAIRINGS = [(a, b) for a in ('fixed', 'learned', 'oracle_map')
            for b in ('detail', 'coarse')] + [('learned', 'fixed'), ('detail', 'coarse')]


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    obj = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            obj.update(chunk)
    return obj.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str), encoding='utf-8')


def sampled_groups(groups, seed):
    """Same episodes, same number of correspondence draws PER episode.
    Both learned/fixed receive the EXACT same resampled point/label rows.
    Repeated points are not independent evidence; this is fit sensitivity.
    """
    rng = np.random.default_rng(seed)
    result = []
    lineage = []
    for episode, X, y in groups:
        ids = rng.integers(0, len(y), size=len(y))
        result.append((X[ids], y[ids]))
        lineage.append(dict(seed=seed, episode=episode, draws=len(ids),
                            unique_draws=len(np.unique(ids)),
                            draw_sha256=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()))
    return result, lineage


def pair_stats(ep, label):
    """Pairs within episode, NOT independent windows or seed-episode rows."""
    rows = []
    for vals, g in ep.groupby(KEYS):
        for metric in METRICS[:4]:
            wide = g.pivot(index='episode', columns='arm', values=metric)
            for method, ref in PAIRINGS:
                delta = (wide[method] - wide[ref]).dropna().to_numpy() * 100
                n = len(delta)
                if not n:
                    continue
                rng = np.random.default_rng(78)
                lo, hi = (np.quantile(rng.choice(delta, (10000, n), replace=True).mean(1), [.025, .975])
                          if n > 1 else (np.nan, np.nan))
                rows.append(dict(fit=label, **dict(zip(KEYS, vals)), metric=metric,
                                 method=method, reference=ref, n=n, gain_pp=delta.mean(),
                                 wins=int((delta > 0).sum()), ties=int((delta == 0).sum()),
                                 lo=lo, hi=hi))
    return rows


def stats_self_test():
    groups = [('a', np.arange(40).reshape(8, 5), np.arange(8)),
              ('b', np.arange(15).reshape(3, 5), np.arange(3))]
    aa, la = sampled_groups(groups, 42)
    bb, lb = sampled_groups(groups, 42)
    cc, lc = sampled_groups(groups, 123)
    check(la == lb and la != lc, 'Seed reproducibility')
    for (_, X, y), (x, z), (xx, zz) in zip(groups, aa, bb):
        check(len(z) == len(y) and np.array_equal(x, xx) and np.array_equal(z, zz), 'Draw budget')
        check(np.array_equal(x, X[z]), 'Feature/target pairing lost')
    rows = [dict(episode=e, pose='learned', region='historical_only', target_kind='perimeter', arm=a,
                 **{m: .1 + (.05 if a == 'learned' else 0) for m in METRICS})
            for e in ('a', 'b') for a in ARMS]
    p = pd.DataFrame(pair_stats(pd.DataFrame(rows), 'check'))
    q = p[(p.method == 'learned') & (p.reference == 'fixed')]
    check(len(q) == 4 and np.allclose(q.gain_pp, 5) and (q.n == 2).all()
          and np.allclose(q.lo, 5), 'Paired episode test')
    print('Seeded sampling, matched row counts and paired-episode statistics passed.', flush=True)


def mask_indices(p, q, mask):
    rr, cc, inside = p.grid_indices(q, 0j, 0.)
    ids = np.flatnonzero(inside)
    return ids[mask[rr, cc]]


def diagnostic(h, a, key, coarse, detail, normals, road, tree, poses, masks):
    """Separate diagnostics only: original score is never replaced.
    Common support fixes point identities using oracle-pose crop.
    Joint transform moves target AND prediction into same frame (world sanity).
    """
    (_, pc, ph), (_, tc, th) = poses
    target = h.local(road, tc, th)
    target_learned = h.local(road, pc, ph)
    meta = dict(episode=key[0], anchor=key[1], target=key[2],
                xy_error_cm=100 * abs(pc-tc), yaw_error_deg=abs(np.degrees(a.wrap(ph-th))))
    result = []
    for arm, z in [('coarse', coarse), ('detail', detail)]:
        q0, q1 = h.local(z, tc, th), h.local(z, pc, ph)
        dist, ids = tree.query(np.column_stack((z.real, z.imag))) if len(z) else (np.empty(0), np.empty(0, int))
        # True nearest-world distance is independent of rigid coordinate frame.
        world = h.nearest(z, road)
        joint = h.nearest(q1, target_learned)
        check(np.allclose(world, joint, atol=1e-7, rtol=1e-7), 'Rigid transform inconsistency')
        signed = ((road[ids]-z)*normals.conj()).real[normals != 0] if len(z) else np.empty(0)
        for region in h.REGIONS:
            m = masks[region]
            ii = mask_indices(h.p, q0, m)
            jj = mask_indices(h.p, q1, m)
            kk = mask_indices(h.p, target, m)
            common = dict(meta, arm=arm, region=region,
                          oracle_pred_points=len(ii), learned_pred_points=len(jj),
                          overlap_points=len(np.intersect1d(ii, jj)), target_points=len(kk),
                          world_median_cm=float(np.median(world)) if len(world) else np.nan,
                          world_within_2p5=float(np.mean(world <= 2.5+h.EPS)) if len(world) else np.nan,
                          signed_normal_shift_cm=float(100*np.mean(signed)) if len(signed) else np.nan,
                          mean_detail_minus_coarse_cm=float(100*np.mean(abs(detail-coarse))) if len(z) else np.nan)
            result.append(dict(common, mode='oracle_common_support', **h.continuous(q0[ii], target[kk])))
            result.append(dict(common, mode='learned_common_support', **h.continuous(q1[ii], target[kk])))
            # Both sets use exact same identities as oracle_common_support.
            result.append(dict(common, mode='joint_learned_common_support', **h.continuous(q1[ii], target_learned[kk])))
    return result


def source_self_test(v77, h):
    v77.self_test()
    h.D.self_test()
    # Same geometry-only tests, without initializing unrelated neural adapters.
    z = np.arange(40)*.025 + .5j
    X, n = v77.features(z, 0j)
    groups = [('synthetic', X, np.full(len(z), .07))]
    for seed in SEEDS:
        sample, _ = sampled_groups(groups, seed)
        coef = v77.fit(sample)
        check(np.max(abs(v77.correct(z, X, n, coef)-(z+.07j))) < .002, 'Seeded geometry correction')
    check(np.allclose(h.local(z*1j+3, 3, np.pi/2), z), 'Pose transform')
    check(h.continuous(z, z)['px2.5'] == len(z), 'Tolerance')
    # Synthetic systematic offset plus pose cancellation; diagnostics should expose both.
    road = z + .06j
    tree = cKDTree(v77.xy(road))
    masks = {r: np.ones((120,120), bool) for r in h.REGIONS}
    rows = diagnostic(h, h.a, ('synthetic', 0, 1, 2.), road, z, n, road, tree,
                      [('learned', -.06j, 0.), ('oracle', 0j, 0.)], masks)
    d = {r['mode']:r for r in rows if r['arm']=='detail' and r['region']=='full'}
    check(d['oracle_common_support']['px2.5']==0 and d['learned_common_support']['px2.5']==len(z)
          and d['joint_learned_common_support']['px2.5']==0, 'Pose-cancellation diagnostic')
    print('V77A regression, codec, continuous score and pose-cancellation tests passed.', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, help='same V60B run passed to V77A (not V77A result directory)')
    ap.add_argument('--reference-v77', type=Path, help='optional original V77A output for exact comparison')
    ap.add_argument('--self-test', action='store_true', help='synthetic tests including original project dependencies')
    ap.add_argument('--stats-self-test', action='store_true', help='NumPy/Pandas tests only, no project dependencies')
    ap.add_argument('--smoke', action='store_true', help='first train/dev episode and first eligible window; not evidence')
    args = ap.parse_args()
    check(__debug__, 'Run without -O')
    stats_self_test()
    if args.stats_self_test:
        return
    import torch
    import dwd_v77a as original
    import dwd_v76b as h
    a, b, c, p, v, w, D = h.a, h.b, h.c, h.p, h.v, h.w, h.D
    source_self_test(original, h)
    if args.self_test:
        return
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
    # All imported DWD source modules, including transitive dependencies, plus earlier V77A output if supplied.
    files += [Path(m.__file__).resolve() for name,m in list(sys.modules.items())
              if name.startswith('dwd_') and getattr(m,'__file__',None)]
    files += [Path(__file__).resolve()]
    reference = args.reference_v77
    if reference is None:
        candidate = Path('v77a_20261218_234326_304106')
        if candidate.is_dir(): reference = candidate
    check(not (args.smoke and args.reference_v77), 'Do not compare smoke to full V77A')
    if args.smoke: reference = None
    if reference is not None:
        reference = reference.resolve()
        files += [reference/k for k in ('protocol.json','windows.csv','episodes.csv','summary.csv','paired.csv')]
    hashes.update({str(f.resolve()): sha(f) for f in files})
    # Checkpoint integrity for ALL inputs; output is unique and no old path is written.
    if args.smoke: train, val = train.iloc[:1], val.iloc[:1]
    out = Path('v78a_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    out.mkdir(exist_ok=False)
    protocol = dict(status='running', smoke=args.smoke, run=run, original_v77=reference,
                    primary='learned pose / historical_only / perimeter / F2.5 / learned minus fixed',
                    exact_fit='same V77A fit and fixed offset, all correspondence rows',
                    resampling='within each train episode, draw same number of correspondence rows with replacement; equal episode weights; matched data and fit budget across arms/seeds',
                    seeds=SEEDS, legacy_checkpoint_seeds=legacy_seeds, horizon_s=2., packet_limit_bytes=1024,
                    correction='unchanged V77A 5-feature ridge, fixed intercept comparator; both bounded targets and learned displacement as V77A',
                    metrics=METRICS, uncertainty='10,000 paired episode bootstrap draws; separately exact, each resample, and seed-averaged; descriptive only',
                    diagnostic='separate CSV: world distance, crop overlap, same oracle-selected point identities with learned vs oracle frame, joint transform sanity; does not change primary evaluation',
                    caveats='no neural retraining; privileged past simulator pose/semantic depth and logged future commands; oracle pose/map diagnostics; development only; historical support proxy not proven occlusion',
                    train_sha=list(train.sha256), dev_sha=list(val.sha256), protected_hashes=hashes,
                    versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,torch=torch.__version__))
    write_json(out/'protocol.json', protocol)
    print('New output:',out,flush=True)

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
        for x,u,y,_,key in (data[:1] if args.smoke else data):
            sig,i,j,dt=key
            check(sig==r.sha256 and j>i and cursor<=i,'Window identity/clock')
            while cursor<i:
                q=np.asarray(clouds[cursor],complex);time=float(t[cursor])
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
            yield key,coarse,q,X,n,road,tree,[('learned',pc,ph),('oracle',pos[j],yaw[j])],masks,y,np.asarray(clouds[i-1],complex) if i else np.empty(0,complex)

    groups=[];train_rows=[];train_seen=set()
    for r in train.itertuples(index=False):
        xx=[];yy=[]
        for key,coarse,q,X,n,road,tree,poses,masks,y,last_cloud in windows(r):
            check(key not in train_seen,'Duplicate training window');train_seen.add(key)
            if len(q):
                dist,ids=tree.query(original.xy(q))
                good=(abs(n)>0)&(dist<=.20)
                xx.append(X[good]);yy.append(np.clip(((road[ids]-q)*n.conj()).real[good],-.15,.15))
                count=int(good.sum())
            else: count=0
            train_rows.append(dict(episode=key[0],anchor=key[1],target=key[2],correspondences=count))
        if xx and sum(map(len,xx)):groups.append((r.sha256,np.concatenate(xx),np.concatenate(yy)))
        print('Train',r.episode,flush=True)
    check(bool(groups),'No training correspondences')
    pd.DataFrame(train_rows).to_csv(out/'train_lineage.csv',index=False)
    fits={};draws=[];parameters=[]
    for label, seed in [('exact', None)]+[(str(s), s) for s in SEEDS]:
        if seed is None: sample=[(X,y) for _,X,y in groups]
        else:
            sample, logs=sampled_groups(groups,seed);draws.extend(logs)
        coef=original.fit(sample)
        fixed=float(np.mean([np.mean(y) for X,y in sample]))
        check(np.isfinite(coef).all() and np.isfinite(fixed),'Invalid fitted parameters')
        fits[label]=(coef,fixed)
        folder=out/('exact' if seed is None else f'seed_{seed}');folder.mkdir()
        np.savez_compressed(folder/'geometry_fit.npz',coefficients=coef,fixed_m=fixed)
        parameters.append(dict(fit=label,seed=seed,training_episodes=len(sample),draws=sum(len(y) for _,y in sample),fixed_m=fixed,**{f'coef{i}':float(z) for i,z in enumerate(coef)}))
    pd.DataFrame(draws).to_csv(out/'resampling_lineage.csv',index=False)
    pd.DataFrame(parameters).to_csv(out/'fit_parameters.csv',index=False)
    rows=[];diag=[];raw_diag=[];seen=set()
    for r in val.itertuples(index=False):
        for key,coarse,q,X,n,road,tree,poses,masks,y,last_cloud in windows(r):
            check(key in expected and key not in seen,'Unexpected development window');seen.add(key)
            for reg,mask in masks.items():
                for s in legacy_seeds:
                    ref=refs[s].loc[(*key,reg)]
                    check(mask.sum()==ref.valid_cells and ((y[0]>0)&mask).sum()==ref.truth,'Frozen mask count drift')
            oracle=road[tree.query(original.xy(q))[1]] if len(q) else q
            _,tc,th=poses[1];target=h.local(road,tc,th)
            diag.extend(diagnostic(h,a,key,coarse,q,n,road,tree,poses,masks))
            # Raw past depth vs map, without codec/pose/crop. Different support;
            # isolates a possible sensor-surface versus reference mismatch, not an arm score.
            for arm,z in [('last_past_raw_depth',last_cloud),('coarse',coarse),('detail',q)]:
                dd=h.nearest(z,road)
                raw_diag.append(dict(episode=key[0],anchor=key[1],target=key[2],arm=arm,points=len(z),
                    median_cm=float(np.median(dd)) if len(dd) else np.nan,
                    p90_cm=float(np.percentile(dd,90)) if len(dd) else np.nan,
                    within_2p5=float(np.mean(dd<=2.5+h.EPS)) if len(dd) else np.nan))
            for pose,pc,ph in poses:
                for reg in h.REGIONS:
                    mask=masks[reg];ref=h.restrict(target,mask)
                    common=dict(episode=key[0],anchor=key[1],target=key[2],pose=pose,region=reg,target_kind='perimeter')
                    base={arm:h.continuous(h.restrict(h.local(z,pc,ph),mask),ref)
                          for arm,z in [('coarse',coarse),('detail',q),('oracle_map',oracle)]}
                    for label,(coef,fixed) in fits.items():
                        scores=dict(base)
                        for arm,z in [('fixed',q+fixed*n),('learned',original.correct(q,X,n,coef))]:
                            scores[arm]=h.continuous(h.restrict(h.local(z,pc,ph),mask),ref)
                        for arm in ARMS: rows.append(dict(fit=label,**common,arm=arm,**scores[arm]))
        print('Dev',r.episode,'cumulative windows',len(seen),flush=True)
    check(bool(seen) and (args.smoke or seen=={k for k in expected if k[3]==2.}), 'Incomplete development windows')
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False)
    # Keep original V76B count pooling; do not aggregate across resampling fits.
    ep=pd.concat([h.aggregate(g.drop(columns='fit')).assign(fit=label) for label,g in df.groupby('fit')],ignore_index=True)
    ep.to_csv(out/'fit_episodes.csv',index=False)
    exact=ep[ep.fit=='exact'].drop(columns='fit');exact.to_csv(out/'exact_episodes.csv',index=False)
    exact.groupby(KEYS+['arm'])[list(METRICS)].mean().to_csv(out/'exact_summary.csv')
    seeded=ep[ep.fit!='exact']
    seed_avg=seeded.groupby(['episode']+KEYS+['arm'])[list(METRICS)].mean().reset_index()
    seed_avg.to_csv(out/'seed_averaged_episodes.csv',index=False)
    seed_avg.groupby(KEYS+['arm'])[list(METRICS)].mean().to_csv(out/'summary.csv')
    seed_summary=seeded.groupby(['fit']+KEYS+['arm'])[list(METRICS)].mean().reset_index()
    seed_summary.to_csv(out/'seed_summary.csv',index=False)
    pairs=[]
    for label,g in ep.groupby('fit'):pairs.extend(pair_stats(g,label))
    pairs.extend(pair_stats(seed_avg,'seed_average'))
    pp=pd.DataFrame(pairs);pp.to_csv(out/'paired.csv',index=False)
    primary=pp[(pp.pose=='learned')&(pp.region=='historical_only')&(pp.metric=='F2.5')&(pp.method=='learned')&(pp.reference=='fixed')]
    primary.to_csv(out/'primary.csv',index=False)
    rs=primary[primary.fit.isin([str(s) for s in SEEDS])]
    write_json(out/'seed_sensitivity.json',dict(n_seeds=len(rs),mean_gain_pp=rs.gain_pp.mean(),
        sd_gain_pp=rs.gain_pp.std(ddof=1),min_gain_pp=rs.gain_pp.min(),max_gain_pp=rs.gain_pp.max(),
        positive_seeds=int((rs.gain_pp>0).sum()),note='descriptive training-resampling sensitivity, not additional independent test episodes'))
    print(primary.to_string(index=False),flush=True)
    ddf=pd.DataFrame(diag);ddf.to_csv(out/'oracle_diagnostic_windows.csv',index=False)
    raw_df=pd.DataFrame(raw_diag);raw_df.to_csv(out/'raw_world_distances.csv',index=False)
    raw_df.groupby(['episode','arm'])[['median_cm','p90_cm','within_2p5']].mean().groupby('arm').mean().to_csv(out/'raw_world_summary.csv')
    diagnostic_fields=['episode','region','arm','nx','ny','d20_sum','e20_sum']+[prefix+str(t) for t in h.TOLS for prefix in ('px','ry')]
    dep=pd.concat([h.aggregate(g[diagnostic_fields].assign(pose=mode,target_kind='perimeter')).assign(mode=mode)
                   for mode,g in ddf.groupby('mode')],ignore_index=True)
    dep.to_csv(out/'oracle_diagnostic_episodes.csv',index=False)
    dep.groupby(['mode','region','arm'])[list(METRICS)].mean().to_csv(out/'oracle_diagnostic_summary.csv')
    # Reproduction gate against original full run, if supplied. Compare all window counts and distances.
    if reference is not None:
        previous=pd.read_csv(reference/'windows.csv')
        now=df[df.fit=='exact'].drop(columns='fit')
        k=['episode','anchor','target','pose','region','target_kind','arm']
        old=previous.sort_values(k).reset_index(drop=True);new=now[old.columns].sort_values(k).reset_index(drop=True)
        check(old[k].equals(new[k]),'V77A original window identities differ')
        numeric=[x for x in old.columns if x not in k]
        diff=np.abs(old[numeric].to_numpy(float)-new[numeric].to_numpy(float))
        write_json(out/'exact_replay.json',dict(reference=reference,max_abs_diff=float(np.nanmax(diff)),rows=len(new)))
        check(np.allclose(old[numeric],new[numeric],rtol=1e-9,atol=1e-8,equal_nan=True),'Exact replay differs from original V77A; investigate before interpreting')
    check(all(sha(f)==digest for f,digest in hashes.items()),'Protected input/source/checkpoint changed')
    protocol['status']='complete';protocol['development_windows']=len(seen);protocol['exact_reference_checked']=reference is not None
    write_json(out/'protocol.json',protocol)
    print('Protected hashes passed. Development only. Saved',out,flush=True)


if __name__=='__main__':
    main()
