"""Train V14 on the expanded episode pool; optionally evaluate a fresh final set.

The current episode roots are deduplicated by telemetry and checked for the
RGB/Fourier/depth/camera files required by the V13 point-depth model. Episodes
are split by episode within each source folder, with a fixed seed. A separate
--final-test-root is never scanned for training or validation.

Example (Windows CMD):
  python dwd_v14_expanded_point_train.py "C:\\world model" "C:\\world model1" "C:\\world model2" "C:\\world model4" "C:\\world models" "C:\\world models3" --v11-run "C:\\Dreams-Within-Dreams\\v11_geometry_image_hybrid_20261213_155415" --final-test-root "C:\\world model5"
"""
from pathlib import Path
from datetime import datetime
import argparse, hashlib, json, random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
import dwd_v10b_image_outline as v10
import dwd_v11_geometry_image_hybrid as v11
import dwd_v11_new_track_eval as eval11
import dwd_v13_point_depth as v13


def signature(ep):
    values=ep['data'][['sim_time_s','gt_x_m','gt_y_m','gt_yaw_deg']].to_numpy(float)
    return hashlib.sha256(values.tobytes()).hexdigest()


def load_pool(roots):
    episodes=[];seen={}
    for root in roots:
        if not root.exists():
            print('Root missing; skipped:',root,flush=True);continue
        for label,read in v10.discover([root]):
            try:
                ep=v10.load_episode(label,read);ep['read']=read;ep['source_root']=str(root)
                sig=signature(ep)
                if sig in seen:
                    print('Duplicate skipped:',label,'matches',seen[sig],flush=True);continue
                # Fail early on missing/incompatible records instead of
                # silently training an all-zero point input. Actual point
                # projection waits until train-only command calibration exists.
                v13.camera(ep)
                depth=v13.csv_read(read,'depth/image-samples.csv')
                required={'image','world_x_m','world_z_m','image_x_continuous_px','image_y_continuous_px'}
                if depth.empty or required-set(depth.columns):raise ValueError('depth sample CSV is empty or missing required columns')
                matched=depth.image.astype(str).isin(set(ep['data'].image.astype(str))).sum()
                if matched==0:raise ValueError('depth sample image names do not match episode frames')
                seen[sig]=label;episodes.append(ep)
                print(f'Accepted {len(episodes)}: {label} | matching depth rows {matched}',flush=True)
            except Exception as exc:
                print('Episode skipped:',label,'|',str(exc),flush=True)
    if len(episodes)<10:raise SystemExit(f'Only {len(episodes)} usable unique episodes; need at least 10.')
    return episodes


def split_by_source(episodes,val_fraction,seed):
    rng=np.random.default_rng(seed);groups={}
    for i,ep in enumerate(episodes):groups.setdefault(ep['source_root'],[]).append(i)
    train=[];val=[]
    for root,ids in sorted(groups.items()):
        ids=np.asarray(ids,dtype=int);rng.shuffle(ids)
        nval=int(round(len(ids)*val_fraction))
        if len(ids)>=4:nval=max(1,min(len(ids)-1,nval))
        else:nval=0
        val.extend(ids[:nval].tolist());train.extend(ids[nval:].tolist())
    if not val:raise SystemExit('No validation episodes; add more episodes per source or lower --val-fraction.')
    rng.shuffle(train);rng.shuffle(val)
    return set(train),set(val)


def build_inputs(episodes,forward,turn,split_label):
    trajectories={};cameras={};scenes={};points={}
    for i,ep in enumerate(episodes,1):
        name=ep['name'];trajectories[name]=v11.estimated_trajectory(ep['data'],forward,turn)
        cameras[name]=v13.camera(ep);scenes[name],reason=eval11.track_camera(ep)
        if reason:print('Geometry prior disabled:',Path(name).name,'|',reason,flush=True)
        points[name]=v13.point_sets(ep,trajectories[name],cameras[name])
        if sum(len(x) for x in points[name])==0:raise ValueError(f'No projected depth points for {name}; check camera/pose calibration.')
        if i%10==0 or i==len(episodes):print(f'{split_label}: prepared depth points {i}/{len(episodes)}',flush=True)
    return trajectories,cameras,scenes,points


def episode_metric(model,ds,base,episodes,device,point_model,batch_size):
    records=[];model.eval()
    names=sorted({episodes[row[0]]['name'] for row in base.rows})
    for n,name in enumerate(names,1):
        ids=[i for i,row in enumerate(base.rows) if episodes[row[0]]['name']==name]
        dl=DataLoader(Subset(ds,ids),batch_size=batch_size,shuffle=False,num_workers=0,collate_fn=v13.collate)
        rows=v13.metric(model,dl,device,point_model=point_model)
        for h,iou,mae in rows:records.append({'episode':name,'horizon_s':h,'iou':iou,'pixel_mae':mae})
        if n%10==0 or n==len(names):print(f'Evaluated {n}/{len(names)} episodes',flush=True)
    return pd.DataFrame(records)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('roots',nargs='+',type=Path,help='All current episode collection folders; exclude the fresh final-test folder')
    ap.add_argument('--v11-run',type=Path,required=True)
    ap.add_argument('--final-test-root',type=Path,default=None,help='Optional separate folder of fresh episodes; never used for training/selection')
    ap.add_argument('--epochs',type=int,default=12);ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--val-fraction',type=float,default=.15);ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    if not 0.05<=args.val_fraction<=0.4:raise SystemExit('--val-fraction must be between 0.05 and 0.4')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    eps=load_pool(args.roots)
    train_ids,val_ids=split_by_source(eps,args.val_fraction,args.seed)
    train_eps=[eps[i] for i in sorted(train_ids)]
    forward,turn=v11.fit_command_calibration(train_eps)
    print('Unique usable episodes:',len(eps),'train:',len(train_ids),'validation:',len(val_ids),flush=True)
    print('Train-only command calibration:',forward,turn,flush=True)
    traj,cams,scenes,points=build_inputs(eps,forward,turn,'development')
    tb=v10.WindowSet(eps,train_ids);vb=v10.WindowSet(eps,val_ids)
    if not len(tb) or not len(vb):raise SystemExit(f'Insufficient windows: train={len(tb)} validation={len(vb)}')
    td=v13.PointWindows(tb,eps,traj,cams,points,scenes);vd=v13.PointWindows(vb,eps,traj,cams,points,scenes)
    device='cuda' if torch.cuda.is_available() else 'cpu';print('Device',device,flush=True)
    tl=DataLoader(td,batch_size=args.batch_size,shuffle=True,num_workers=0,collate_fn=v13.collate,pin_memory=device=='cuda')
    vl=DataLoader(vd,batch_size=args.batch_size,shuffle=False,num_workers=0,collate_fn=v13.collate)
    model=v13.PointHybrid().to(device);v13.init_v11(model,args.v11_run/'hybrid_model.pt')
    baseline=v11.HybridNet().to(device)
    baseline.load_state_dict(torch.load(args.v11_run/'hybrid_model.pt',map_location=device,weights_only=True));baseline.eval()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    best=-1.;best_state=None;history=[]
    for epoch in range(1,args.epochs+1):
        model.train();losses=[]
        for rgb,o,ha,fa,y,g,p,f in tl:
            rgb=rgb.to(device);o=o.to(device);ha=ha.to(device);fa=fa.to(device);y=y.to(device);g=g.to(device)
            opt.zero_grad(set_to_none=True)
            loss=v11.hybrid_loss(model(rgb,o,ha,fa,g,p,f),y)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        rows=v13.metric(model,vl,device,point_model=True)
        val=pd.DataFrame(rows,columns=['horizon_s','iou','pixel_mae'])
        score=float(val.groupby('horizon_s').iou.mean().mean())
        history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),'val_macro_iou':score})
        print(f'Epoch {epoch}/{args.epochs} train {np.mean(losses):.4f} validation_macro_iou {score:.4f}',flush=True)
        if score>best:
            best=score;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state);model.eval()
    out=Path.cwd()/('v14_expanded_point_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir()
    torch.save(best_state,out/'point_model.pt');pd.DataFrame(history).to_csv(out/'training.csv',index=False)
    manifest=[]
    for i,ep in enumerate(eps):manifest.append({'episode':ep['name'],'source_root':ep['source_root'],'split':'train' if i in train_ids else 'validation','telemetry_sha256':signature(ep)})
    pd.DataFrame(manifest).to_csv(out/'episode_split.csv',index=False)
    with torch.no_grad():
        val11=episode_metric(baseline,vd,vb,eps,device,False,args.batch_size)
        val14=episode_metric(model,vd,vb,eps,device,True,args.batch_size)
    paired=val11.rename(columns={'iou':'v11_iou','pixel_mae':'v11_mae'}).merge(val14.rename(columns={'iou':'v14_iou','pixel_mae':'v14_mae'}),on=['episode','horizon_s'])
    paired['gain']=paired.v14_iou-paired.v11_iou
    val_episode=paired.groupby(['episode','horizon_s'],as_index=False)[['v11_iou','v14_iou','gain','v11_mae','v14_mae']].mean()
    val_episode.to_csv(out/'validation_per_episode.csv',index=False)
    val_summary=val_episode.groupby('horizon_s')[['v11_iou','v14_iou','gain','v11_mae','v14_mae']].mean();val_summary.to_csv(out/'validation_summary.csv')
    print('\nExpanded-pool validation comparison (development only)');print(val_summary.to_string(float_format=lambda x:f'{x:.4f}'))
    (out/'run_metadata.json').write_text(json.dumps({'episodes_found':len(eps),'train_episodes':len(train_ids),'validation_episodes':len(val_ids),'train_windows':len(tb),'validation_windows':len(vb),'device':device,'seed':args.seed,'val_fraction':args.val_fraction,'calibration_forward':forward.tolist(),'calibration_turn':turn.tolist(),'training_roots':[str(x) for x in args.roots],'final_test_root':None if args.final_test_root is None else str(args.final_test_root),'protocol':'Deduplicate telemetry; validate required RGB, Fourier, depth and camera data. Episode-level split within each source root. Final-test root is excluded from training and validation.'},indent=2),encoding='utf-8')

    if args.final_test_root is not None:
        if not args.final_test_root.exists():raise SystemExit('Final-test root does not exist: '+str(args.final_test_root))
        final_eps=eval11.load_new_track(args.final_test_root)
        # Reject any telemetry overlap with the development pool.
        dev_sigs={signature(ep) for ep in eps};fresh=[]
        for ep in final_eps:
            if signature(ep) in dev_sigs:print('Final-test duplicate skipped:',ep['name'],flush=True)
            else:fresh.append(ep)
        final_eps=fresh
        if not final_eps:raise SystemExit('No unique final-test episodes remain after deduplication.')
        ftraj,fcams,fscenes,fpoints=build_inputs(final_eps,forward,turn,'final-test')
        fb=v10.WindowSet(final_eps,set(range(len(final_eps))))
        if not len(fb):raise SystemExit('No eligible final-test windows.')
        fd=v13.PointWindows(fb,final_eps,ftraj,fcams,fpoints,fscenes)
        f11=episode_metric(baseline,fd,fb,final_eps,device,False,args.batch_size)
        f14=episode_metric(model,fd,fb,final_eps,device,True,args.batch_size)
        final=f11.rename(columns={'iou':'v11_iou','pixel_mae':'v11_mae'}).merge(f14.rename(columns={'iou':'v14_iou','pixel_mae':'v14_mae'}),on=['episode','horizon_s'])
        final['gain']=final.v14_iou-final.v11_iou
        per=final.groupby(['episode','horizon_s'],as_index=False)[['v11_iou','v14_iou','gain','v11_mae','v14_mae']].mean()
        summaries=[]
        for h,g in per.groupby('horizon_s'):
            ci=eval11.paired_bootstrap(g.gain.to_numpy(),seed=int(h*1000)+140)
            summaries.append({'horizon_s':float(h),'episodes':len(g),'v11_iou':float(g.v11_iou.mean()),'v14_iou':float(g.v14_iou.mean()),'mean_paired_gain':float(g.gain.mean()),'episodes_improved':int((g.gain>0).sum()),'bootstrap_95ci_low':ci[0],'bootstrap_95ci_high':ci[1],'v11_mae':float(g.v11_mae.mean()),'v14_mae':float(g.v14_mae.mean())})
        macro=per.groupby('episode').gain.mean();macro_ci=eval11.paired_bootstrap(macro.to_numpy(),seed=914)
        per.to_csv(out/'final_test_per_episode.csv',index=False);pd.DataFrame(summaries).to_csv(out/'final_test_summary.csv',index=False)
        (out/'final_test_results.json').write_text(json.dumps({'episodes':len(final_eps),'macro_paired_gain':float(macro.mean()),'macro_bootstrap_95ci':macro_ci,'by_horizon':summaries,'protocol':'V14 selected by development validation; this separate final-test root was not used for training, calibration, or checkpoint selection.'},indent=2),encoding='utf-8')
        print('\nFrozen V11 vs V14 on fresh final episodes');print(pd.DataFrame(summaries).to_string(index=False,float_format=lambda x:f'{x:.4f}'));print(f'Macro paired gain {macro.mean():+.4f}; episode bootstrap 95% CI [{macro_ci[0]:+.4f}, {macro_ci[1]:+.4f}]')
    print('Output',out.resolve())


if __name__=='__main__':main()
