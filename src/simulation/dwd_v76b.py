"""Read-only 2 s V76A audit. Run beside the original V76A/V75D/V60B scripts.
Default: all development windows. --smoke: first window, first seed.
--adapters points to a completed V76A directory, not its seed subfolder.
All oracle poses and map geometry are diagnostic. No fitting or model selection.
The 1024 byte limit applies separately to each persistent packet, not tensors,
diagnostic copies, reference sets or network weights.
"""
import argparse, copy, json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import torch
import dwd_v76a as m
import dwd_v60b as original
a,b,c,p,v,w,D=m.a,m.b,m.c,m.p,m.v,m.w,m.codec
EPS=1e-10
TOLS=(1.25,2.5,5,10)
REGIONS=('historical_only','full')

def check(ok,msg):
    if not ok: raise ValueError(msg)

def local(q,center,yaw):
    return (q-center)*np.exp(-1j*yaw)

def restrict(q,mask):
    r,k,ok=p.grid_indices(q,0j,0.)
    return q[ok][mask[r,k]]

def nearest(x,y):
    if not len(x):return np.empty(0)
    if not len(y):return np.full(len(x),np.inf)
    def xy(q):return np.column_stack((q.real,q.imag))
    return cKDTree(xy(y)).query(xy(x))[0]*100

def continuous(x,y):
    # Symmetric tolerance (many-to-one) with both sides cropped identically.
    d,e=nearest(x,y),nearest(y,x)
    out=dict(nx=len(x),ny=len(y))
    for t in TOLS:
        out['px'+str(t)]=int((d<=t+EPS).sum())
        out['ry'+str(t)]=int((e<=t+EPS).sum())
    out['d20_sum']=np.minimum(d,20).sum()
    out['e20_sum']=np.minimum(e,20).sum()
    return out

def aggregate(df):
    z=df.groupby(['episode','pose','region','target_kind','arm']).sum(numeric_only=True)
    for t in TOLS:
        k=str(t)
        pr=z['px'+k]/z.nx.clip(lower=1)
        rc=z['ry'+k]/z.ny.clip(lower=1)
        z['F'+k]=(2*pr*rc/(pr+rc).clip(lower=EPS)).where(z.ny>0)
    z['pred_to_ref_cm20']=z.d20_sum/z.nx.replace(0,np.nan)
    z['ref_to_pred_cm20']=z.e20_sum/z.ny.replace(0,np.nan)
    return z.reset_index()

def packet_points(pkt):
    raw,detail=D.unpack(pkt)
    cells=c.decode(raw)[1]
    coarse=np.array([complex(x+.5,y+.5)/20 for x,y in cells],complex)
    fine=D.points(pkt,'v75d_detail')
    fine=fine[:,0]+1j*fine[:,1]
    check(len(fine)==len(coarse) and np.all(abs(fine-coarse)<=.02652),'Subcell mismatch')
    return coarse,fine,len(detail)

def perimeter(ep,index,records):
    layouts={r['layout_key'] for r in records}
    check(len(layouts)==1,'Expected one static road')
    g=v.load(ep/index['layouts'][next(iter(layouts))]['geometry_file'])
    lines=[m.g.sample_polyline(q['polyline_xyz_m'],.0025,q['closed'])
           for q in g['boundaries'] if q['kind']=='perimeter']
    check(bool(lines),'Missing continuous perimeter')
    q=np.concatenate(lines)
    check(len(q) and np.isfinite(q).all(),'Bad perimeter')
    return q

def probe(net,x,u,y):
    # Dev sensitivity only. No optimizer or parameter mutation.
    net.eval()
    x=x.detach().requires_grad_(True)
    z=net(x,u)
    loss=b.a.objective(z,y)
    params=list(net.branch.parameters())
    grads=torch.autograd.grad(loss,[x]+params)
    check(all(torch.isfinite(g).all() for g in grads),'Nonfinite gradient')
    check(all(not q.requires_grad for q in net.base.parameters()),'Unfrozen backbone')
    return dict(loss=float(loss.detach()),input5_grad=grads[0][:,:5].norm().item(),
                extra3_grad=grads[0][:,5:].norm().item(),first_grad=grads[1].norm().item(),
                last_grad=grads[-2].norm().item(),extra_weights_grad=grads[1][:,5:].norm().item())

def self_test():
    D.self_test()
    check('learned_fourier_1024B' in original.ARMS and original.a is a,'V60B mismatch')
    q=np.array([.03+.02j,-.17+.04j])
    assert np.allclose(local(q*1j+3,3,np.pi/2),q)
    assert len(restrict(np.r_[q,20j],np.ones((120,120),bool)))==2
    assert continuous(q,q)['px1.25']==2 and continuous(q,q+.02)['px1.25']==0
    assert continuous(q,np.array([],complex))['px10']==0
    assert np.array_equal(w.grid(np.array([.005+.005j])),w.grid(np.array([.035+.005j])))
    pkt=p.empty()
    cloud=np.array([complex(i*.05+.003,j*.05+.004) for i in range(-15,15) for j in (-6,5)])
    for i in range(3):pkt=D.update(pkt,cloud,i,True)
    coarse,fine,n=packet_points(pkt)
    assert n and np.any(abs(coarse-fine)>0)
    g0,g1=[m.geometry(pkt,4,0j,0.,k) for k in [False,True]]
    assert np.any(g0!=g1) and np.allclose(g1[0].sum(),len(fine),atol=.001)
    assert np.array_equal(g0,m.geometry(D.unpack(pkt)[0],4,0j,0.,True))
    x=torch.tensor(np.concatenate([D.retrieve(pkt,cloud,4,0j,0.),g1])[None])
    u=torch.zeros(1,20); y=torch.zeros(1,4,120,120);y[:,2]=1;y[:,0,60,:]=1
    net=m.Adapter(b.models(56,'v52','cpu')['history']).eval()
    assert torch.equal(net(x,u),net.base(x[:,:5],u))
    init=probe(net,x,u,y)
    assert init['first_grad']==init['extra3_grad']==0 and init['last_grad']>0
    # Only a disposable synthetic model is changed here.
    with torch.no_grad():net.branch[-1].weight.normal_(std=.05)
    live=probe(net,x,u,y)
    assert live['first_grad']>0 and live['extra3_grad']>0
    assert all(q.grad is None for q in net.base.parameters())
    print('Synthetic packet, pose, mask, tolerance, splat and V76A gradient tests passed',flush=True)

def models(run,folder,seed,device):
    base=b.models(seed,'v52','cpu')['history']
    load=lambda f:torch.load(f/f'seed_{seed}'/'matched.pt',map_location='cpu',weights_only=True)
    base.load_state_dict(load(run)['learned_fourier_1024B'])
    state=load(folder)
    nets={}
    for arm in m.ARMS:
        net=m.Adapter(copy.deepcopy(base))
        net.load_state_dict(state[arm],strict=True)
        check(all(torch.equal(v,net.base.state_dict()[k]) for k,v in base.state_dict().items()),
              'V76A frozen weights differ from V60B')
        nets[arm]=net.eval().to(device)
    return base.eval().to(device),nets

def diff(x,y):
    return float(np.abs(x-y).mean()) if x.size else np.nan

def neural(nets,xs,u,y,masks,meta,rows,swaps,gradients,device):
    x,plan,label=[torch.as_tensor(z,dtype=torch.float32,device=device)
                  for z in (xs,u[None],y[None])]
    for seed,(base,adapters) in nets.items():
        info=dict(meta,seed=seed)
        with torch.no_grad():
            frozen=base(x[:1,:5],plan)[0,0].cpu().numpy()
        def score(name,z):
            check(np.isfinite(z).all(),'Bad logits')
            for reg in REGIONS:
                rows.append(dict(info,method=name,task='perimeter',region=reg,
                    **b.counts(z>=0,y[0]>0,masks[reg])))
        score('frozen_raw_on_coarse',frozen)
        for arm,net in adapters.items():
            with torch.no_grad():
                residual=.25*torch.tanh(net.branch(x))
                logits=net(x,plan.expand(2,-1))[:,0].cpu().numpy()
                residual=residual.cpu().numpy()
            for k,name in enumerate(m.ARMS):score('tuned_'+arm+'_on_'+name,logits[k])
            for reg in REGIONS:
                mask=masks[reg]
                l0,l1=logits[:,mask]
                truth=y[0][mask]>0
                flips=(l0>=0)!=(l1>=0)
                swaps.append(dict(info,trained=arm,region=reg,cells=mask.sum(),
                    splat_mae=diff(xs[0,5:][:,mask],xs[1,5:][:,mask]),
                    residual_mae=diff(residual[0][:,mask],residual[1][:,mask]),
                    logit_mae=diff(l0,l1),flips=flips.sum(),
                    helped=(flips&((l1>=0)==truth)).sum(),hurt=(flips&((l1>=0)!=truth)).sum()))
            if meta['pose']=='learned':
                k=m.ARMS.index(arm)
                gradients.append(dict(info,trained=arm,**probe(net,x[k:k+1],plan,label)))

def paired(df,keys,col,method,ref):
    out=[];rng=np.random.default_rng(76)
    for vals,g in df.groupby(keys):
        wide=g.pivot(index='episode',columns='arm',values=col)
        d=(wide[method]-wide[ref]).dropna().to_numpy()*100
        if not len(d):continue
        lo,hi=np.quantile(rng.choice(d,(10000,len(d))).mean(1),[.025,.975]) if len(d)>1 else (np.nan,np.nan)
        out.append(dict(zip(keys,vals),metric=col,method=method,reference=ref,n=len(d),
                        gain_pp=d.mean(),wins=int((d>0).sum()),lo=lo,hi=hi))
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=D.DEFAULT)
    ap.add_argument('--adapters',type=Path)
    for name in ('self-test','smoke','cpu','geometry-only'):ap.add_argument('--'+name,action='store_true')
    args=ap.parse_args()
    check(__debug__,'Run without -O')
    torch.set_num_threads(min(torch.get_num_threads(),4))
    self_test()
    if args.self_test:return
    run=args.run.resolve()
    folder=args.adapters or run/'v76a_20261218_231452_141196'
    device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    train,val,seeds,unused,refs,expected,hashes,cal=a.load_run(run.parent,False,'cpu')
    del unused
    split=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    cols=['sha256','role','group','family','path','status']
    normal=lambda d:d[cols].sort_values('sha256').reset_index(drop=True)
    check(normal(split).equals(normal(pd.concat([train,val]))) and
          not any('bev model1' in s.lower() for s in split.path),'Split mismatch')
    files=[run/n for n in ['split.csv','motion_residual.npz','motion_train_windows.csv','windows.csv']]
    lineage=set(pd.read_csv(files[2]).episode)
    check(lineage and lineage<=set(train.sha256),'Motion lineage')
    with np.load(files[1],allow_pickle=False) as f:
        i=list(f['horizons']).index(2.)
        motion=tuple(f[k][i] for k in ('means','stds','coefficients'))
    if args.smoke:seeds=seeds[:1];val=val.iloc[:1]
    if not args.geometry_only:
        files.extend(root/f'seed_{s}'/'matched.pt' for s in seeds for root in (run,folder))
    files.extend(Path(z.__file__) for z in (m,D,original,a,b,c,p,w))
    hashes.update({str(f):a.sha(f) for f in files})
    nets={} if args.geometry_only else {s:models(run,folder,s,device) for s in seeds}
    out=Path('v76b_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Output',out.resolve(),'device',device,flush=True)
    protocol=dict(args=vars(args),adapters=folder,seeds=seeds,hashes=hashes,
        primary='2 s learned pose historical_only detail minus coarse F2.5 against continuous perimeter',
        scoring='Perimeter sampled at <=2.5 mm. Both point sets cropped to fixed masks. Many-to-one distances. cm20 means distances capped at 20 cm.',
        past='Past 1.25 cm occupied cells projected with true pose for scoring only. Excludes current. Not a future boundary.',
        raster='Memory alone versus native boundary.pgm and rasterized continuous perimeter. Neural arms also receive current.',
        oracle='Actual future pose only for scoring targets and oracle diagnostics. Logged planned controls and privileged past depth/pose.',
        gradients='Dev objective sensitivity at saved weights only, no optimization. Not historical training gradients.',
        stats='Counts pooled within episode, then seeds averaged and episodes equally weighted. Paired episode bootstrap descriptive only.')
    (out/'protocol.json').write_text(json.dumps(protocol,default=str,indent=2))
    world=[];seen=set();geo=[];poses=[];raster=[];network=[];swaps=[];grads=[]
    for r in val.itertuples(index=False):
        ep=Path(r.path)
        d,t,pos,yaw,cmd=v.telemetry(r)
        idx=v.load(ep/'world_model/index.json')
        records={v.key(z['image']):z for z in idx['records']}
        clouds=w.depth(ep,d,t,records)
        road=perimeter(ep,idx,[records[v.key(name)] for name in d.image])
        data=sorted([z for z in b.a.read(r,cal) if z[4][3]==2.],key=lambda z:z[4][1])
        check(data,'No 2 s development windows')
        raw=small=fine=p.empty();cursor=0;history=set()
        for x,u,y,_,key in (data[:1] if args.smoke else data):
            sig,i,j,h=key
            check(sig==r.sha256 and key in expected and key not in seen and j>i,'Window mismatch')
            seen.add(key)
            while cursor<i:
                q=np.asarray(clouds[cursor],complex);time=float(t[cursor])
                raw=c.update(raw,q,time,1024,'fourier_residual')
                small=D.update(small,q,time,False);fine=D.update(fine,q,time,True)
                check(D.unpack(small)[0]==D.unpack(fine)[0]==raw and
                      len(small)<=len(raw)<=1024 and len(fine)<=1024,'Packet replay or budget')
                history.update(map(tuple,D.grid(q,80)))
                cursor+=1
            check(cursor==i and c.decode(raw)[0]<t[i],'Clock')
            f,move,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,h,cal)
            check(np.array_equal(u,plan),'Plan drift')
            res=a.predict(motion,f)
            center=pos[i]+(move+complex(*res[:2]))*np.exp(1j*yaw[i])
            heading=yaw[i]+angle+res[2]
            qs,qd,n=packet_points(fine)
            masks={k:z[0] for k,z in b.region_masks(torch.from_numpy(x[None]),(y[2]>0)[None]).items()}
            truth=y[0]>0
            for reg,mask in masks.items():
                ref=refs[seeds[0]].loc[(*key,reg)]
                check(mask.sum()==ref.valid_cells and (truth&mask).sum()==ref.truth,'Target or support drift')
            # Only scoring references use map geometry, past reference union or actual future pose.
            past=np.array([complex(xx+.5,yy+.5)/80 for xx,yy in sorted(history)],complex)
            targets={'past':local(past,pos[j],yaw[j]),'perimeter':local(road,pos[j],yaw[j])}
            dense_grid=w.grid(targets['perimeter'])
            meta=dict(episode=sig,anchor=i,target=j,horizon=h)
            # Direct world-space check independent of crop, pose and BEV grid.
            # Arc sampling <=2.5 mm gives <=1.25 mm distance error along polylines.
            for kind,pts in [('observations',past),('coarse',qs),('detail',qd)]:
                distances=nearest(pts,road)
                if len(distances):
                    world.append(dict(meta,arm=kind,points=len(pts),
                        median_cm=np.median(distances),p10_cm=np.percentile(distances,10),
                        p90_cm=np.percentile(distances,90),within_2p5cm=np.mean(distances<=2.5),
                        within_5cm=np.mean(distances<=5),within_10cm=np.mean(distances<=10)))
            mean_cm=lambda q:float(np.mean(abs(q))*100) if len(q) else np.nan
            poses.append(dict(meta,xy_cm=abs(center-pos[j])*100,yaw_deg=abs(np.degrees(a.wrap(heading-yaw[j]))),
                pose_shift_cm=mean_cm(local(qs,center,heading)-local(qs,pos[j],yaw[j])),
                detail_shift_cm=mean_cm(qd-qs),refined=n,cells=len(qs),raw_B=len(raw),compact_B=len(small),detail_B=len(fine)))
            for pose,pc,ph in [('learned',center,heading),('oracle',pos[j],yaw[j])]:
                info=dict(meta,pose=pose)
                q0,q1=local(qs,pc,ph),local(qd,pc,ph)
                for arm,q in zip(m.ARMS,(q0,q1)):
                    grid=w.grid(q)
                    for reg in REGIONS:
                        mask=masks[reg];pred=restrict(q,mask)
                        for kind,reference in targets.items():
                            geo.append(dict(info,region=reg,target_kind=kind,arm=arm,
                                            **continuous(pred,restrict(reference,mask))))
                        for kind,target in [('native',truth),('dense',dense_grid)]:
                            raster.append(dict(info,seed=0,region=reg,task=kind,method=arm,
                                               **b.counts(grid,target,mask)))
                if nets:
                    cur=clouds[i];time=float(t[i])
                    z=D.retrieve(small,cur,time,pc,ph)
                    check(np.array_equal(z,D.retrieve(fine,cur,time,pc,ph)) and
                          np.array_equal(z,p.retrieve(c.expand(raw),cur,time,pc,ph)),'Base feature mismatch')
                    xs=np.stack([np.concatenate([z,m.geometry(fine,time,pc,ph,k)]) for k in (False,True)])
                    check(np.isfinite(xs).all(),'Feature values')
                    neural(nets,xs,u,y,masks,info,network,swaps,grads,device)
        print('Audited',r.episode,'windows',len(seen),flush=True)
    check(args.smoke or seen=={k for k in expected if k[3]==2.},'Incomplete window set')
    def save(name,z):
        df=pd.DataFrame(z);df.to_csv(out/(name+'.csv'),index=False);return df
    world_df=save('world_distances',world)
    world_mean=world_df.groupby(['episode','arm']).mean(numeric_only=True).groupby('arm').mean()
    print('World distance to perimeter, cm, frame means',world_mean[['median_cm','within_2p5cm','within_5cm','within_10cm']].round(4))
    world_mean.to_csv(out/'world_summary.csv')
    pose_df=save('pose',poses)
    print('Mean shifts in cm',pose_df[['pose_shift_cm','detail_shift_cm']].mean().round(3).to_dict())
    cont=save('continuous_episodes',aggregate(save('continuous_windows',geo)))
    keys=['pose','region','target_kind']
    metrics=['F1.25','F2.5','F5','F10','pred_to_ref_cm20','ref_to_pred_cm20']
    summary=cont.groupby(keys+['arm'])[metrics].mean()
    summary.to_csv(out/'continuous_summary.csv')
    print(summary.xs('historical_only',level='region').round(4))
    pairs=paired(cont,keys,'F2.5','detail','coarse')
    interactions=[]
    for (region,kind),group in cont.groupby(['region','target_kind']):
        wide=group.pivot(index='episode',columns=['pose','arm'],values='F2.5')
        learn=wide['learned','detail']-wide['learned','coarse']
        oracle=wide['oracle','detail']-wide['oracle','coarse']
        for episode,value in (oracle-learn).items():
            interactions.append(dict(episode=episode,region=region,target_kind=kind,
                oracle_gain_pp=100*oracle[episode],learned_gain_pp=100*learn[episode],
                oracle_minus_learned_gain_pp=100*value))
    save('pose_interaction',interactions)
    for name,rows in [('raster',raster),('neural',network)]:
        if not rows:continue
        parts=[]
        for pose,group in save(name+'_windows',rows).groupby('pose'):
            parts.append(b.summarize(group).assign(pose=pose))
        epdf=save(name+'_seed_episodes',pd.concat(parts))
        avg=epdf.groupby(['pose','region','task','episode','method'])[b.METRICS].mean().reset_index()
        save(name+'_episodes',avg)
        report=avg.groupby(['pose','region','task','method'])[b.METRICS].mean()
        report.to_csv(out/(name+'_summary.csv'))
        print(name,report.xs('historical_only',level='region').round(5))
        tests=[('detail','coarse')] if name=='raster' else [
            ('tuned_detail_on_detail','tuned_coarse_on_coarse'),
            ('tuned_detail_on_detail','tuned_detail_on_coarse'),
            ('tuned_detail_on_detail','frozen_raw_on_coarse')]
        for arm,baseline in tests:
            pairs+=paired(avg.rename(columns={'method':'arm','task':'target_kind'}),keys,'dice',arm,baseline)
    if nets:
        print('Saved-weight gradient probe',save('gradients',grads).groupby('trained')[['first_grad','last_grad','extra3_grad']].mean())
        changes=save('swaps',swaps)
        print('Input swap counts',changes.groupby(['pose','region','trained'])[['flips','helped','hurt']].sum())
    z=save('paired',pairs)
    print(z[z.region=='historical_only'].round(5).to_string(index=False))
    check(all(a.sha(f)==s for f,s in hashes.items()),'Source changed')
    print('Protected hashes and windows passed. Development only. Saved',out.resolve())

if __name__=='__main__':main()
