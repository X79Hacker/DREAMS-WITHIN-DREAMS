"""V31A: geometric BEV prototype, no neural training.
Static flat road, level calibrated camera. Simulator pose history by default.
Future views conditioned on logged commands and timing as if a known plan.
Recorded future poses only stratify scores. No free-space or occlusion inference.
"""
from pathlib import Path
import argparse,json
from datetime import datetime
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial import cKDTree

def config(path):
    return json.loads((path/'config.json').read_text())

def lift(p,c,limit):
    w,h,fx,fy,cx,cy,f,l,m,plane=c
    x,y=p[p[:,1]>cy].T
    z=fy*(m-plane)/(y-cy)
    ok=(z>.05)&(z<=limit)
    return complex(f,l)+z[ok]*(1-1j*(x[ok]-cx)/fx)

def render(local,c,move,angle):
    w,h,fx,fy,cx,cy,f,l,m,plane=c
    v=(local-move)*np.exp(-1j*angle)-complex(f,l)
    v=v[v.real>.05]
    u=(cx-fx*v.imag/v.real)*320/w
    y=(cy+fy*(m-plane)/v.real)*180/h
    ok=(u>=0)&(y>=0)&(u<320)&(y<180)
    mask=np.zeros((180,320),bool)
    mask[y[ok].astype(int),u[ok].astype(int)]=1
    return mask

class Map:
    def __init__(self,cell):
        self.cell=cell
        self.cells={}

    def add(self,world,t):
        # One centroid vote per occupied cell per observation.
        if not len(world): return np.empty(0,complex)
        keys,index=np.unique(np.floor(np.c_[world.real,world.imag]/self.cell).astype(np.int64),
                             axis=0,return_inverse=True)
        index=index.ravel()
        centers=(np.bincount(index,world.real)+1j*np.bincount(index,world.imag))/np.bincount(index)
        for key,z in zip(map(tuple,keys),centers):
            _,n,_=self.cells.get(key,(0,0,0))
            self.cells[key]=(z,n+1,t)
        return centers

    def read(self,pos,yaw,t,radius):
        if not self.cells: return np.array([],complex),np.array([],int),np.array([],float)
        z,n,last=map(np.asarray,zip(*self.cells.values()))
        rel=(z-pos)*np.exp(-1j*yaw)
        ok=np.abs(rel)<=radius
        return rel[ok],n[ok],t-last[ok]

def score(mask,ref,tree):
    pts=(np.argwhere(mask)[:,::-1]+.5)*6
    a=tree.query(pts)[0] if len(pts) else np.array([np.hypot(1920,1080)])
    b=cKDTree(pts).query(ref)[0] if len(pts) else a
    r=dict(empty=int(not len(pts)),cells=len(pts),chamfer=(a.mean()+b.mean())/2,gap95=np.quantile(b,.95))
    for t in (12,24):
        pr=(a<=t).mean()
        rec=(b<=t).mean()
        r.update({f'f1_{t}':2*pr*rec/max(pr+rec,1e-12),f'coverage_{t}':rec,f'precision_{t}':pr})
    return r

def font(n):
    for name in ('segoeui.ttf','DejaVuSans.ttf'):
        try: return ImageFont.truetype(name,n)
        except OSError: pass
    return ImageFont.load_default()

def gallery(file,rgb,cur,rel,age,radius,ref,masks,title):
    im=Image.new('RGB',(1280,820),'#101e31')
    draw=ImageDraw.Draw(im)
    def label(x,y,text,size=20,color='#eef5ff'):
        draw.text((x,y),text,font=font(size),fill=color)
    label(24,13,'V31A   /   Road boundary memory',30)
    label(24,57,title,17)
    for x,name in [(22,'Current camera'),(444,'Current BEV'),(866,'Persistent BEV')]:
        label(x,105,name)
    im.paste(Image.fromarray(rgb).resize((390,220)),(22,143))
    label(22,384,'Green   Current observation',18,'#48edb9')
    label(22,414,'Amber   Earlier observations',18,'#ffb858')
    label(22,444,'Blank   Unknown or unmarked',17)
    for x,cloud,old in [(444,cur,np.zeros(len(cur),bool)),(866,rel,age>1e-7)]:
        draw.rectangle((x,143,x+390,533),fill='#071321')
        cx,cy=x+195,338
        scale=189/radius
        for i in range(-int(radius),int(radius)+1):
            q=int(i*scale)
            draw.line((cx+q,149,cx+q,527),fill='#20354b')
            draw.line((cx-189,cy+q,cx+189,cy+q),fill='#20354b')
        for sel,color in [(old,'#ffb858'),(~old,'#48edb9')]:
            z=cloud[sel]
            if len(z):
                draw.point(list(zip((cx-z.imag*scale).astype(int).tolist(),(cy-z.real*scale).astype(int).tolist())),fill=color)
        draw.polygon([(cx,cy-10),(cx-6,cy+6),(cx+6,cy+6)],fill='white')
    label(22,488,'Grid 1 m   /   Forward is up',17)
    label(22,553,'1.0 s forecast   /   Blue = reference    Orange = prediction    Green = same cell',19)
    truth=np.zeros((180,320),bool)
    truth[(ref[:,1]/6).astype(int),(ref[:,0]/6).astype(int)]=True
    for x,(name,mask) in zip((22,444,866),masks.items()):
        label(x,586,name,17)
        colors=np.array([[7,19,33],[80,174,255],[255,163,68],[72,237,185]],np.uint8)
        im.paste(Image.fromarray(colors[truth.astype(int)+2*mask.astype(int)]).resize((352,198),Image.Resampling.NEAREST),(x,613))
    im.save(file)

def episode(row,read,meta,source,args,folder):
    d=audit.session(row.episode,read,row.telemetry_sha256)
    root=source/row.telemetry_sha256
    with np.load(root/'data.npz',allow_pickle=False) as a:
        if not bool(a['enabled']): return [],'geometry disabled'
        past,future=a['past'],a['future']
    c=warp.camera(read)
    if tuple(c[:2])!=(1920,1080) or c[-2]<=c[-1]: raise ValueError('Invalid HD camera')
    times=d.sim_time_s.to_numpy(float)
    names=d.image.astype(str).tolist()
    curves=audit.curves_for(read,set(names))
    pos,theta=warp.v16.v11.estimated_trajectory(d,meta['calibration_forward'],meta['calibration_turn'])
    yaw=np.deg2rad(d.gt_yaw_deg.to_numpy(float))
    if args.history=='sim':
        body=d.gt_x_m.to_numpy(float)+1j*d.gt_y_m.to_numpy(float)
        heading=yaw
    else:
        body,heading=pos,theta
    if not all(np.isfinite(x).all() for x in [times,body,heading,pos,theta,yaw]) or np.any(np.diff(times)<0):
        raise ValueError('Bad telemetry '+row.episode)
    eligible=[]
    for i,tail in enumerate(past):
        a=tail[-1]
        wanted=times[a]-np.array([3.8,2.8,1.8,1.2])
        if wanted[0]<times[0]-1e-6: continue
        ids=np.array([audit.V.nearest_index(times,q) for q in wanted])
        if np.max(np.abs(times[ids]-wanted))>.15 or np.any(np.diff(times[np.r_[ids,tail]])<=0): continue
        eligible.append((int(a),i))
    if not eligible: return [],'no eligible windows'
    eligible.sort()
    chosen=eligible[len(eligible)//2][1]
    folder.mkdir()
    memory=Map(args.cell_mm/1000)
    rows=[]; next_frame=0; skipped=0
    def points(j):
        return audit.points(np.asarray(audit.draw(curves.get(names[j],[]),1920))>0)
    for anchor,i in eligible:
        while next_frame<=anchor:
            n=next_frame
            xyz=lift(points(n),c,args.radius)
            latest=memory.add(body[n]+np.exp(1j*heading[n])*xyz,times[n])
            next_frame+=1
        cur=(latest-body[anchor])*np.exp(-1j*heading[anchor])
        cur=cur[np.abs(cur)<=args.radius]
        rel,count,age=memory.read(body[anchor],heading[anchor],times[anchor],args.radius)
        stable=rel[(age<1e-7)|(count>=2)]
        if i==chosen:
            np.savez_compressed(folder/'map.npz',forward_m=rel.real,left_m=rel.imag,
                observations=count,age_s=age,anchor=anchor,window=i,cell_mm=args.cell_mm)
        for k,j in enumerate(future[i]):
            if j<=anchor: raise ValueError('Invalid forecast time')
            ref=points(j)
            if not len(ref): skipped+=1; continue
            move=(pos[j]-pos[anchor])*np.exp(-1j*theta[anchor])
            angle=theta[j]-theta[anchor]
            masks={name:render(z,c,move,angle) for name,z in
                   [('current',cur),('persistent',rel),('confirmed',stable)]}
            tree=cKDTree(ref)
            turn='sharp' if abs(np.rad2deg(np.angle(np.exp(1j*(yaw[j]-yaw[anchor])))))>=15 else 'other'
            for name,mask in masks.items():
                rows.append(dict(episode=row.episode,window=i,anchor=anchor,target=j,method=name,
                    horizon_s=round(float(warp.HORIZONS[k]),2),turn=turn,**score(mask,ref,tree)))
            if i==chosen and k==2:
                rgb=np.load(root/'rgb.npy',mmap_mode='r')[anchor]
                gallery(folder/'overview.png',rgb,cur,rel,age,args.radius,ref,masks,
                        f'{Path(row.episode).name}   /   frame {anchor}   /   {args.history} history')
    return rows,f'{len(eligible)} windows, {skipped} empty references'

def report(rows,out):
    df=pd.DataFrame(rows)
    df.to_csv(out/'windows.csv',index=False)
    data=pd.concat([df,df.assign(turn='all')],ignore_index=True)
    ep=data.drop(columns=['window','anchor','target']).groupby(['turn','horizon_s','method','episode']).mean(numeric_only=True)
    ep.to_csv(out/'episodes.csv')
    means=ep.groupby(level=['turn','horizon_s','method']).mean()
    means.to_csv(out/'means.csv')
    pairs=[]
    for (turn,h),g in ep.groupby(level=['turn','horizon_s']):
        for name in ('persistent','confirmed'):
            delta=g.xs(name,level='method')-g.xs('current',level='method')
            if delta.isna().any().any(): raise ValueError('Unmatched windows')
            pairs.append(dict(turn=turn,horizon_s=h,method=name,episodes=len(delta),
                wins=int((delta.f1_24>0).sum()),f1_gain=delta.f1_24.mean(),strict_gain=delta.f1_12.mean(),
                precision_gain=delta.precision_24.mean(),coverage_gain=delta.coverage_24.mean(),
                chamfer_reduction=-delta.chamfer.mean(),gap95_reduction=-delta.gap95.mean()))
    pairs=pd.DataFrame(pairs)
    pairs.to_csv(out/'paired.csv',index=False)
    print('Geometric projection only | validation | equal episode weighting')
    print(means.loc['all'].round(5).to_string())
    print('Relative to current frame | positive favors history')
    print(pairs.query("turn=='all' or horizon_s==1").round(5).to_string(index=False))
    print('Output',out.resolve())

def main():
    global audit,warp
    import dwd_v19a as audit
    import dwd_v17_future_warp as warp
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v19c-run',type=Path,default=Path('v19c_20261215_004034_473452'))
    ap.add_argument('--history',choices=['sim','commands'],default='sim')
    ap.add_argument('--cell-mm',type=float,default=5.)
    ap.add_argument('--radius',type=float,default=6.)
    ap.add_argument('--limit',type=int,default=0)
    args=ap.parse_args()
    if not 0<args.cell_mm<=100 or not 1<=args.radius<=100 or args.limit<0: ap.error('Invalid map parameters')
    v17=Path(config(args.v19c_run)['source_run'])
    c=config(Path(config(v17)['v16_run']))
    raw=(Path(c['v14'])/'run_metadata.json').read_bytes()
    meta=json.loads(raw)
    ctrl=(Path(c['v15_run'])/'control.pt').read_bytes()
    if warp.digest(ctrl)!=c['control_sha256']: raise ValueError('Changed control checkpoint')
    source=Path(c['cache'])/warp.digest(ctrl+raw+b'v16a')[:16]
    split=pd.read_csv(v17/'episode_split.csv')
    if split.telemetry_sha256.duplicated().any(): raise ValueError('Duplicate signatures')
    val=split[split.split=='validation']
    readers=dict(audit.V.discover([Path(r) for r in meta['training_roots']]))
    if args.limit: val=val.head(args.limit)
    out=Path('v31a_bev_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    print('V31A',args.history,'history | planned commands |',out.resolve(),flush=True)
    rows=[]; log=[]
    for i,r in enumerate(val.itertuples(index=False),1):
        folder=out/f'episode_{i:02d}'
        print(i,'/',len(val),Path(r.episode).name,flush=True)
        records,status=episode(r,readers[r.episode],meta,source,args,folder)
        print(status,flush=True)
        rows.extend(records)
        log.append(dict(episode=r.episode,folder=folder.name,status=status))
        pd.DataFrame(log).to_csv(out/'manifest.csv',index=False)
    if not rows: raise ValueError('No geometry windows. Check manifest.csv')
    report(rows,out)

if __name__=='__main__': main()
