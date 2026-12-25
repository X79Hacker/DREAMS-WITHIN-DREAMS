"""V19A: validation-only Fourier rasterization audit. No training.
Run beside dwd_v16_spatial.py. Reads the original V16 development cache.
"""
from pathlib import Path
from datetime import datetime
import argparse, hashlib, json
from collections import defaultdict
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import label
from scipy.spatial import cKDTree
import dwd_v16_spatial as v16

DEFAULT = 'v16_spatial_20261214_211657_585461'
HD = (1920,1080)
METHODS = ('legacy80','direct80','direct160','direct320')
V = v16.v10


def session(name,read,sig):
    # Match the exact frame ordering used to build the V16 cache.
    loader=getattr(getattr(V,'motion',V),'episode_data',None)
    if loader:
        d=loader(read,name)
        if v16.exp.signature({'data':d})==sig:
            return d
    print('Using original RGB loader to recover filtered frame order',flush=True)
    ep=V.load_episode(name,read)
    if v16.exp.signature(ep)!=sig:
        raise ValueError('Changed episode telemetry: '+name)
    return ep['data']


def curves_for(read,names):
    with read('visometra/fourier.csv') as f:
        df=pd.read_csv(f,encoding='utf-8-sig',usecols=['image','region_id','path_id',
                                                       'frequency','real','imaginary'])
    df=df[df.image.astype(str).isin(names)]
    paths=defaultdict(list)
    for (image,_,_),g in df.groupby(['image','region_id','path_id'],dropna=False):
        k=g.frequency.to_numpy().astype(int)
        keep=(k>=-128)&(k<128)
        spec=np.zeros(256,np.complex64)
        spec[k[keep]%256]=g.real.to_numpy()[keep]+1j*g.imaginary.to_numpy()[keep]
        xy=np.fft.ifft(spec)*256
        xy=xy[np.isfinite(xy)]
        if len(xy)>1:
            paths[str(image)].append(xy)
    return paths


def draw(paths,w):
    # Same 256-point reconstruction, clipping, open path and stroke as V10.
    h=w*9//16
    im=Image.new('L',(w,h))
    pen=ImageDraw.Draw(im)
    for a in paths:
        xs=np.clip(a.real*w/1920,0,w-1)
        ys=np.clip(a.imag*h/1080,0,h-1)
        pen.line(list(zip(xs.tolist(),ys.tolist())),fill=255,width=1)
    return im


def render(paths):
    m=draw(paths,160)
    return {'legacy80':m.resize((80,45),Image.Resampling.NEAREST),
            'direct80':draw(paths,80),'direct160':m,'direct320':draw(paths,320)}


def points(mask):
    # Express all mask cell centres in common 1920 x 1080 coordinates.
    return (np.argwhere(mask)[:,::-1]+.5)*(1920/mask.shape[1])


def measure(mask,ref,reference_tree):
    p=points(mask)
    height,width=mask.shape
    cells=np.zeros_like(mask)
    cells[(ref[:,1]*height/1080).astype(int),(ref[:,0]*width/1920).astype(int)]=True
    cells_hit=int((cells&mask).sum())
    stats=dict(active_cells=len(p),components=label(mask,structure=np.ones((3,3),int))[1],
               empty_prediction=int(len(p)==0),occupied_cell_recall=cells_hit/int(cells.sum()),
               occupied_cell_precision=cells_hit/max(1,len(p)))
    if len(p):
        to_ref=reference_tree.query(p)[0]
        to_mask=cKDTree(p).query(ref)[0]
    else:
        to_ref=to_mask=np.array([np.hypot(*HD)])
    stats.update(chamfer_hd_px=float((to_ref.mean()+to_mask.mean())*.5),
                 gap95_hd_px=float(np.quantile(to_mask,.95)))
    for radius in (12,24):
        prec=float(np.mean(to_ref<=radius))
        rec=float(np.mean(to_mask<=radius))
        stats.update({f'precision_{radius}':prec,f'coverage_{radius}':rec,
                      f'f1_{radius}':2*prec*rec/max(prec+rec,1e-12)})
    return stats


def font(size):
    for family in ('segoeui.ttf','DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(family,size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def gallery(samples,out):
    canvas=Image.new('RGB',(2020,1100),'#F2F6FB')
    d=ImageDraw.Draw(canvas)
    def text(x,y,msg,size=22):
        d.text((x,y),msg,fill='#123451',font=font(size))
    text(28,15,'V19A   /   Fourier target rendering   /   validation frames',35)
    text(28,70,'Same field of view. Rows show the 10th, 50th and 90th percentiles of legacy 12 px coverage.',23)
    for col,title in enumerate(('Legacy 80 x 45','Direct 80 x 45','Direct 160 x 90','Direct 320 x 180')):
        text(28+col*498,120,title,25)
    for i,(pct,row,masks) in enumerate(samples):
        top=167+i*309
        text(28,top,f"P{pct}   |   {Path(row.episode).name}   |   frame index {row.frame_idx}   |   legacy coverage {row.coverage_12:.1%}",20)
        for j,key in enumerate(METHODS):
            im=masks[key].resize((480,270),Image.Resampling.NEAREST)
            tile=Image.new('RGB',im.size,'#112940')
            tile.paste('#88E8CF',mask=im)
            canvas.paste(tile,(28+j*498,top+31))
    canvas.save(out/'rendering_examples.png')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=Path(DEFAULT),help='V16 run folder')
    ap.add_argument('--cache',type=Path,help='Alternative dataset_cache/v16 root')
    args=ap.parse_args()
    if not (args.run/'config.json').exists():
        ap.error('Run from Dreams-Within-Dreams or supply --run pointing to your 480 V16 run.')
    cfg=json.loads((args.run/'config.json').read_text())
    meta_bytes=(Path(cfg['v14'])/'run_metadata.json').read_bytes()
    meta=json.loads(meta_bytes)
    control=(Path(cfg['v15_run'])/'control.pt').read_bytes()
    if hashlib.sha256(control).hexdigest()!=cfg['control_sha256']:
        raise ValueError('V15 control changed since V16')
    key=hashlib.sha256(control+meta_bytes+b'v16a').hexdigest()[:16]
    cache=(args.cache or Path(cfg['cache']))/key
    split=pd.read_csv(args.run/'episode_split.csv')
    val=split.loc[split.split=='validation']
    if (split.telemetry_sha256.duplicated().any() or split.episode.duplicated().any()
            or len(val)!=meta['validation_episodes']):
        raise ValueError('Unexpected V16 manifest')
    readers=dict(V.discover([Path(x) for x in meta['training_roots']]))
    out=Path('v19a_raster_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('V19A | no training | output',out.resolve(),flush=True)
    rows,counts,stored=[],[],{}
    for i,r in enumerate(val.itertuples(index=False),1):
        name=r.episode
        print(f'Validation {i}/{len(val)} | {Path(name).name}',flush=True)
        read=readers[name]
        d=session(name,read,r.telemetry_sha256)
        path=cache/r.telemetry_sha256/'data.npz'
        if not path.exists():
            raise FileNotFoundError('Missing V16 cache: '+str(path))
        with np.load(path,allow_pickle=False) as z:
            masks=z['masks']
            future=z['future']
        if len(d)!=len(masks) or masks.shape[1:]!=(45,80):
            raise ValueError('Unexpected frame count or geometry for '+name)
        ids=np.unique(future)
        images=d.image.astype(str).tolist()
        paths=curves_for(read,{images[j] for j in ids})
        empty=0
        for j in ids:
            curves=paths.get(images[j],[])
            ref=points(np.asarray(draw(curves,1920))>0)
            variants=render(curves)
            legacy=np.asarray(variants['legacy80'])>0
            if not np.array_equal(legacy,masks[j]>127):
                raise ValueError(f'Legacy mask mismatch in {name}, index {j}. Check the Fourier source and cache.')
            if not len(ref):
                empty+=1
                continue
            stored[(name,int(j))]=curves
            tree=cKDTree(ref)
            for method,image in variants.items():
                mask=np.asarray(image)>0
                rows.append(dict(episode=name,frame_idx=int(j),image=images[j],method=method,
                                 **measure(mask,ref,tree)))
        if empty==len(ids):
            raise ValueError('No nonempty Fourier targets for '+name)
        counts.append(dict(episode=name,windows=len(future),unique_target_frames=len(ids),
                           empty_reference_frames=empty,scored_frames=len(ids)-empty))
    audit=pd.DataFrame(counts)
    if audit.windows.sum()!=meta['validation_windows']:
        raise ValueError('Validation window count changed')
    df=pd.DataFrame(rows)
    per=df.drop(columns=['frame_idx','image']).groupby(['episode','method'],as_index=False).mean(numeric_only=True)
    summary=per.groupby('method').mean(numeric_only=True).loc[list(METHODS)]
    paired=[]
    for a,b in [('legacy80','direct80'),('direct80','direct160'),('direct160','direct320')]:
        for metric in ['coverage_12','chamfer_hd_px','gap95_hd_px','components']:
            t=per.pivot(index='episode',columns='method',values=metric)
            delta=t[b]-t[a]
            paired.append(dict(before=a,after=b,metric=metric,mean_change=delta.mean(),
                               increased=int((delta>1e-9).sum()),decreased=int((delta< -1e-9).sum())))
    audit.to_csv(out/'coverage.csv',index=False)
    df.to_csv(out/'frames.csv',index=False)
    per.to_csv(out/'episodes.csv',index=False)
    summary.to_csv(out/'summary.csv')
    pd.DataFrame(paired).to_csv(out/'paired_changes.csv',index=False)
    print('Legacy masks reproduced | validation windows',audit.windows.sum(),
          '| unique frames',audit.unique_target_frames.sum(),'| empty references',audit.empty_reference_frames.sum())
    print(summary[['coverage_12','coverage_24','chamfer_hd_px','gap95_hd_px','components',
                   'occupied_cell_recall','empty_prediction']].round(4).to_string())
    print('Paired changes (after minus before)')
    print(pd.DataFrame(paired).round(4).to_string(index=False))
    (out/'readme.txt').write_text("""Target audit only. This is not forecast accuracy or an independent new test.
Reference: one-pixel lines drawn at 1920 x 1080 from the same reconstructed
256-point Fourier paths. It cannot measure errors in the original annotations
or in Fourier reconstruction. The legacy renderer draws at 160 x 90 and then
uses nearest-neighbour resize. Direct renderers draw a one-cell line at each size.
Every cached legacy target must match exactly. Repeated target frames count once
per episode. Empty references are counted and excluded. Episode means have equal weight.
coverage_12/24: fraction of reference line pixels within 12/24 HD pixels of
an active cell centre. Precision is the reverse direction. F1 uses nearest
distances, not one-to-one matching. Chamfer is the average of the two directional
mean distances in HD pixels. gap95 is the 95th percentile reference-to-render
distance per frame. Empty predictions get the HD diagonal penalty.
Occupied cell recall: fraction of cells touched by the HD reference selected by
the renderer. Compare primarily within a resolution. Components use 8-connectivity.
Multiple components may be real disconnected curves. Finer grids naturally reduce
quantization error. No model improvement can be inferred from this audit alone.
""",encoding='utf-8')
    ranked=df[df.method=='legacy80'].sort_values('coverage_12',kind='stable')
    samples=[]
    for pct in (10,50,90):
        row=ranked.iloc[round((len(ranked)-1)*pct/100)]
        samples.append((pct,row,render(stored[(row.episode,int(row.frame_idx))])))
    gallery(samples,out)
    print('Saved tables and rendering_examples.png:',out.resolve())


if __name__=='__main__':
    main()
