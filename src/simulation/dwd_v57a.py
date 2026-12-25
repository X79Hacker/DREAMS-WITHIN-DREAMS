"""V57A — frozen, byte-budgeted historical geometry memory.
Development only. Requires dwd_v56a.py, dwd_v54a.py, dwd_v52.py,
dwd_v51_fix.py and their existing dependencies. Native 120x120 BEV, 5 cm/cell.

All codecs save actual byte strings, including their headers. Current
observation and action conditioning are identical; only historical spatial
evidence is compressed. No training, test access, or checkpoint modification.
This is a per-query spatial snapshot benchmark, not an online archive or
end-to-end storage/latency benchmark. FFT/DCT operate on BEV fields, not
ordered vector contours. Frozen networks can be sensitive to codec shift.
"""
import argparse
import hashlib
import json
import math
import struct
import time
from datetime import datetime
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy import fft
from scipy.ndimage import distance_transform_edt as edt

N=120; TILE=15; PIX=N*N
# Stable wire format: codec id, occupancy count, codec parameter.
HEADER=struct.Struct('<BHH')
CODECS={'sparse':1,'raster':2,'fft':3,'dct':4,'patch_dct':5,'raw_sparse':6}
DT=np.dtype([('index','<u2'),('hits','u1'),('age','u1')])
PATCH_DT=np.dtype([('tile','u1'),('mode','u1'),('coeff','<f2',(3,))])
BUDGETS=(256,1024,4096,16384)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def distance(mask):
    return edt(~mask) if mask.any() else np.full(mask.shape,170.)

def separate(x):
    if x.shape!=(5,N,N) or not np.isfinite(x).all():
        raise ValueError('Invalid BEV features')
    current=x[0]>0
    hits=np.rint(x[2]*6).astype(np.int16)
    if np.any((hits>0)!=(x[1]>0)) or np.any(current&(hits<1)) or hits.min()<0 or hits.max()>6:
        raise ValueError('Inconsistent V56A evidence')
    # Recover *capped* past hits exactly from capped aggregate hits.
    # Current cells have age=1 regardless of past age.
    past=(hits-current).astype(np.uint8)
    age=np.where(past>0,x[3],0).astype(np.float32)
    if age.min()<0 or age.max()>1.00001: raise ValueError('Invalid age')
    return current,past,age

def join(current,past,age):
    hits=np.minimum(past.astype(np.int16)+current,6)
    occupancy=hits>0
    freshness=np.where(current,1,np.where(past>0,age,0))
    return np.stack([current,occupancy,hits/6,freshness,
                     np.exp(-distance(occupancy)/3)]).astype(np.float32)

def fields(past,age):
    return np.stack([past>0,past/6,age]).astype(np.float32)

def make_header(codec,n,k):
    return HEADER.pack(CODECS[codec],n,k)

@lru_cache(None)
def morton():
    y,x=np.indices((N,N)); key=np.zeros((N,N),np.int32)
    for bit in range(7):
        key|=((x>>bit)&1)<<(2*bit)
        key|=((y>>bit)&1)<<(2*bit+1)
    return key.ravel()

@lru_cache(None)
def zig(size):
    return np.array(sorted(range(size*size),key=lambda i:(i//size+i%size,i//size,i%size)),dtype=np.int32)

@lru_cache(None)
def fft_modes(radius):
    # One member of every conjugate pair in an odd low-frequency square.
    # DC real; each other bin carries real and imaginary parts.
    return [(i,j) for i in range(-radius,radius+1) for j in range(-radius,radius+1)
            if i>0 or (i==0 and j>=0)]

@lru_cache(None)
def grid_map(side):
    v=np.arange(N)*side//N
    idx=(v[:,None]*side+v[None,:]).ravel()
    count=np.bincount(idx,minlength=side*side)
    return idx,count

def encode(past,age,codec,budget=None,prepared=None):
    n=int(np.count_nonzero(past))
    if codec!='raw_sparse' and (budget is None or budget<HEADER.size+4):
        raise ValueError('Budget too small')
    cap=budget-HEADER.size if budget is not None else 999999
    if codec in ('sparse','raw_sparse'):
        ids=np.flatnonzero(past)
        if codec=='sparse':
            k=min(n,cap//DT.itemsize)
            # Spatially distributed Morton-order sampling; no target access.
            ids=ids[np.argsort(morton()[ids],kind='stable')]
            if k<n: ids=ids[np.floor((np.arange(k)+.5)*n/k).astype(int)] if k else ids[:0]
        ids=np.sort(ids)
        rec=np.empty(len(ids),dtype=DT); rec['index']=ids
        rec['hits']=past.ravel()[ids]; rec['age']=np.rint(age.ravel()[ids]*255).astype('u1')
        payload=make_header(codec,n,len(ids))+rec.tobytes()
    elif codec=='raster':
        side=min(N,math.isqrt(cap//3)); idx,cnt=grid_map(side)
        f=fields(past,age).reshape(3,-1)
        # Occupancy fraction, and mean hits/freshness conditional on support.
        occ=np.bincount(idx,weights=f[0],minlength=side*side)
        sums=np.stack([occ/cnt]+[np.bincount(idx,weights=f[j],minlength=side*side)/np.maximum(occ,1) for j in (1,2)])
        quant=np.rint(np.clip(sums,0,1)*255).astype('u1')
        payload=make_header(codec,n,side)+quant.tobytes()
    elif codec=='dct':
        k=min(PIX,cap//6)
        coeff=(prepared['dct'] if prepared is not None else fft.dctn(fields(past,age),axes=(-2,-1),norm='ortho')).reshape(3,-1)
        payload=make_header(codec,n,k)+coeff[:,zig(N)[:k]].astype('<f2').tobytes()
    elif codec=='fft':
        # 3 fields * 2 float16 components * number of unique modes.
        radius=max(r for r in range(N//2) if 12*((2*r+1)**2+1)//2<=cap)
        coeff=prepared['fft'] if prepared is not None else fft.fft2(fields(past,age),axes=(-2,-1),norm='ortho')
        ij=fft_modes(radius)
        z=coeff[:,[i%N for i,j in ij],[j%N for i,j in ij]]
        payload=make_header(codec,n,radius)+np.stack([z.real,z.imag],axis=-1).astype('<f2').tobytes()
    elif codec=='patch_dct':
        # Geometry-adaptive local frequency allocation. Each retained record
        # contains its tile and mode indices; these bytes count against budget.
        z=prepared['patch'] if prepared is not None else patch_transform(past,age)
        # Equal orthonormal energy units; emphasize occupancy over auxiliary
        # hit/age fields. Rank by observed input energy, never target error.
        energy=np.sum(z*z*np.array([1.,.25,.25],np.float32),axis=-1).ravel()
        ids=np.argsort(-energy,kind='stable')[:min(cap//PATCH_DT.itemsize,len(energy))]
        ids=ids[energy[ids]>1e-12]
        rec=np.empty(len(ids),dtype=PATCH_DT)
        rec['tile']=ids//(TILE*TILE); rec['mode']=ids%(TILE*TILE)
        rec['coeff']=z.reshape(-1,3)[ids].astype('<f2')
        payload=make_header(codec,n,len(ids))+rec.tobytes()
    else: raise ValueError(codec)
    if budget is not None and len(payload)>budget: raise AssertionError('Budget violation')
    return payload

def patch_transform(past,age):
    z=fields(past,age).reshape(3,N//TILE,TILE,N//TILE,TILE).transpose(1,3,0,2,4)
    z=fft.dctn(z,axes=(-2,-1),norm='ortho')
    return z.reshape((N//TILE)**2,3,TILE*TILE).transpose(0,2,1)

def transforms(past,age):
    f=fields(past,age)
    return {'fft':fft.fft2(f,axes=(-2,-1),norm='ortho'),
            'dct':fft.dctn(f,axes=(-2,-1),norm='ortho'),
            'patch':patch_transform(past,age)}

def field_decode(f,n):
    # Known support cardinality comes from the encoded observation header.
    # Select strongest reconstructed occupancy up to n; do not manufacture
    # support in identically zero/negative regions.
    f=np.nan_to_num(f,nan=0.,posinf=0.,neginf=0.)
    v=f[0].ravel(); ids=np.argsort(-v,kind='stable')[:n]
    ids=ids[v[ids]>1e-5]
    hits=np.zeros(PIX,dtype=np.uint8); age=np.zeros(PIX,dtype=np.float32)
    hits[ids]=np.clip(np.rint(f[1].ravel()[ids]*6),1,6).astype('u1')
    age[ids]=np.clip(f[2].ravel()[ids],0,1)
    return hits.reshape(N,N),age.reshape(N,N)

def decode(payload):
    code,n,k=HEADER.unpack_from(payload)
    if n>PIX: raise ValueError('Invalid support cardinality')
    arr=payload[HEADER.size:]
    if code in (CODECS['sparse'],CODECS['raw_sparse']):
        r=np.frombuffer(arr,dtype=DT)
        if len(r)!=k: raise ValueError('Bad sparse payload')
        hits=np.zeros(PIX,dtype='u1'); age=np.zeros(PIX,dtype='f')
        hits[r['index']]=r['hits']; age[r['index']]=r['age']/255
        return hits.reshape(N,N),age.reshape(N,N)
    if code==CODECS['raster']:
        v=np.frombuffer(arr,dtype='u1').reshape(3,k*k)/255
        idx,_=grid_map(k)
        f=v[:,idx].reshape(3,N,N)
    elif code==CODECS['dct']:
        z=np.zeros((3,PIX),dtype='f')
        z[:,zig(N)[:k]]=np.frombuffer(arr,dtype='<f2').astype('f').reshape(3,k)
        f=fft.idctn(z.reshape(3,N,N),axes=(-2,-1),norm='ortho')
    elif code==CODECS['fft']:
        ij=fft_modes(k)
        vals=np.frombuffer(arr,dtype='<f2').astype('f').reshape(3,len(ij),2)
        z=np.zeros((3,N,N),dtype=np.complex64)
        for q,(i,j) in enumerate(ij):
            val=vals[:,q,0]+1j*vals[:,q,1]
            z[:,i%N,j%N]=val
            z[:,(-i)%N,(-j)%N]=np.conj(val)
        f=fft.ifft2(z,axes=(-2,-1),norm='ortho').real
    elif code==CODECS['patch_dct']:
        r=np.frombuffer(arr,dtype=PATCH_DT)
        if len(r)!=k: raise ValueError('Bad patch payload')
        z=np.zeros(((N//TILE)**2,TILE*TILE,3),dtype='f')
        z[r['tile'],r['mode']]=r['coeff']
        z=z.transpose(0,2,1).reshape(N//TILE,N//TILE,3,TILE,TILE)
        f=fft.idctn(z,axes=(-2,-1),norm='ortho').transpose(2,0,3,1,4).reshape(3,N,N)
    else: raise ValueError('Unknown codec')
    return field_decode(f,n)

def reconstruct(x,codec,budget,prepared=None):
    current,past,age=separate(x)
    t0=time.perf_counter()
    packet=encode(past,age,codec,budget,prepared)
    enc_ms=(time.perf_counter()-t0)*1000
    t0=time.perf_counter()
    newpast,newage=decode(packet)
    q=join(current,newpast,newage)
    dec_ms=(time.perf_counter()-t0)*1000
    if not np.array_equal(q[0],x[0]): raise AssertionError('Current observation changed')
    p=newpast>0; t=past>0; hit=(p&t).sum()
    stats=dict(archive_bytes=len(packet),encode_ms=enc_ms,decode_ms=dec_ms,
               past_cells=int(t.sum()),decoded_cells=int(p.sum()),
               memory_dice=2*hit/max(1,p.sum()+t.sum()) if t.any() or p.any() else 1.,
               past_recall=hit/max(1,t.sum()) if t.any() else float(not p.any()),
               hit_mae=float(np.abs(newpast.astype('f')-past).mean()),
               age_mae=float(np.abs(newage-age).mean()))
    return q,stats

def self_test():
    rng=np.random.default_rng(57)
    for kind in ('empty','line','junction','noisy','dense'):
        p=np.zeros((N,N),dtype='u1')
        if kind!='empty':
            p[20:110,48]=2;p[20:110,70]=3
        if kind in ('junction','noisy','dense'): p[46,10:112]=1
        if kind in ('noisy','dense'):
            ids=rng.choice(PIX,500 if kind=='noisy' else PIX,replace=False)
            p.ravel()[ids]=rng.integers(1,7,len(ids))
        current=np.zeros_like(p,dtype=bool);current[90:110,48]=1
        age=(rng.random(p.shape)*(p>0)).astype('f')
        x=join(current,p,age);c,h,a=separate(x)
        assert np.max(np.abs(join(c,h,a)-x))<1e-6
        raw,st=reconstruct(x,'raw_sparse',None)
        assert np.array_equal(raw[:3],x[:3]) and np.max(abs(raw[3]-x[3]))<=1/510+1e-6
        for codec in CODECS:
            if codec=='raw_sparse':continue
            for budget in BUDGETS:
                q,s=reconstruct(x,codec,budget)
                assert np.isfinite(q).all() and s['archive_bytes']<=budget
                assert np.array_equal(q[0],x[0]) and np.all(q[1]>=q[0])
                assert s['decoded_cells']<=s['past_cells']
    print('Codec self-test passed: 5 synthetic scenes, all budgets, exact current preservation, raw hit roundtrip.')
    # Orthogonal transform layout audit (not just dimensions).
    p=np.zeros((N,N),'u1');p[17,83]=4;p[93,29]=6
    age=p.astype('f')/6
    z=patch_transform(p,age)
    f=fft.idctn(z.transpose(0,2,1).reshape(8,8,3,15,15),axes=(-2,-1),norm='ortho').transpose(2,0,3,1,4).reshape(3,N,N)
    assert np.max(abs(f-fields(p,age)))<1e-5
    print('Patch transform inverse layout passed.')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,help='Original complete V56A v52 run')
    ap.add_argument('--budgets',nargs='+',type=int,default=list(BUDGETS))
    ap.add_argument('--seeds',nargs='+',type=int,default=None)
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--cpu',action='store_true')
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    if args.self_test: self_test();return
    if args.run is None:ap.error('--run required')
    if min(args.budgets)<256 or max(args.budgets)>65536 or len(set(args.budgets))!=len(args.budgets) or args.batch_size<1:ap.error('Unique budgets 256..65536 and positive batch size required')
    import pandas as pd
    import torch
    import dwd_v56a as b
    run=args.run.resolve(); config=json.loads((run/'args.json').read_text())
    if config.get('arch')!='v52' or config.get('smoke'):raise ValueError('Requires complete V56A --arch v52 run; v54 age-band memory is not compressed here')
    df=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    parent=pd.read_csv(run.parent/'split.csv',dtype=str,keep_default_na=False)
    cols=['sha256','role','group','family','path','status']
    if (set(df.role)!={'train','val'} or set(df.status)!={'native_candidate'} or df.sha256.duplicated().any() or
        df.groupby('group').role.nunique().max()>1 or
        not df[cols].sort_values('sha256').reset_index(drop=True).equals(parent[cols].sort_values('sha256').reset_index(drop=True))):
        raise ValueError('Development split mismatch; refusing to proceed')
    val=df[df.role=='val']
    if set(val.family)!={'x'}:raise ValueError('Expected original X-only development split, not held-out families')
    seeds=config['seeds'] if args.seeds is None else args.seeds
    if args.smoke:seeds=seeds[:1]
    if not seeds or len(set(seeds))!=len(seeds) or not set(seeds)<=set(config['seeds']):raise ValueError('Invalid seed selection')
    refs={s:pd.read_csv(run/f'seed_{s}'/'windows.csv') for s in seeds}
    source={s:run/f'seed_{s}'/'matched.pt' for s in seeds}
    protected=[run/'args.json',run/'split.csv',run.parent/'split.csv',run.parent.parent/'motion.npy']+list(source.values())+[run/f'seed_{s}'/'windows.csv' for s in seeds]
    hashes={str(p):sha(p) for p in protected}
    expected={}
    for s,ref in refs.items():
        ref=ref[(ref.task=='perimeter')&(ref.region=='full')&ref.method.isin(['history','current'])]
        ref=ref.set_index(['episode','anchor','target','horizon','method'])
        if not ref.index.is_unique:raise ValueError('Duplicate saved forecast keys')
        refs[s]=ref
        exp=set(ref.xs('history',level='method').index)
        if exp!=set(ref.xs('current',level='method').index) or {k[0] for k in exp}!=set(val.sha256):raise ValueError('Saved validation keys mismatch')
        expected[s]=exp
    if any(e!=expected[seeds[0]] for e in expected.values()):raise ValueError('Seed window mismatch')
    device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    if device=='cpu':torch.set_num_threads(min(torch.get_num_threads(),4))
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    out=run/('v57a_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    (out/'args.json').write_text(json.dumps({**vars(args),'seeds':seeds,'source_sha256':hashes},default=str,indent=2))
    val.to_csv(out/'development_split.csv',index=False)
    print('Device',device,'Output',out,'Seeds',seeds,flush=True)
    nets={}
    for s in seeds:
        nets[s]=b.models(s,'v52',device)
        state=torch.load(source[s],map_location='cpu',weights_only=True)
        for k,m in nets[s].items():m.load_state_dict(state[k]);m.eval()
    cal=np.load(run.parent.parent/'motion.npy',allow_pickle=False)
    variants=[('raw_sparse',None)]+[(k,v) for v in sorted(args.budgets) for k in CODECS if k!='raw_sparse']
    if args.smoke:variants=[(k,v) for k,v in variants if v in (None,1024 if 1024 in args.budgets else min(args.budgets))]
    compression=[];scores=[];seen=set();gallery=[];drift=0.;raw_count_drift=0
    for e,r in enumerate(val.itertuples(index=False)):
        print('Development',e+1,'/',len(val),r.episode,flush=True)
        data=b.cache_current(b.a.read(r,cal))
        if not data:raise ValueError('No observations '+r.path)
        if args.smoke:data=data[:min(10,len(data))]
        if e==0:b.audit_current(data[:2],device)
        for start in range(0,len(data),args.batch_size):
            batch=data[start:start+args.batch_size]
            x,xc,u,y,h,hc=b.batch_inputs(batch,device)
            valid=np.stack([r[2][2]>0 for r in batch])
            masks=b.region_masks(x,valid)   # Fixed, original uncompressed support.
            keys=[r[4] for r in batch]
            for key in keys:
                if key in seen or key not in expected[seeds[0]]:raise ValueError('Unexpected window '+str(key))
                seen.add(key)
            names=['full','current']+[k if v is None else f'{k}_{v}B' for k,v in variants]
            gallery_preds={}
            for name,variant in zip(names,[None,None]+variants):
                if name=='full':inputs=x
                elif name=='current':inputs=xc
                else:
                    codec,budget=variant
                    decoded=[]
                    for i,row in enumerate(batch):
                        q,st=reconstruct(row[0],codec,budget);decoded.append(q)
                        sig,anchor,target,horizon=row[4]
                        compression.append(dict(episode=sig,anchor=anchor,target=target,horizon=horizon,method=name,budget=budget,**st))
                    inputs=torch.from_numpy(np.stack(decoded)).to(device)
                with torch.inference_mode():
                    for seed in seeds:
                        mode='current' if name=='current' else 'history'
                        z=nets[seed][mode](inputs,u).cpu().numpy()
                        if not np.isfinite(z).all():raise ValueError('Nonfinite forecast')
                        for i,(sig,anchor,target,horizon) in enumerate(keys):
                            t=batch[i][2][0]>0; road=batch[i][2][1]>0
                            p=z[i,0]>=0
                            meta=dict(seed=seed,episode=sig,anchor=anchor,target=target,horizon=horizon,method=name)
                            for region,m in masks.items():
                                ct=b.counts(p,t,m[i])
                                scores.append(dict(**meta,task='perimeter',region=region,**ct))
                                if region=='full' and name in ('full','current'):
                                    old=refs[seed].loc[(sig,anchor,target,horizon,mode)]
                                    raw_count_drift=max(raw_count_drift,abs(int(old.tp)-ct['tp']),abs(int(old.pred)-ct['pred']))
                                    if np.isfinite(ct['v55_window_dice']) and np.isfinite(old.v55_window_dice):
                                        drift=max(drift,abs(ct['v55_window_dice']-old.v55_window_dice))
                            scores.append(dict(**meta,task='road',region='full',**b.counts(z[i,1]>=0,road,valid[i])))
                            if seed==seeds[0] and horizon==2 and name in ('full','current','sparse_1024B','patch_dct_1024B','dct_1024B','fft_1024B'):
                                if not gallery or gallery[-1][0]!=sig:gallery_preds.setdefault(i,{})[name]=p.copy()
            for i,preds in gallery_preds.items():
                sig,anchor,target,horizon=keys[i]
                if gallery and gallery[-1][0]==sig:break
                panels=[(k,preds[k]) for k in ('current','full','sparse_1024B','patch_dct_1024B') if k in preds]
                t=batch[i][2][0]>0
                panels.append(('Actual future',t))
                f=b.w.picture(out,len(gallery),f'{sig[:10]} frame {anchor} +2s',panels,t,valid[i])
                gallery.append((sig,f))
        if args.smoke:break
    if not seen or (not args.smoke and seen!=expected[seeds[0]]):raise ValueError('Incomplete validation coverage')
    if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Source file changed during run')
    report(pd, b, scores,compression,out,seeds,drift,raw_count_drift,len(seen),args)
    if gallery:
        (out/'index.html').write_text('<!doctype html><meta charset=utf-8><title>V57A</title><style>body{font:16px system-ui;max-width:1280px;margin:auto}img{width:100%}</style><h1>V57A: fixed 1 KiB memory comparison</h1><p>Green hit, orange extra, blue miss. First 2s forecast per episode. Development only.</p>'+''.join(f'<img src="{f}">' for _,f in gallery),encoding='utf-8')
    print('Saved',out,flush=True)

def report(pd,b,scores,compression,out,seeds,drift,raw_drift,n,args):
    win=pd.DataFrame(scores);win.to_csv(out/'windows.csv',index=False)
    comp=pd.DataFrame(compression);comp.to_csv(out/'compression_windows.csv',index=False)
    ep=b.summarize(win);ep.to_csv(out/'seed_episodes.csv',index=False)
    avg=ep.groupby(['episode','horizon','task','region','method'])[b.METRICS+b.SUMS].mean().reset_index()
    avg.to_csv(out/'episodes.csv',index=False)
    summary=avg.groupby(['horizon','task','region','method'])[b.METRICS].mean()
    summary.to_csv(out/'summary.csv')
    ccols=['archive_bytes','encode_ms','decode_ms','past_cells','decoded_cells','memory_dice','past_recall','hit_mae','age_mae']
    cs=comp.groupby(['episode','horizon','method'])[ccols].mean().groupby(['horizon','method']).mean()
    cs['max_bytes']=comp.groupby(['horizon','method']).archive_bytes.max()
    raw=cs.xs('raw_sparse',level='method').archive_bytes
    cs['saving_vs_raw_pct']=100*(1-cs.archive_bytes/cs.index.get_level_values('horizon').map(raw))
    cs.to_csv(out/'compression_summary.csv')
    rng=np.random.default_rng(5701);rows=[]
    for (h,task,region),g in avg.groupby(['horizon','task','region']):
        for metric in ('dice','f1_10cm','precision','recall'):
            p=g.pivot(index='episode',columns='method',values=metric)
            for method in p.columns:
                if method in ('current','full'):continue
                same_budget='sparse_'+method.rsplit('_',1)[-1]
                references=['full','current']
                if same_budget in p.columns and same_budget!=method:references.append(same_budget)
                for ref in references:
                    d=(p[method]-p[ref]).dropna().to_numpy()*100
                    if len(d):
                        ci=np.percentile(d[rng.integers(0,len(d),(5000,len(d)))].mean(1),[2.5,97.5])
                        rows.append(dict(horizon=h,task=task,region=region,metric=metric,method=method,reference=ref,episodes=len(d),wins=int((d>0).sum()),gain_pp=d.mean(),low_pp=ci[0],high_pp=ci[1]))
    pd.DataFrame(rows).to_csv(out/'paired.csv',index=False)
    primary=summary.xs((2.,'perimeter','historical_only'),level=('horizon','task','region')) if (2.,'perimeter','historical_only') in summary.index.droplevel('method') else pd.DataFrame()
    if len(primary):
        p=primary.join(cs.xs(2.,level='horizon')[['archive_bytes','max_bytes','memory_dice','saving_vs_raw_pct']])
        base=p.loc['current','dice'];full=p.loc['full','dice']
        p['retention_pct']=100*(p.dice-base)/(full-base) if full>base else np.nan
        p.to_csv(out/'primary_2s.csv')
        print('2s historical-only — fixed original support, equal episode means, seed-averaged')
        print(p[['dice','f1_10cm','precision','recall','archive_bytes','max_bytes','memory_dice','retention_pct']].round(4).to_string())
        if 'patch_dct_1024B' in p.index and 'sparse_1024B' in p.index:
            g=avg[(avg.horizon==2)&(avg.task=='perimeter')&(avg.region=='historical_only')].pivot(index='episode',columns='method',values='dice')
            d=(g.patch_dct_1024B-g.sparse_1024B).dropna().to_numpy()*100
            if len(d):
                ci=np.percentile(d[rng.integers(0,len(d),(5000,len(d)))].mean(1),[2.5,97.5])
                print('Predeclared exploratory contrast: patch_dct vs sparse, 1024 B, 2s historical-only:',round(d.mean(),4),'pp', 'interval',ci,'wins',int((d>0).sum()),'/',len(d))
                pd.DataFrame([dict(gain_pp=d.mean(),low_pp=ci[0],high_pp=ci[1],wins=int((d>0).sum()),episodes=len(d))]).to_csv(out/'primary_contrast.csv',index=False)
    print('Replay',n,'windows; maximum saved full/current Dice drift',drift,'cell-count drift',raw_drift)
    if drift>1e-5 or raw_drift: print('WARNING: historical replay differs; compare same-run references and audit before reporting.')
    print('Frozen checkpoint and development split integrity passed. No held-out access.')
    print('Snapshot bytes only; encode includes forward transforms; decode includes feature reconstruction. Timing not end-to-end.')

if __name__=='__main__':main()
