"""V75D. Lossless repacking of V59B with optional 1.25 cm detail.
Run next to dwd_v75c.py, dwd_v59b.py, dwd_v59a.py and dwd_v58b.py.
All persistent state is serialized. Reference point sets are for scoring only.
No checkpoints, future poses, labels for future frames or neural training.
"""
import argparse, hashlib, json, struct, zlib
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import dwd_v75c as old
import dwd_v59b as c
import dwd_v58b as p

LIMIT = 1024
DEFAULT = (Path('v51fix_paired_20261217_165636_126531') /
           'v52_20261217_184848_958087' / 'v56a_v52_20261217_202624_872099' /
           'v60b_20261217_224130_099634')
HEADER = struct.Struct('<4sHH')  # format, compressed bytes, count of 5-bit codes
MAGIC = b'D75Z'

def ordered(cells):
    # Rotate across physical tiles so a prefix spreads detail across the map.
    tiles = {}
    for k in sorted(cells, key=lambda k:(-cells[k][1], -cells[k][0], k)):
        tiles.setdefault((k[0]//10,k[1]//10), []).append(k)
    return [v[i] for i in range(max(map(len,tiles.values()),default=0))
            for v in tiles.values() if i<len(v)]

def pack(base, detail=None):
    if len(base)>LIMIT: raise ValueError('Oversized base')
    # The raw V59B packet is always a legal fallback. No header tax on fallback.
    z = zlib.compress(base[len(c.MAGIC):], 6)
    if not base.startswith(c.MAGIC) or HEADER.size+len(z)>=len(base):
        return base
    n = bits = 0
    if detail:
        keys = ordered(c.decode(base)[1])
        cap = (LIMIT-HEADER.size-len(z))*8//5
        for i,k in enumerate(keys[:cap]):
            value = detail.get(k,16)  # unknown, e.g. after previous eviction
            if not 0<=value<=16: raise ValueError('Bad subcell')
            bits |= int(value)<<(5*i)
            if value!=16: n=i+1
    bits &= (1<<(5*n))-1
    return HEADER.pack(MAGIC,len(z),n)+z+bits.to_bytes((5*n+7)//8,'little')

def unpack(packet):
    if len(packet)>LIMIT: raise ValueError('Oversized packet')
    if not packet.startswith(MAGIC):
        if packet!=p.empty() and not packet.startswith(c.MAGIC): raise ValueError('Magic')
        c.decode(packet)
        return packet,{}
    if len(packet)<HEADER.size: raise ValueError('Header')
    _,size,n=HEADER.unpack_from(packet)
    end=HEADER.size+size
    if len(packet)!=end+(5*n+7)//8: raise ValueError('Packet length')
    d=zlib.decompressobj()
    base=c.MAGIC+d.decompress(packet[HEADER.size:end],LIMIT)
    if not d.eof or d.unused_data or len(base)>LIMIT: raise ValueError('Invalid stream')
    cells=c.decode(base)[1]
    if n>len(cells): raise ValueError('Detail count')
    bits=int.from_bytes(packet[end:],'little')
    detail={}
    for k in ordered(cells)[:n]:
        v=bits&31
        if v>16: raise ValueError('Invalid detail')
        if v<16: detail[k]=v
        bits>>=5
    if bits: raise ValueError('Padding')
    return base,detail

def grid(q,scale):
    return np.floor(np.column_stack((q.real,q.imag))*scale).astype(np.int64)

def update(packet,q,t,refine=False):
    base,detail=unpack(packet)
    q=np.asarray(q,complex).reshape(-1)
    base=c.update(base,q,t,LIMIT,'fourier_residual')
    if not refine: return pack(base)
    # Select a measured subcell closest to this frame's sample centroid.
    groups={}
    for x,y in grid(q,80):
        groups.setdefault((x//4,y//4),[]).append((int(x%4),int(y%4)))
    for k,pts in groups.items():
        mx,my=np.mean(pts,axis=0)
        x,y=min(set(pts),key=lambda a:((a[0]-mx)**2+(a[1]-my)**2,a))
        detail[k]=4*x+y
    return pack(base,detail)

def retrieve(packet,current,t,center,heading):
    """Drop-in baseline features, using only the exact coarse layer."""
    return p.retrieve(c.expand(unpack(packet)[0]),current,t,center,heading)

def points(packet,arm):
    if arm.startswith('physical'):
        _,cells,_=old.decode75(packet)
    elif arm.startswith('v75d'):
        base,detail=unpack(packet)
        cells=c.decode(base)[1]
        return np.array([(4*x+(v//4+.5 if v<16 else 2),4*y+(v%4+.5 if v<16 else 2))
                         for (x,y) in cells for v in [detail.get((x,y),16)]],float).reshape(-1,2)/80
    else: cells=c.decode(packet)[1]
    return (np.array(list(cells),float).reshape(-1,2)+.5)/(20*old.ARMS[arm])

def self_test():
    rng=np.random.default_rng(75)
    raw=small=fine=p.empty()
    for i in range(10):
        q=np.array([-.012-.011j,.001+.001j,.049+.049j]) if i==0 else (
            np.empty(0,complex) if i==1 else rng.uniform(-2,2,220)+1j*rng.uniform(-2,2,220))
        raw=old.update75(c,p,raw,q,float(i),old.REFERENCE)
        small=update(small,q,i,False)
        nxt=update(fine,q,i,True)
        assert nxt==update(fine,q,i,True)
        fine=nxt
        assert len(small)<=len(raw)<=LIMIT and len(fine)<=LIMIT
        assert unpack(small)[0]==unpack(fine)[0]==raw
        assert np.array_equal(retrieve(fine,q,i+1,0.,0.),p.retrieve(c.expand(raw),q,i+1,0.,0.))
    assert fine.startswith(MAGIC) and unpack(fine)[1]
    for call in [lambda:unpack(fine[:-1]),lambda:update(fine,q,9)]:
        try: call()
        except ValueError: pass
        else: raise AssertionError('Invalid stream or time accepted')
    print('V75D deterministic, signed grid, byte cap, replay, features, truncation and clock checks passed')

def key(s): return str(s).replace(chr(92),'/').split('/')[-1].lower()

def read(ep,limit,sha=None):
    # Same filters and inverse projection as V52, without importing torch.
    if sha and hashlib.sha256((ep/'data.csv').read_bytes()).hexdigest()!=sha:
        raise ValueError('Telemetry hash mismatch')
    d=pd.read_csv(ep/'data.csv',low_memory=False)
    d=d[d.image.fillna('').str.len()>0].iloc[:limit]
    records={key(a['image']):a for a in json.loads((ep/'world_model/index.json').read_text(encoding='utf-8-sig'))['records']}
    fields='image u v z_depth_m rgb_pixel_aligned image_capture_sim_s surface region_label'.split()
    f=pd.read_csv(ep/'depth/image-samples.csv',usecols=fields,low_memory=False)
    f=f[f.rgb_pixel_aligned.astype(str).str.lower().isin(['1','true','1.0']) &
        (f.z_depth_m>.03)&(f.z_depth_m<12)&f.u.between(0,1)&f.v.between(0,1)&
        (f.surface.fillna('').astype(str)+' '+f.region_label.fillna('').astype(str)).str.contains('boundary|curb|edge|perimeter',case=False)]
    groups=f.groupby(f.image.map(key)).indices
    for row in d.itertuples(index=False):
        t=float(row.sim_time_s if hasattr(row,'sim_time_s') else row.image_capture_sim_s)
        k=key(row.image)
        if k not in groups:
            yield t,np.empty(0,complex)
            continue
        a=f.iloc[groups[k]]
        b=records[k]
        if (b['frame_id']!=row.frame_id or b.get('rgb_pixel_aligned') is not True or
            abs(float(b['capture_sim_s'])-t)>1e-5 or not np.allclose(a.image_capture_sim_s,t,atol=1e-5,rtol=0)):
            raise ValueError('Frame mismatch '+k)
        P=np.asarray(b['camera_projection_matrix']).reshape(4,4).T
        M=np.asarray(b['camera_world_matrix']).reshape(4,4).T
        z=a.z_depth_m.to_numpy()
        x=(2*a.u.to_numpy()-1+P[0,2])*z/P[0,0]
        y=(1-2*a.v.to_numpy()+P[1,2])*z/P[1,1]
        xyz=M[:3,:3]@np.stack([x,y,-z])+M[:3,3:4]
        yield t,xyz[0]-1j*xyz[2]

def audit(ep,limit,sha,legacy):
    arms=[old.REFERENCE,'v75d_compact','v75d_detail']
    if legacy: arms+=['scaled_fine','physical_exact','physical_adaptive']
    packets=dict.fromkeys(arms,p.empty())
    history=set()
    rows=[]
    for i,(t,q) in enumerate(read(ep,limit,sha)):
        history.update(map(tuple,grid(q,80)))
        ref=np.array(sorted(history),float).reshape(-1,2)
        coarse=set(map(tuple,(ref//4).astype(int)))
        tiles=set(map(tuple,(ref//40).astype(int)))
        target=(ref+.5)/80
        for arm in arms:
            before=packets[arm]
            pkt=(update(before,q,t,arm=='v75d_detail') if arm.startswith('v75d')
                 else old.update75(c,p,before,q,t,arm))
            packets[arm]=pkt
            if len(pkt)>LIMIT: raise AssertionError('Byte cap')
            refined=0
            if arm.startswith('v75d'):
                base,detail=unpack(pkt)
                refined=len(detail)
                if base!=packets[old.REFERENCE]: raise AssertionError('Base drift')
                if arm=='v75d_compact' and len(pkt)>len(base): raise AssertionError('Expansion')
            xy=points(pkt,arm)
            cells=set(map(tuple,np.floor(xy*20).astype(int)))
            kept=set(map(tuple,np.floor(xy*2).astype(int)))
            if not len(target): continue
            dist=cKDTree(xy).query(target)[0] if len(xy) else np.full(len(target),np.inf)
            back=cKDTree(target).query(xy)[0]
            stats={}
            for cm in (1.25,2.5,5):
                r=np.mean(dist<=cm/100+1e-10)
                pr=np.mean(back<=cm/100+1e-10) if len(back) else 0.
                stats['f1_'+str(cm)+'cm']=2*r*pr/(r+pr) if r+pr else 0.
            rows.append(dict(episode=ep.name,frame=i,arm=arm,bytes=len(pkt),points=len(xy),
                             refined=refined,coverage5=len(coarse&cells)/len(coarse),
                             coverage50=len(tiles&kept)/len(tiles),p95_cm=np.percentile(dist,95)*100,
                             saved_pct=100*(1-len(pkt)/len(packets[old.REFERENCE])),**stats))
        if (i+1)%20==0: print(ep.name,i+1,flush=True)
    if not rows: raise ValueError('No boundary samples '+str(ep))
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=DEFAULT)
    ap.add_argument('--episode',type=Path,help='single extracted development episode')
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--smoke',action='store_true',help='first 38 updates, including V75C')
    ap.add_argument('--legacy',action='store_true',help='include slow V75C fine codecs on full run')
    a=ap.parse_args()
    if not __debug__: raise RuntimeError('Run without -O to keep checks active')
    self_test()
    if a.self_test:return
    if a.episode: jobs=[(a.episode,None)]
    else:
        s=pd.read_csv(a.run/'split.csv',dtype=str,keep_default_na=False)
        val=s[s.role=='val']
        if set(s.role)!={'train','val'} or set(s.status)!={'native_candidate'} or s.groupby('group').role.nunique().max()>1:
            raise ValueError('Unexpected development split or group overlap')
        if val.empty or val.sha256.duplicated().any() or set(val.sha256)&set(s[s.role!='val'].sha256):
            raise ValueError('Check validation split')
        jobs=[(Path(r.path),r.sha256) for r in val.itertuples()]
    if a.smoke:jobs=jobs[:1]
    out=Path('v75d_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    rows=[]
    for ep,sha in jobs:
        if 'bev model1' in str(ep).lower(): raise ValueError('Excluded legacy dataset')
        rows.extend(audit(ep,38 if a.smoke else None,sha,a.smoke or a.legacy))
        pd.DataFrame(rows).to_csv(out/'frames.csv',index=False)
    df=pd.DataFrame(rows)
    by=df.groupby(['episode','arm']).mean(numeric_only=True).drop(columns='frame')
    by.to_csv(out/'episodes.csv')
    mean=by.groupby('arm').mean()
    mean['max_bytes']=df.groupby('arm').bytes.max()
    mean.to_csv(out/'summary.csv')
    print('Past geometry only. Equal episode means. No forecast Dice measured.')
    print(mean.round(4).to_string())
    print('Exact V59B base replay passed. Saved',out.resolve())

if __name__=='__main__': main()
