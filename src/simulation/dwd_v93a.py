"""Dreams Within Dreams V93a | exact 512-byte V91b latency experiment.

Place beside dwd_v89a.py, dwd_v91b.py and dwd_v92a_explore.py.
  python dwd_v93a.py --self-test
  python dwd_v93a.py --smoke
  python dwd_v93a.py --budget 512
Library use: configure(512), then packet = fast_update(packet, cloud, pos, yaw)
with initial packet bytes(6). No training or previous-run edits. Geometry only
is capped. Timings exclude loading, evaluation, the pose model and file I/O.
"""
import argparse
import csv
import hashlib
import json
import platform
import struct
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import scipy
from scipy.spatial import cKDTree
import dwd_v89a as m
import dwd_v91b as reference
from dwd_v89a import (check, original_xy, compact_decode, compact_records,
    compact_record, bounds88c, cells_d, EPS89, LINK, bits_d)
from dwd_v91b import (scenario_ref, RISK_RADII, RISK_WEIGHTS, RISK_MAX_EDITS,
    RISK_MIN_GAIN, RISK_NOMINAL_SLACK)

SOURCES = {
    'dwd_v89a.py': '0713423a2c02642a73418301822196c8ef968ccfe9d929f2d71da99100c33177',
    'dwd_v91b.py': '0cefcb9840cdb30c3a81443d3e2a269b992d799f96d2693c957f50587fe0a0b8',
}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def configure(budget=512):
    check(budget == 512, 'V93a targets the frozen 512-byte comparison')
    for mod in (m, reference):
        path = Path(mod.__file__)
        check(digest(path.read_bytes()) == SOURCES[path.name], 'Different source file: '+str(path))
    check(reference.m is m, 'Inconsistent project imports')
    m.BUDGET, m.CAP = budget, (budget-2)//4


class Stats(NamedTuple):
    idx: int
    raw: bytes
    n: int
    mask: list
    hit: np.ndarray


def _support(options, query, cut):
    # Higher orders sometimes quantize to the same decoded samples. Share
    # only measurement work, preserving every candidate, cost and tie break.
    lookup, unique, mapping = {}, [], []
    for op in options:
        key = op[2].tobytes()
        if key not in lookup:
            lookup[key] = len(unique)
            unique.append(op)
        mapping.append(lookup[key])
    result = _measure(unique,query,cut)
    if len(unique)==len(options):
        return result
    return [Stats(idx,raw,len(z),result[j].mask,result[j].hit)
            for (idx,raw,z),j in zip(options,mapping)]


def _measure(options, query, cut):
    """Batch exact threshold queries. Outside 5 cm no pair can affect a bit.

    Each scenario keeps both support groups in V91b order. Distances use
    Euclidean cKDTree math, with a small *search* margin only. The actual
    inclusive cutoffs, duplicate precision samples and bit order are unchanged.
    """
    radii = np.asarray(RISK_RADII)
    ns, nr = len(query), len(query[0])
    nq = ns * nr
    qt = cKDTree(np.concatenate(query))
    # Bound the dense min-distance scratch array by processing option blocks.
    block = max(1, 1_500_000 // nq)
    result = []
    for start in range(0, len(options), block):
        ops = options[start:start+block]
        lengths = np.array([len(z) for i, raw, z in ops], dtype=np.intp)
        begins = lengths.cumsum()-lengths
        xy = original_xy(np.concatenate([z for i, raw, z in ops]))
        owner = np.repeat(np.arange(len(ops)), lengths)
        near = np.full((len(ops), nq), np.inf)
        back = np.full((len(xy), ns), np.inf)
        # Support is unique per 1 cm cell per group. Chunk the decoded points
        # to bound sparse pair memory even when many records overlap.
        for a in range(0, len(xy), 512):
            pt = cKDTree(xy[a:a+512])
            pairs = pt.sparse_distance_matrix(qt, float(radii[-1])+1e-12,
                                               output_type='ndarray')
            i, j = pairs['i']+a, pairs['j']
            np.minimum.at(near.ravel(), owner[i]*nq+j, pairs["v"].copy())
            np.minimum.at(back.ravel(), i*ns+j//nr, pairs["v"].copy())
        near = near.reshape(len(ops), ns, nr)
        flags = back[:, :, None] <= radii
        hits = np.add.reduceat(flags, begins, axis=0, dtype=np.int64)
        def pack(values):
            flags = values[:, :, None, :] <= radii[None, None, :, None]
            # Explicit final dimension also works for an empty second group.
            pp = np.packbits(flags, axis=-1, bitorder='little')
            return pp.reshape(len(ops), ns*len(radii), pp.shape[-1])
        left, right = pack(near[:, :, :cut]), pack(near[:, :, cut:])
        for k, (idx, raw, z) in enumerate(ops):
            mask = [(int.from_bytes(l.tobytes(),'little'), int.from_bytes(r.tobytes(),'little'))
                    for l, r in zip(left[k], right[k])]
            result.append(Stats(idx, raw, len(z), mask, hits[k]))
    return result


def _fit(chain, order, origin, length):
    """V89a combined format, computing only the fields V91b consumes.

    Chain samples already lie on the centimetre grid. Keep the original
    arclength, sine design matrix, solver and rounding for nonzero orders.
    Decode quantized coefficients directly, reusing them for the RMS guard.
    """
    a, b = chain[0], chain[-1]
    ax, ay = int(round(float(a.real*100))), int(round(float(a.imag*100)))
    bx, by = int(round(float(b.real*100))), int(round(float(b.imag*100)))
    flag = 15 if len(chain)==1 else order
    dx, dy = ax-int(origin[0]), ay-int(origin[1])
    if -128<=dx<128 and -128<=dy<128:
        raw = struct.pack('<bb', dx, dy)
    else:
        flag |= 16
        raw = struct.pack('<hh', ax, ay)
    if len(chain)==1:
        return bytes([flag])+raw, np.array([complex(ax,ay)*.01])
    if -128<=bx-ax<128 and -128<=by-ay<128:
        raw += struct.pack('<bb', bx-ax, by-ay)
    else:
        flag |= 32
        raw += struct.pack('<hh', bx, by)
    if order:
        t = np.empty(len(chain))
        t[0] = 0.
        t[1:] = np.cumsum(abs(np.diff(chain)))
        t /= t[-1]
        h = np.arange(1,order+1)
        A = np.sin(np.pi*t[:,None]*h)
        coef = np.linalg.lstsq(A,chain-a-(b-a)*t,rcond=1e-6)[0]
        v = np.rint(original_xy(coef)*100)
        if not np.isfinite(v).all() or v.min() < -32768 or v.max() > 32767:
            return None, None
        if v.min()>=-128 and v.max()<=127:
            raw += v.astype('i1').tobytes()
        else:
            flag |= 64
            raw += v.astype('<i2').tobytes()
        vi = v.astype(int)
        c = (vi[:,0]+1j*vi[:,1])*.01
    else:
        c = np.empty(0,complex)
    a, b = complex(ax,ay)*.01, complex(bx,by)*.01
    if order:
        rms = float(np.sqrt(abs(b-a)**2 + .5*np.sum(((np.pi*h)*abs(c))**2)))
        if rms>1.5*length+.015:
            return None,None
        bound = abs(b-a)+np.pi*np.sum(h*abs(c))
    else:
        bound = abs(b-a)
    z = (m.spectral_eval((a,b,c),np.linspace(0,1,max(1,int(np.ceil(bound/m.STEP)))+1))
         if bound else np.array([a]))
    return bytes([flag])+raw, z


def _fresh_chains(cloud):
    """V89a empty-parent chain extraction. No unused spectral packet fit."""
    a=np.rint(original_xy(cloud)*100)
    check(np.isfinite(a).all() and np.all((a>=-32768)&(a<=32767)),'Spectral coordinate overflow')
    a=np.unique(a.astype(np.int32),axis=0);z=(a[:,0]+1j*a[:,1])*.01
    adj=cKDTree(a).query_ball_point(a,LINK*100);unused=np.ones(len(z),bool);chains=[]
    for i in range(len(z)):
        if not unused[i]:continue
        unused[i]=False;ids=[i];cur=i
        while True:
            cand=[j for j in adj[cur] if unused[j]]
            if not cand:break
            j=min(cand,key=lambda j:(abs(z[j]-z[cur]),j));unused[j]=False;ids.append(j);cur=j
        chains.append(z[ids])
    chains.sort(key=lambda q:(-float(np.sum(abs(np.diff(q)))),-len(q),q[0].real,q[0].imag))
    return chains

def _candidates(parent,cloud,log=None):
    q=np.asarray(cloud,complex).reshape(-1)
    if not len(q):
        if log is not None:log.update(base_bytes=len(parent),final_bytes=len(parent),refinements=0,additions=0,proxy_gain=0.,extra_bytes=0)
        return parent
    check(np.isfinite(q).all(),'Nonfinite observation')
    old_parts=[]
    for a,b,c in compact_records(parent):
        bound=abs(b-a)+np.pi*np.sum(np.arange(1,len(c)+1)*abs(c))
        old_parts.append(m.spectral_eval((a,b,c),np.linspace(0,1,max(1,int(np.ceil(bound/m.STEP)))+1)) if bound else np.array([a]))
    old=np.concatenate(old_parts) if old_parts else np.empty(0,complex)
    _,ox,oy=struct.unpack_from('<Hhh',parent)
    origin=np.array([ox,oy]) if len(old) else np.rint(original_xy(q).mean(0)*100).astype(int)
    # Build fresh chains only, never connect unrelated historical records.
    chains=_fresh_chains(q)
    candidates=[]
    rejected=0
    splits=0
    sources=[]
    def add(raw,z,source,chain=None):
        candidates.append((raw,z,source))
        sources.append(chain)
    def fit_local(c):
        nonlocal rejected,splits
        xy=original_xy(c)
        tree=cKDTree(xy)
        length=float(abs(np.diff(c)).sum())
        for k in range(max(0,min(6,len(c)-2))+1):
            raw,z=_fit(c,k,origin,length)
            if raw is None:continue
            zz=original_xy(z)
            a=tree.query(zz,distance_upper_bound=EPS89+1e-12)[0]
            if a.max()>EPS89:
                rejected+=1
                continue
            b=cKDTree(zz).query(xy,distance_upper_bound=EPS89+1e-12)[0]
            if max(a.max(),b.max())<=EPS89:
                add(raw,z,'fresh',c.copy());return
            rejected+=1
        if len(c)>1:
            splits+=1
            m=len(c)//2
            fit_local(c[:m+1] if len(c)>2 else c[:m]);fit_local(c[m:])
    for c in chains:fit_local(c)
    # Retain old records verbatim as independent candidates. No refitting
    # decoded historical geometry, hence no recursive geometric deformation.
    off=6
    for part in old_parts:
        flag=parent[off];k=flag&15
        size=1+(4 if flag&16 else 2)+(0 if k==15 else (4 if flag&32 else 2)+2*k*(2 if flag&64 else 1))
        raw=parent[off:off+size];off+=size
        add(raw,part,'old')
    check(off==len(parent),'Parent parse')
    # Equal total weight for old and fresh occupied cells; greedy marginal
    # coverage per actual byte. All masks are temporary.
    refs=[cells_d(x) for x in (old,q) if len(x)]
    ref=np.concatenate(refs)
    weights=np.concatenate([np.full(len(x),1./len(x)/len(refs)) for x in refs])
    tree=cKDTree(ref)
    masks=[]; packed=[]; mark=np.zeros(len(ref),bool)
    for raw,z,source in candidates:
        hits=tree.query_ball_point(original_xy(z),EPS89)
        mark.fill(False)
        mark[[i for h in hits for i in h]]=True
        masks.append(np.flatnonzero(mark))
        packed.append(bits_d(mark))
    covered=np.zeros(len(ref),bool);chosen=[];chosen_ids=[];used=6
    remaining=list(range(len(candidates)))
    # Reuse sums only for masks unaffected by the last selection. Preserve
    # the reference order of both summation and tie breaking.
    dirty=[True]*len(candidates)
    scores=[None]*len(candidates)
    while remaining:
        best=None
        for i in remaining:
            raw,z,source=candidates[i]
            if used+len(raw)>m.BUDGET:continue
            if dirty[i]:
                ids=masks[i]
                scores[i]=float(weights[ids[~covered[ids]]].sum())
                dirty[i]=False
            gain=scores[i]
            key=(gain/len(raw),gain,-len(raw),-i)
            if gain>1e-12 and (best is None or key>best[0]):best=(key,i)
        if best is None:break
        i=best[1];remaining.remove(i)
        raw,z,source=candidates[i];chosen.append(raw);chosen_ids.append(i);used+=len(raw);covered[masks[i]]=True
        for j in remaining:
            if packed[j]&packed[i]:dirty[j]=True
    result=struct.pack('<Hhh',len(chosen),*origin)+b''.join(chosen)
    compact_records(result)
    if log is not None:log.update(rejected=rejected,splits=splits,candidates=len(candidates),selected=len(chosen),gain=float(weights[covered].sum()),base_sha256=hashlib.sha256(result).hexdigest())
    return result,candidates,sources,chosen_ids,ref,weights,origin,[len(x) for x in refs]

def fast_update(parent,cloud,center,heading,robust=True,log=None):
    """Drop-in V91b update. Configure the budget once before the first call."""
    q=np.asarray(cloud,complex).reshape(-1)
    if not len(q):
        if log is not None:log.update(base_bytes=len(parent),final_bytes=len(parent),edits=0,options=0,nominal_start=0.,nominal_end=0.,risk_start=0.,risk_end=0.,accepted_gain=0.)
        return parent
    base,candidates,sources,chosen,ref,weights,origin,groups=_candidates(parent,q)
    # Exact V89a same-parent coarse packet, with no altered geometry origin.
    # Old records remain immutable. Only fresh, locally supported fits can be refined.
    check(sum(groups)==len(ref),'Support count drift')
    # Include all original candidates; variants share one source slot.
    options=[]
    for idx,(raw,z,side) in enumerate(candidates):
        options.append((idx,raw,z))
        chain=sources[idx]
        if chain is None or len(chain)<3:continue
        k=raw[0]&15
        if k==15:continue
        ct=cKDTree(original_xy(chain))
        length=float(abs(np.diff(chain)).sum())
        for order in range(k+1,min(k+2,12,len(chain)-2)+1):
            r,zz=_fit(chain,order,origin,length)
            if r is None or len(r)+6>m.BUDGET:continue
            xy=original_xy(zz)
            if ct.query(xy,distance_upper_bound=EPS89+1e-12)[0].max()>EPS89:continue
            if cKDTree(xy).query(original_xy(chain),distance_upper_bound=EPS89+1e-12)[0].max()<=EPS89:
                options.append((idx,r,zz))
    # Shared candidate pool and objective for both arms, differing only in
    # scenario weights. Use exact unique support-cell coverage; precision is
    # point-sampled per record (overlap counted); this is a causal proxy.
    query=scenario_ref(ref,center,heading)
    cut=groups[0]
    stats=_support(options,query,cut)
    variants={}
    for j,s in enumerate(stats):
        variants.setdefault(s.idx,[]).append(j)
    original_ids={}
    for sid,s in enumerate(stats):
        original_ids.setdefault(s.idx,sid)
    selected=[original_ids[i] for i in chosen]
    check(b''.join(stats[i].raw for i in selected)==base[6:],'Same-parent base mismatch')
    zero=np.array([1.,0,0,0,0,0,0])
    active=RISK_WEIGHTS if robust else zero
    empt=[(0,0)]*21
    def merge(a,b):return [(x|u,y|v) for (x,y),(u,v) in zip(a,b)]
    def calc(mask,hit,n):
        rec=np.array([(a.bit_count()/cut if cut else 0.) if len(groups)==1 else
          .5*(a.bit_count()/cut+b.bit_count()/(len(ref)-cut)) for a,b in mask]).reshape(7,3)
        precision=hit/max(n,1)
        f=2*rec*precision/np.maximum(rec+precision,1e-12)
        vals=f.mean(1)
        return float(active@vals),float(vals[0]),float(RISK_WEIGHTS@vals),float(precision[0,1])
    def agg(ids):
        mask=list(empt);hits=np.zeros((7,3),np.int64);n=0
        for idx in ids:
            s=stats[idx];mask=merge(mask,s.mask);hits+=s.hit;n+=s.n
        return mask,hits,n
    mask,hit,n=agg(selected)
    val,nom0,risk0,p0=calc(mask,hit,n)
    initial_score=val;base_coarse=mask[1]
    used=len(base)
    edits=0
    for _ in range(RISK_MAX_EDITS):
        # All ordinary candidate additions and single replacements. Same
        # search limits for both arms. Each group contributes at most one record.
        prefix=[list(empt)]
        for j in selected:prefix.append(merge(prefix[-1],stats[j].mask))
        suffix=[None]*(len(selected)+1);suffix[-1]=list(empt)
        for j in range(len(selected)-1,-1,-1):suffix[j]=merge(stats[selected[j]].mask,suffix[j+1])
        groups_used={stats[j].idx for j in selected}
        best=None
        def consider(slot,j,other,hh,nn,cost,is_add):
            nonlocal best
            if not 6<=used+cost<=m.BUDGET:return
            s=stats[j]
            if is_add:
                a,b=mask[0]
                u,v=s.mask[0]
                if (a|u)==a and (b|v)==b:return
            if (hh[0,1]+s.hit[0,1])/max(1,nn+s.n)+1e-12<p0:return
            mk=merge(other,s.mask)
            # Preserve every original 2.5cm support cell, nominal precision,
            # and near-baseline nominal quality; no reward for bogus geometry.
            if (mk[1][0]&base_coarse[0])!=base_coarse[0] or (mk[1][1]&base_coarse[1])!=base_coarse[1]:return
            # Additional records must provide some actual nominal fine coverage.
            if is_add and mk[0]==mask[0]:return
            score,nom,risk,prec=calc(mk,hh+s.hit,nn+s.n)
            if prec+1e-12<p0 or nom+RISK_NOMINAL_SLACK+1e-12<nom0 or score-val<=RISK_MIN_GAIN:return
            key=(score-val,-max(cost,0),-slot,-j)
            if best is None or key>best[0]:best=(key,slot,j,cost,score)
        for j,s in enumerate(stats):
            if s.idx not in groups_used:
                consider(len(selected),j,mask,hit,n,len(s.raw),True)
        for slot,index in enumerate(selected):
            old=stats[index]
            # Same-source refinement, no arbitrary loss of old history.
            if len(variants[old.idx])==1:continue
            other=merge(prefix[slot],suffix[slot+1])
            for j in variants[old.idx]:
                s=stats[j]
                if j!=index:
                    consider(slot,j,other,hit-old.hit,n-old.n,len(s.raw)-len(old.raw),False)
        if best is None:break
        _,slot,j,cost,val=best
        if slot==len(selected):selected.append(j)
        else:selected[slot]=j
        used+=cost;edits+=1
        mask,hit,n=agg(selected)
    packet=struct.pack('<Hhh',len(selected),*origin)+b''.join(stats[j].raw for j in selected)
    check(len(packet)==used<=m.BUDGET,'V91b byte failure')
    compact_records(packet)
    mask,hit,n=agg(selected)
    score,nom1,risk1,p1=calc(mask,hit,n)
    check(score+1e-12>=initial_score and p1+1e-12>=p0 and nom1+RISK_NOMINAL_SLACK+1e-12>=nom0,'V91b score guard')
    check((mask[1][0]&base_coarse[0])==base_coarse[0] and (mask[1][1]&base_coarse[1])==base_coarse[1],'V91b recall guard')
    if log is not None:log.update(base_bytes=len(base),final_bytes=len(packet),edits=edits,options=len(options),
        nominal_start=nom0,nominal_end=nom1,risk_start=risk0,risk_end=risk1,accepted_gain=score-initial_score)
    return packet


def self_test():
    """Compare against the untouched V91b implementation, including near ties."""
    configure()
    rng = np.random.default_rng(93)
    for size in (1,2,6,33,97):
        chain = np.cumsum(rng.integers(1,5,size=size)+1j*rng.integers(-2,3,size=size))*.01
        length = float(abs(np.diff(chain)).sum())
        for origin in (np.array([0,0]),np.array([-400,300])):
            for k in range(max(0,min(12,size-2))+1):
                old = compact_record(chain,k,origin,'combined')[0]
                raw,z = _fit(chain,k,origin,length)
                if old is None or bounds88c(old,origin,1.)[0]>1.5*length+.015:
                    check(raw is None, 'Fit guard mismatch')
                else:
                    check(raw==old, 'Record mismatch')
                    check(np.array_equal(z,compact_decode(struct.pack('<Hhh',1,*origin)+old)),
                          'Decoded samples mismatch')
    # Exact cutoff, adjacent floating values, split and unsplit supports.
    z = np.asarray([0j]+[x+0j for r in RISK_RADII for x in
                         (r,np.nextafter(r,0.),np.nextafter(r,np.inf))])
    q = scenario_ref(original_xy(z),0j,.7)
    opts = [(0,b'x',np.array([0j])),(1,b'y',np.tile(z,65)),(2,b'z',z+.025j)]
    for cut in (len(z),3):
        for s,(_,_,points) in zip(_support(opts,q,cut),opts):
            xy = original_xy(points)
            for i,ref in enumerate(q):
                near = cKDTree(xy).query(ref)[0]
                back = cKDTree(ref).query(xy)[0]
                for j,tol in enumerate(RISK_RADII):
                    check(s.mask[3*i+j]==(bits_d(near[:cut]<=tol),bits_d(near[cut:]<=tol)),
                          'Coverage threshold mismatch')
                    check(s.hit[i,j]==np.count_nonzero(back<=tol),'Precision threshold mismatch')
    t = np.linspace(0,1,87)
    streams = [np.empty(0,complex),np.array([1.1-.2j]),np.array([1.1-.2j]*3)]
    for i in range(6):
        arc = t+.065*i+1j*(.14*np.sin(6*t+.23*i))
        streams.append(np.r_[arc,arc+.43j,arc-.48j,arc[:3]])
    streams.extend([np.arange(190)*.11+1.5j, np.empty(0,complex)])
    for robust in (False,True):
        p = bytes(6)
        for i,cloud in enumerate(streams):
            args = (p,cloud,i*.1+.04j,.1*i,robust)
            a,b = {},{}
            old = reference.risk_update(*args,log=a)
            new = fast_update(*args,log=b)
            check(old==new and a==b, 'Reference mismatch in self-test frame '+str(i))
            check(new==fast_update(*args), 'Nondeterministic result')
            check(len(new)<=512 and np.isfinite(compact_decode(new)).all(),'Invalid packet')
            p=new
    print('V93a PASS | fits, thresholds, byte cap, empty, deterministic recurrence, nominal and uncertain replay',flush=True)


def _distance(p,q,pos,yaw):
    return m.poly_update(p,q,'distance',pos,yaw)


def _original(p,q,pos,yaw):
    return reference.risk_update(p,q,pos,yaw,True)


def _fast(p,q,pos,yaw):
    return fast_update(p,q,pos,yaw,True)


METHODS = {'original': _original, 'fast': _fast, 'distance': _distance}
FIELDS = ['episode','layout','frame','input_points','first',
          'original_ms','fast_ms','distance_ms','original_bytes','fast_bytes',
          'distance_bytes','identical','packet_sha256']


def _write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def _replay(row, e, frames, out, writer, stream, offset):
    """Start all arms from empty. Only one retained packet per arm."""
    states = {k:bytes(2 if k=='distance' else 6) for k in METHODS}
    names = list(METHODS)
    rows = []
    for i in range(frames):
        q = np.asarray(e.clouds[i],complex).reshape(-1)
        pos, yaw = e.pos[i],e.yaw[i]
        check(np.isfinite(q).all() and np.isfinite(pos) and np.isfinite(yaw),'Invalid inputs')
        first = (offset+i)%len(names)
        order = names[first:]+names[:first]
        rec = dict(episode=row['episode'],layout=row['layout'],frame=i,input_points=len(q),
                   first=order[0])
        for name in order:
            fn, parent = METHODS[name], states[name]
            start = time.perf_counter_ns()
            packet = fn(parent,q,pos,yaw)
            elapsed = (time.perf_counter_ns()-start)/1e6
            check(isinstance(packet,bytes) and len(packet)<=512 and m.BUDGET==512,'Invalid packet/cap')
            states[name] = packet
            rec[name+'_ms'] = elapsed
            rec[name+'_bytes'] = len(packet)
        rec['identical'] = states['original']==states['fast']
        rec['packet_sha256'] = digest(states['fast'])
        writer.writerow(rec)
        if not rec['identical']:
            stream.flush()
            for name in ('original','fast'):
                (out/(name+'_mismatch.bin')).write_bytes(states[name])
            _write(out/'mismatch.json',dict(**rec,original_sha256=digest(states['original'])))
            raise RuntimeError('Packet mismatch in '+rec['episode']+' frame '+str(i))
        rows.append(rec)
        if (i+1)%50==0:
            stream.flush()
            print('  verified %d / %d updates' % (i+1,frames),flush=True)
    stream.flush()
    return rows


def _report(out,rows):
    check(rows and all(r['identical'] for r in rows),'Incomplete parity')
    records = []
    for name in METHODS:
        dt = np.array([r[name+'_ms'] for r in rows])
        sizes = [r[name+'_bytes'] for r in rows]
        records.append(dict(arm=name,frames=len(dt),mean_ms=float(dt.mean()),
                            median_ms=float(np.median(dt)),p95_ms=float(np.percentile(dt,95)),
                            p99_ms=float(np.percentile(dt,99)),max_ms=float(dt.max()),
                            mean_bytes=float(np.mean(sizes)),max_bytes=max(sizes)))
    def write_table(filename,items):
        with (out/filename).open('w',newline='',encoding='utf-8') as f:
            w = csv.DictWriter(f,fieldnames=list(items[0]))
            w.writeheader()
            w.writerows(items)
    write_table('summary.csv',records)
    episodes = []
    for name in dict.fromkeys(r['episode'] for r in rows):
        sub = [r for r in rows if r['episode']==name]
        summary = dict(episode=name,layout=sub[0]['layout'],frames=len(sub))
        for arm in METHODS:
            dt = [r[arm+'_ms'] for r in sub]
            summary[arm+'_median_ms'] = float(np.median(dt))
            summary[arm+'_p95_ms'] = float(np.percentile(dt,95))
        episodes.append(summary)
    write_table('episodes.csv',episodes)
    print('\nUpdate-only ms | all measured frames, including outliers')
    print('arm           mean    median       p95       p99       max   max bytes')
    for r in records:
        print('{arm:<10}{mean_ms:8.2f}{median_ms:10.2f}{p95_ms:10.2f}{p99_ms:10.2f}{max_ms:10.2f}{max_bytes:10d}'.format(**r))
    orig,fast,dist = records
    print('Exact V91b packets: %d / %d' % (len(rows),len(rows)))
    for ref in (orig,dist):
        print('%s / fast, ratio of medians %.3fx, ratio of p95 %.3fx (above 1 favors fast)' %
              (ref['arm'],ref['median_ms']/max(fast['median_ms'],1e-12),
               ref['p95_ms']/max(fast['p95_ms'],1e-12)))
    return records


def _context(manifest):
    import dwd_v92a_explore as v
    check(manifest.is_file(), 'Missing '+str(manifest)+' . Pass --manifest PATH to the existing frozen manifest.')
    seal = manifest.with_name('manifest.sha256')
    sha = v.sha(manifest)
    check(seal.is_file() and sha==seal.read_text().strip(), 'Invalid manifest checksum')
    frozen = v.read_json(manifest)
    check(frozen.get('evaluation_type')=='exploratory_previously_inspected',
          'Use only the exploratory manifest. Reserved evaluation stays untouched.')
    check(frozen['status']=='frozen_before_scores' and frozen['budgets']==list(v.BUDGETS)
          and 512 in frozen['budgets'] and v.SOURCE_HASHES==frozen['source_hashes']==SOURCES,
          'Invalid protocol or source versions')
    v.verify_files(frozen['protected_hashes'])
    c = v.frozen_context(frozen['refs'])
    check(c.m is m and c.risk is reference,'Inconsistent imports')
    actual = dict(c.hashes)
    # When imported as a module, this separate runner may appear in sys.modules.
    script = str(Path(__file__).resolve())
    if script not in frozen['protected_hashes']:
        actual.pop(script,None)
    check(c.offsets==frozen['offsets'] and actual==frozen['protected_hashes'],
          'Original dependencies or calibration changed')
    v.setup_budget(m,512)
    return v, c, frozen, sha


def _profile(out, e, stop, at):
    import cProfile
    import pstats
    # Reconstruct the input before frame 'at' without timing/profiling the prefix.
    p = bytes(6)
    for i in range(at):
        p = _fast(p,e.clouds[i],e.pos[i],e.yaw[i])
    for name in ('original','fast'):
        pr = cProfile.Profile()
        state = p
        for i in range(at,stop):
            state = pr.runcall(METHODS[name],state,e.clouds[i],e.pos[i],e.yaw[i])
        with (out/('profile_'+name+'.txt')).open('w',encoding='utf-8') as f:
            pstats.Stats(pr,stream=f).strip_dirs().sort_stats('cumulative').print_stats(40)


def main():
    parser = argparse.ArgumentParser(description='V93a 512-byte matched update latency replay')
    parser.add_argument('--budget',type=int,default=512,choices=[512])
    parser.add_argument('--manifest',type=Path,default=Path('v92a_exploratory_frozen/manifest.json'))
    parser.add_argument('--out',type=Path,help='New results directory, must not already exist')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--self-test',action='store_true',help='Only synthetic parity checks')
    modes.add_argument('--smoke',action='store_true',help='First 10 updates of the first episode per layout')
    parser.add_argument('--profile',action='store_true',help='Separately profile 3 updates around the first anchor')
    args = parser.parse_args()
    self_test()
    if args.self_test:
        return
    v,c,frozen,sha = _context(args.manifest)
    rows = frozen['episodes']
    if args.smoke:
        layouts = {}
        for row in rows:
            layouts.setdefault(row['layout'],row)
        rows = list(layouts.values())
    check(rows and len({r['episode'] for r in rows})==len(rows),'Missing or duplicate episodes')
    prefix = 'v93a_b512_smoke_' if args.smoke else 'v93a_b512_'
    out = (args.out or Path(prefix+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    check(not out.is_relative_to(Path(frozen['root']).resolve()),'Keep outputs outside the frozen dataset')
    check(not out.is_relative_to(args.manifest.resolve().parent),'Keep outputs outside the frozen manifest directory')
    out.mkdir(parents=True,exist_ok=False)
    print('Output',out,flush=True)
    protocol = dict(status='running',scope='exploratory',budget=512,smoke=args.smoke,
        script_sha256=digest(Path(__file__).read_bytes()),manifest=str(args.manifest.resolve()),
        manifest_sha256=sha,sources=SOURCES,python=sys.version,numpy=np.__version__,
        scipy=scipy.__version__,platform=platform.platform(),cpu=platform.processor(),
        timing='Single serial update per arm per frame. Rotating order. All measured updates retained.',
        arms=list(METHODS),episodes=[r['episode'] for r in rows],
        excludes='Temporary arrays, motion network, decoder after update, scoring and disk I/O',
        profile=args.profile)
    path = out/'protocol.json'
    _write(path,protocol)
    all_rows = []
    try:
        start = time.perf_counter()
        with (out/'frames.csv').open('w',encoding='utf-8',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=FIELDS)
            writer.writeheader()
            for j,row in enumerate(rows):
                name = row['episode']
                print('[%d/%d] %s' % (j+1,len(rows),name),flush=True)
                check(v.hash_tree(row['path'])==row['files'],'Frozen files changed: '+name)
                e = v.load_episode(row,c)
                check(e.keys==row['windows'] and e.keys,'Window mismatch: '+name)
                # V92a starts from frame 0 and updates while cursor < anchor.
                stop = max(i for i,_ in e.keys)
                frames = min(stop,10) if args.smoke else stop
                check(0<frames<=len(e.clouds),'Bad frame range')
                if j==0:
                    # Independent warmup, discarded before all measured calls.
                    for arm,fn in METHODS.items():
                        fn(bytes(2 if arm=='distance' else 6),e.clouds[0],e.pos[0],e.yaw[0])
                part = _replay(row,e,frames,out,writer,stream,len(all_rows))
                all_rows.extend(part)
                print('  %d identical packets | median ms' % frames,
                      {arm:round(float(np.median([r[arm+'_ms'] for r in part])),2)
                       for arm in METHODS},flush=True)
                if args.profile and j==0:
                    end = min(frames,max(1,e.keys[0][0]))
                    _profile(out,e,end,max(0,end-3))
                del e
                check(v.hash_tree(row['path'])==row['files'],'Episode changed during replay: '+name)
        v.verify_files(frozen['protected_hashes'])
        check(v.sha(args.manifest)==sha,'Manifest changed during replay')
        check(len(all_rows)==sum(min(10,r['windows'][-1][0]) if args.smoke else
                                r['windows'][-1][0] for r in rows),'Incomplete update count')
        protocol.update(status='complete',all_identical=True,updates=len(all_rows),
                        summary=_report(out,all_rows),elapsed_s=time.perf_counter()-start)
        _write(path,protocol)
    except BaseException as exc:
        protocol.update(status='failed',error=repr(exc))
        _write(path,protocol)
        raise
    print('Saved',out)


if __name__=='__main__':
    main()
