"""V91b: pose-uncertainty-aware spectral memory, matched nominal controller.
Derived from exact V90b source 5d0f9fd0295434545cae2c69e0ae1b8bf8c475be97635f27a8fc93d4ac813ac3.
Place alongside dwd_v89a.py and original project dependencies.
Fixed hypothetical stresses, no model training, no future labels in allocation.
Geometry packets only budgeted; temporary workspace and predictor excluded.
"""
import argparse, hashlib, json, sys, struct, time
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import dwd_v89a as m
from dwd_v89a import (check,original_xy,poly_update,poly_decode,stable_update,
    compact_decode,adaptive_update,grid,diagnostics,raster,triangles,
    compact_records,compact_record,bounds88c,spectral_update,cells_d,EPS89)
SHA='0713423a2c02642a73418301822196c8ef968ccfe9d929f2d71da99100c33177'
ARMS=['uncertain','nominal','hierarchical','progressive','adaptive','stable_fixed','distance','polyline']
PAINT=['uncertain_grid','nominal_grid','hierarchical_grid','progressive_grid','adaptive_grid','stable_grid','distance_grid','polyline_grid']

# Coarse coverage first, then improve the same packet under its remaining bytes.
# No new persistent variables: all geometry and parent support reside in packet.
FINE_RADII=(.00625,.0125,.025)
MIN_GAIN=1e-5

def refine_packet(base,candidates,sources,chosen,ref,weights,origin,log):
    used=len(base); base_bytes=used
    if not chosen or used==m.BUDGET:
        if log is not None:log.update(base_bytes=used,final_bytes=used,extra_bytes=0,refinements=0,additions=0,proxy_gain=0.)
        return base
    ref_tree=cKDTree(ref)
    radii=np.array(FINE_RADII)
    def stats(raw,z):
        xy=original_xy(z)
        near=cKDTree(xy).query(ref)[0]
        back=ref_tree.query(xy)[0]
        hits=(back[:,None]<=radii).sum(0)
        return (raw,near,hits,len(back),np.minimum(back,.025).sum())
    initial=[stats(candidates[i][0],candidates[i][1]) for i in chosen]
    selected=list(initial)
    def score(near,hits,n,back):
        recall=(weights[:,None]*(near[:,None]<=radii)).sum(0)
        precision=hits/max(n,1)
        f=2*recall*precision/np.maximum(recall+precision,1e-12)
        soft=1.-.5*(weights@np.minimum(near,.025)+back/max(n,1))/.025
        return float(f.mean()+.1*soft),float(precision[-1])
    def aggregate(items):
        return (np.min([x[1] for x in items],axis=0),
                sum((x[2] for x in items),np.zeros(3,dtype=int)),
                sum(x[3] for x in items),sum(x[4] for x in items))
    near,hits,n,back=aggregate(selected)
    base_mask=near<=EPS89
    base_score,base_precision=score(near,hits,n,back)
    value=base_score
    # If no bytes remain, no positive-cost refinement can be added. Keep the
    # original packet rather than using gratuitous substitutions.
    options={}
    for slot,idx in enumerate(chosen):
        raw,z,side=candidates[idx]
        chain=sources[idx]
        if chain is None or len(chain)<3:continue  # old records immutable
        k=raw[0]&15
        length=float(abs(np.diff(chain)).sum())
        chain_tree=cKDTree(original_xy(chain))
        for j in range(k+1,min(12,len(chain)-2)+1):
            r,e,_=compact_record(chain,j,origin,'combined')
            if r is None or len(r)<=len(raw) or used+len(r)-len(raw)>m.BUDGET:continue
            if bounds88c(r,origin,1.)[0]>1.5*length+.015:continue
            zz=compact_decode(struct.pack('<Hhh',1,*origin)+r)
            if max(chain_tree.query(original_xy(zz))[0].max(),
                   cKDTree(original_xy(zz)).query(original_xy(chain))[0].max())>EPS89:continue
            options.setdefault(slot,[]).append(stats(r,zz))
    # Additional fresh segments only if they yield extra fine coverage.
    chosen_set=set(chosen)
    add_options={i:stats(raw,z) for i,(raw,z,side) in enumerate(candidates)
                 if i not in chosen_set and side=='fresh' and used+len(raw)<=m.BUDGET}
    refinements=additions=0
    while used<m.BUDGET:
        near,hits,n,back=aggregate(selected)
        # Prefix/suffix minima avoid redoing the other records for every choice.
        prefix=[np.full(len(ref),np.inf)]
        for item in selected:prefix.append(np.minimum(prefix[-1],item[1]))
        suffix=[None]*(len(selected)+1);suffix[-1]=np.full(len(ref),np.inf)
        for k in range(len(selected)-1,-1,-1):suffix[k]=np.minimum(suffix[k+1],selected[k][1])
        best=None
        def consider(slot,idx,new,cost,nr,hh,nn,bb):
            nonlocal best
            if used+cost>m.BUDGET or cost<=0:return
            if np.any(nr[base_mask]>EPS89):return
            val,precision=score(nr,hh,nn,bb)
            if precision+1e-12<base_precision or val-value<=MIN_GAIN:return
            key=((val-value)/cost,val-value,-cost,-slot,-idx)
            if best is None or key>best[0]:best=(key,slot,idx,new,cost,val)
        for slot,opts in options.items():
            old=selected[slot]
            others=np.minimum(prefix[slot],suffix[slot+1])
            for idx,new in enumerate(opts):
                consider(slot,idx,new,len(new[0])-len(old[0]),np.minimum(others,new[1]),
                         hits-old[2]+new[2],n-old[3]+new[3],back-old[4]+new[4])
        # Exclude pure duplicate additions: they must actually improve
        # support recall at one of the two tighter radii.
        for idx,new in add_options.items():
            nr=np.minimum(near,new[1])
            if not np.any((nr[:,None]<=radii[:2])&(near[:,None]>radii[:2])):continue
            consider(len(selected),idx,new,len(new[0]),nr,hits+new[2],n+new[3],back+new[4])
        if best is None:break
        _,slot,idx,new,cost,value=best
        if slot==len(selected):
            selected.append(new);additions+=1;del add_options[idx]
        else:
            selected[slot]=new;refinements+=1;del options[slot]
        used+=cost
    result=struct.pack('<Hhh',len(selected),*origin)+b''.join(x[0] for x in selected)
    nr,hh,nn,bb=aggregate(selected)
    final_score,final_precision=score(nr,hh,nn,bb)
    check(len(result)==used<=m.BUDGET and result[:6][2:]==base[:6][2:],'Progressive byte/origin failure')
    check(np.all(nr[base_mask]<=EPS89) and final_precision+1e-12>=base_precision
          and final_score+1e-12>=base_score,'Progressive coarse guard failure')
    compact_records(result)
    if log is not None:log.update(base_bytes=base_bytes,final_bytes=used,extra_bytes=used-base_bytes,
                                  refinements=refinements,additions=additions,proxy_gain=final_score-base_score)
    return result

def refinement_test(budget):
    t=np.linspace(0,1,101)
    # A shallow bow that is representable by one extra harmonic yet
    # initially passes the coarse local bound at order zero.
    q=t+.020j*np.sin(np.pi*t)
    p=bytes(6);log={}
    base=adaptive_update(p,q)
    result=progressive_update(p,q,log)
    check(log['base_bytes']==len(base) and log['base_sha256']==hashlib.sha256(base).hexdigest(),'Base generation differs')
    check(len(result)>len(base) and log['refinements']>0 and log['proxy_gain']>0,'Shallow bow refinement missing')
    check(result==progressive_update(p,q) and len(result)<=budget,'Shallow bow cap/determinism')
    check(progressive_update(result,[])==result,'Empty must preserve packet')
    print('V90a shallow bow refinement:',len(base),'->',len(result),'bytes; gain',round(log['proxy_gain'],5))

def progressive_update(parent,cloud,log=None):
    q=np.asarray(cloud,complex).reshape(-1)
    if not len(q):
        if log is not None:log.update(base_bytes=len(parent),final_bytes=len(parent),refinements=0,additions=0,proxy_gain=0.,extra_bytes=0)
        return parent
    check(np.isfinite(q).all(),'Nonfinite observation')
    old=compact_decode(parent)
    _,ox,oy=struct.unpack_from('<Hhh',parent)
    origin=np.array([ox,oy]) if len(old) else np.rint(original_xy(q).mean(0)*100).astype(int)
    # Build fresh chains only, never connect unrelated historical records.
    spectral_update(struct.pack('<H',0),q)
    chains=m.AUDIT_STATE[0]
    candidates=[]
    rejected=0
    splits=0
    sources=[]
    def add(raw,z,source,chain=None):
        candidates.append((raw,z,source))
        sources.append(chain)
    def fit_local(c):
        nonlocal rejected,splits
        tree=cKDTree(original_xy(c))
        for k in range(max(0,min(6,len(c)-2))+1):
            raw,e,_=compact_record(c,k,origin,'combined')
            if raw is None:continue
            packet=struct.pack('<Hhh',1,*origin)+raw
            rms,bow=bounds88c(raw,origin,1.)
            length=float(abs(np.diff(c)).sum())
            if rms>1.5*length+.015:rejected+=1;continue
            z=compact_decode(packet)
            # Dense decoded sampling, symmetric maximum support error.
            a=tree.query(original_xy(z))[0]
            b=cKDTree(original_xy(z)).query(original_xy(c))[0]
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
    for a,b,c in compact_records(parent):
        flag=parent[off];k=flag&15
        size=1+(4 if flag&16 else 2)+(0 if k==15 else (4 if flag&32 else 2)+2*k*(2 if flag&64 else 1))
        raw=parent[off:off+size];off+=size
        add(raw,compact_decode(struct.pack('<Hhh',1,*origin)+raw),'old')
    check(off==len(parent),'Parent parse')
    # Equal total weight for old and fresh occupied cells; greedy marginal
    # coverage per actual byte. All masks are temporary.
    refs=[cells_d(x) for x in (old,q) if len(x)]
    ref=np.concatenate(refs)
    weights=np.concatenate([np.full(len(x),1./len(x)/len(refs)) for x in refs])
    tree=cKDTree(ref)
    masks=[]
    for raw,z,source in candidates:
        hits=tree.query_ball_point(original_xy(z),EPS89)
        masks.append(np.unique([i for h in hits for i in h]).astype(int))
    covered=np.zeros(len(ref),bool);chosen=[];chosen_ids=[];used=6
    remaining=list(range(len(candidates)))
    while remaining:
        best=None
        for i in remaining:
            raw,z,source=candidates[i]
            if used+len(raw)>m.BUDGET:continue
            ids=masks[i];gain=float(weights[ids[~covered[ids]]].sum())
            key=(gain/len(raw),gain,-len(raw),-i)
            if gain>1e-12 and (best is None or key>best[0]):best=(key,i)
        if best is None:break
        i=best[1];remaining.remove(i)
        raw,z,source=candidates[i];chosen.append(raw);chosen_ids.append(i);used+=len(raw);covered[masks[i]]=True
    result=struct.pack('<Hhh',len(chosen),*origin)+b''.join(chosen)
    compact_records(result)
    if log is not None:log.update(rejected=rejected,splits=splits,candidates=len(candidates),selected=len(chosen),gain=float(weights[covered].sum()),base_sha256=hashlib.sha256(result).hexdigest())
    return refine_packet(result, candidates, sources, chosen_ids, ref, weights, origin, log)


# V90b packet: ordinary V89a prefix followed by zero or more corrections.
# Correction = uint16 record index, uint8 flags, signed byte x,y pairs.
# Low nibble = sine order, bits 4-5 = full/left/right interval,
# bit 6 = 1 mm instead of 5 mm. Base count determines end of prefix.
# Each update retains only the bytes. No access to the evaluation reference.
MAX_SLOTS=24
MAX_TRIALS=96
MAX_EDITS=24
MAX_SAMPLES=4096
SCALES=(.005,.001)
def unpack_b(packet):
    check(6<=len(packet)<=m.BUDGET,'V90b packet length')
    count,ox,oy=struct.unpack_from('<Hhh',packet)
    off=6
    raw=[]
    for _ in range(count):
        check(off<len(packet),'Short base')
        flag=packet[off]; k=flag&15
        size=1+(4 if flag&16 else 2)+(0 if k==15 else (4 if flag&32 else 2)+2*k*(2 if flag&64 else 1))
        raw.append(packet[off:off+size]);off+=size
    check(off<=len(packet),'Short base record')
    base=packet[:off]
    records=compact_records(base)
    extras={}
    while off<len(packet):
        check(off+3<=len(packet),'Short correction')
        idx,flag=struct.unpack_from('<HB',packet,off)
        k=flag&15
        check(idx<count and idx not in extras and 1<=k<=6 and (flag>>4&3)<=2 and flag<128,'Bad correction')
        end=off+3+2*k
        check(end<=len(packet),'Short coefficients')
        extras[idx]=packet[off+2:end];off=end
    return base,raw,records,extras

def pack_b(base,extras):
    packet=base+b''.join(struct.pack('<H',i)+extras[i] for i in sorted(extras))
    check(len(packet)<=m.BUDGET,'V90b cap')
    return packet

def basis_b(t,part,k):
    u=t if part==0 else np.clip(2*t-(part-1),0,1)
    return np.sin(np.pi*u[:,None]*np.arange(1,k+1))

def evaluate_b(rec,code):
    a,b,c=rec
    bound=abs(b-a)+np.pi*np.sum(np.arange(1,len(c)+1)*abs(c))
    if code:
        flag=code[0];part=(flag>>4)&3
        v=np.frombuffer(code,dtype='i1',offset=1).reshape(-1,2)
        coeff=(v[:,0]+1j*v[:,1])*SCALES[flag>>6]
        bound+=np.pi*(2 if part else 1)*np.sum(np.arange(1,len(coeff)+1)*abs(coeff))
    if not bound:return np.array([a])
    n=int(np.ceil(bound/m.STEP))+1
    check(not code or n<=MAX_SAMPLES,'Oversized correction')
    t=np.linspace(0,1,n)
    z=m.spectral_eval(rec,t)
    if code:z+=basis_b(t,part,len(coeff))@coeff
    return z

def decode_b(packet):
    base,_,records,extras=unpack_b(packet)
    if not extras:return compact_decode(base)
    return np.concatenate([evaluate_b(rec,extras.get(i)) for i,rec in enumerate(records)])

def proposals_b(rec,chain,tree,q):
    # Restore within-cell detail by nearest observation to each chain knot.
    d,ix=tree.query(original_xy(chain))
    if np.max(d)>.0072:return
    t=np.r_[0.,np.cumsum(abs(np.diff(chain)))]
    if not t[-1]:return
    t/=t[-1]
    residual=q[ix]-m.spectral_eval(rec,t)
    # Full-curve residual or local subdivision at the midpoint. The sine
    # correction vanishes at the endpoints of its interval.
    half=1 if np.sum(abs(residual[t<.5])**2)>=np.sum(abs(residual[t>=.5])**2) else 2
    for part,k in ((0,2),(0,6),(half,3)):
        if np.count_nonzero((t>0)&(t<1) if not part else ((2*t>part-1)&(2*t<part)))<k+1:continue
        A=basis_b(t,part,k)
        coef=np.linalg.solve(A.T@A+.05*np.eye(k),A.T@residual)
        for scale,unit in enumerate(SCALES):
            v=np.rint(original_xy(coef)/unit)
            if not np.isfinite(v).all() or np.max(abs(v))>127 or not v.any():continue
            while len(v) and not v[-1].any():v=v[:-1]
            yield bytes([len(v)|(part<<4)|(scale<<6)])+v.astype('i1').tobytes()

def hierarchical_update(parent,cloud,log=None):
    q=np.asarray(cloud,complex).reshape(-1)
    if log is None:log={}
    prior,raw_old,_,prev=unpack_b(parent)
    log.update(base_bytes=len(prior),extra_bytes=len(parent)-len(prior),trials=0,accepted=0,
               retained=0,local_splits=0,fine_mm=0,proxy_gain=0.,blocked=0)
    if not len(q):return parent
    # Exactly the frozen adaptive recurrence on the prefix. Extra bytes
    # may be discarded freely when the next base requires more capacity.
    base,raw,recs,_=unpack_b(adaptive_update(prior,q))
    log.update(base_bytes=len(base),extra_bytes=0)
    if not recs or len(base)+5>m.BUDGET:return base
    origin=struct.unpack_from('<Hhh',base)[1:]
    tree=cKDTree(original_xy(q))
    # Fresh record correspondence from the current V89a chains. Rebuild
    # only candidate matches, never infer new detail from an old decode.
    fresh={}
    wanted=set(raw)
    def match(c):
        if len(c)<5:return
        length=float(abs(np.diff(c)).sum())
        ct=cKDTree(original_xy(c))
        for k in range(min(6,len(c)-2)+1):
            r,_,_=compact_record(c,k,origin,'combined')
            if r is None or bounds88c(r,origin,1.)[0]>1.5*length+.015:continue
            z=compact_decode(struct.pack('<Hhh',1,*origin)+r)
            if max(ct.query(original_xy(z))[0].max(),cKDTree(original_xy(z)).query(original_xy(c))[0].max())<=EPS89:
                if r in wanted:fresh.setdefault(r,c)
                return
        mid=len(c)//2
        match(c[:mid+1]);match(c[mid:])
    for c in m.AUDIT_STATE[0]:match(c)
    old=decode_b(parent)
    # Temporary support only. Equal total influence for old and fresh.
    groups=[original_xy(x) for x in (old,q) if len(x)]
    ref=np.concatenate(groups)
    w=np.concatenate([np.full(len(x),1./len(groups)/len(x)) for x in groups])
    rt=cKDTree(ref)
    radii=np.array([.00625,.0125,.025])
    def stats(z):
        xy=original_xy(z)
        d=rt.query(xy)[0]
        return cKDTree(xy).query(ref)[0],(d[:,None]<=radii).sum(0),len(d),np.minimum(d,.025).sum()
    def score(d,h,n,b):
        r=w@(d[:,None]<=radii)
        p=h/n
        f=2*p*r/np.maximum(p+r,1e-12)
        return float(f@np.array([.2,.3,.5])-.08*(w@np.minimum(d,.025)+b/n)/.05)
    zs=[evaluate_b(r,None) for r in recs]
    info=[stats(z) for z in zs]
    nearest=np.min([v[0] for v in info],axis=0)
    preserve=nearest<=EPS89
    hits=sum(v[1] for v in info)
    n=sum(v[2] for v in info)
    back=sum(v[3] for v in info)
    precision=hits[-1]/n
    initial=value=score(nearest,hits,n,back)
    carry={raw_old[i]:v for i,v in prev.items()}
    todo=[]
    for i,r in enumerate(raw):
        if r in fresh or r in carry:
            error=np.mean(np.minimum(info[i][0],.025)) if r not in fresh else np.mean(cKDTree(original_xy(zs[i])).query(original_xy(fresh[r]))[0])
            todo.append((-(len(zs[i])*error),i))
    options=[]
    for _,i in sorted(todo)[:MAX_SLOTS]:
        c=fresh.get(raw[i])
        codes=[carry[raw[i]]] if raw[i] in carry else []
        if c is not None:codes.extend(proposals_b(recs[i],c,tree,q))
        for code in dict.fromkeys(codes):
            if log['trials']>=MAX_TRIALS:break
            log['trials']+=1
            cost=2+len(code)
            if len(base)+cost>m.BUDGET:continue
            coeff=np.frombuffer(code,dtype='i1',offset=1).reshape(-1,2)*SCALES[code[0]>>6]
            if np.linalg.norm(coeff,axis=1).sum()>.040:continue
            if len(zs[i])+100>MAX_SAMPLES:continue
            z=evaluate_b(recs[i],code)
            support=q if c is not None else old
            support_tree=tree if c is not None else cKDTree(original_xy(support))
            if support_tree.query(original_xy(z))[0].max()>EPS89:continue
            if c is not None and cKDTree(original_xy(z)).query(original_xy(c))[0].max()>EPS89:continue
            options.append((i,code,cost,stats(z)))
    selected={};used=len(base)
    # Greedy whole-packet gain per byte with a bounded number of passes.
    for _ in range(MAX_EDITS):
        if not options or used+5>m.BUDGET:break
        mat=np.stack([v[0] for v in info])
        owners=mat.argmin(0)
        runner=np.partition(mat,1,axis=0)[1] if len(info)>1 else np.full(len(ref),np.inf)
        best=None
        for i,code,cost,new in options:
            if used+cost>m.BUDGET:continue
            d=np.minimum(new[0],np.where(owners==i,runner,nearest))
            h=hits-info[i][1]+new[1];nn=n-info[i][2]+new[2];b=back-info[i][3]+new[3]
            if np.any(d[preserve]>EPS89) or h[-1]/nn+1e-12<precision:
                log['blocked']+=1
                continue
            val=score(d,h,nn,b)
            key=((val-value)/cost,val,-cost,-i)
            if val>value+MIN_GAIN and (best is None or key>best[0]):best=(key,i,code,cost,new,d,h,nn,b,val)
        if best is None:break
        _,i,code,cost,new,nearest,hits,n,back,value=best
        selected[i]=code;used+=cost;info[i]=new
        options=[o for o in options if o[0]!=i]
        log['retained']+=int(carry.get(raw[i])==code)
        log['local_splits']+=int(bool(code[0]&48))
        log['fine_mm']+=int(bool(code[0]&64))
    result=pack_b(base,selected)
    check(len(result)==used and unpack_b(result)[0]==base,'Base changed')
    check(np.all(nearest[preserve]<=EPS89) and hits[-1]/n+1e-12>=precision,'Coarse coverage lost')
    log.update(extra_bytes=used-len(base),accepted=len(selected),proxy_gain=value-initial)
    return result

def tests_b():
    t=np.linspace(0,1,101)
    q=t+.018j*np.sin(np.pi*t)
    log={}
    packet=hierarchical_update(bytes(6),q,log)
    base,_,recs,extras=unpack_b(packet)
    check(base==adaptive_update(bytes(6),q) and extras and log['proxy_gain']>0,'Residual bow test')
    check(len(packet)<=m.BUDGET and pack_b(base,extras)==packet,'Round trip')
    for bad in (packet[:-1],packet+b'x',base+bytes([255,255,1,1,1])):
        try:unpack_b(bad)
        except RuntimeError:continue
        raise RuntimeError('Malformed packet accepted')
    z=evaluate_b(recs[0],bytes([81,0,10]))
    check(abs(z[0]-recs[0][0])<1e-10 and abs(z[-1]-recs[0][1])<1e-10,'Residual endpoints')
    frozen=bytes(6)
    for k in range(5):
        cloud=np.r_[q+.12*k,q+.12*k+1j]
        frozen=adaptive_update(frozen,cloud)
        if k==0:packet=bytes(6)
        packet=hierarchical_update(packet,cloud,log)
        check(unpack_b(packet)[0]==frozen and log['trials']<=MAX_TRIALS and log['accepted']<=MAX_EDITS,'Prefix/limits')
    print('V90b residual, packet, prefix replay and bounded search passed')

def self_test(budget):
    m.BUDGET=budget
    m.CAP=(budget-2)//4
    t=np.linspace(0,1,101)
    for name,fn,decode,empty in [
        ('hierarchical',hierarchical_update,decode_b,bytes(6)),
        ('adaptive',adaptive_update,compact_decode,bytes(6)),
        ('progressive',progressive_update,compact_decode,bytes(6)),
        ('stable_fixed',stable_update,compact_decode,bytes(6)),
        ('distance',lambda p,q:poly_update(p,q,'distance',0j,0.),poly_decode,bytes(2)),
        ('polyline',poly_update,poly_decode,bytes(2))]:
        p=empty
        check(fn(p,[])==p,'Empty initial update')
        for k in range(6):
            q=np.r_[t+.1*k+1j*(1+.09*np.sin(3*t)),t+.1*k+3j,t*.35+2j]
            result=fn(p,q)
            if name=='progressive':
                probe={}
                check(progressive_update(p,q,probe)==result,'Refinement logging changed packet')
                check(probe['base_sha256']==hashlib.sha256(adaptive_update(p,q)).hexdigest(),'Same-parent V89a base differs')
            check(result==fn(p,q) and fn(result,[])==result,'Non-deterministic update')
            z=decode(result)
            check(len(result)<=budget and len(z)>0 and np.isfinite(z).all(),'Budget/geometry')
            check(m.BUDGET==budget,'Budget mutated')
            p=result
        print(name, 'recurrence/determinism/empty/cap passed:',len(p),'bytes')
    tests_b()
    refinement_test(budget)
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

def risk_candidates(parent,cloud,log=None):
    q=np.asarray(cloud,complex).reshape(-1)
    if not len(q):
        if log is not None:log.update(base_bytes=len(parent),final_bytes=len(parent),refinements=0,additions=0,proxy_gain=0.,extra_bytes=0)
        return parent
    check(np.isfinite(q).all(),'Nonfinite observation')
    old=compact_decode(parent)
    _,ox,oy=struct.unpack_from('<Hhh',parent)
    origin=np.array([ox,oy]) if len(old) else np.rint(original_xy(q).mean(0)*100).astype(int)
    # Build fresh chains only, never connect unrelated historical records.
    spectral_update(struct.pack('<H',0),q)
    chains=m.AUDIT_STATE[0]
    candidates=[]
    rejected=0
    splits=0
    sources=[]
    def add(raw,z,source,chain=None):
        candidates.append((raw,z,source))
        sources.append(chain)
    def fit_local(c):
        nonlocal rejected,splits
        tree=cKDTree(original_xy(c))
        for k in range(max(0,min(6,len(c)-2))+1):
            raw,e,_=compact_record(c,k,origin,'combined')
            if raw is None:continue
            packet=struct.pack('<Hhh',1,*origin)+raw
            rms,bow=bounds88c(raw,origin,1.)
            length=float(abs(np.diff(c)).sum())
            if rms>1.5*length+.015:rejected+=1;continue
            z=compact_decode(packet)
            # Dense decoded sampling, symmetric maximum support error.
            a=tree.query(original_xy(z))[0]
            b=cKDTree(original_xy(z)).query(original_xy(c))[0]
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
    for a,b,c in compact_records(parent):
        flag=parent[off];k=flag&15
        size=1+(4 if flag&16 else 2)+(0 if k==15 else (4 if flag&32 else 2)+2*k*(2 if flag&64 else 1))
        raw=parent[off:off+size];off+=size
        add(raw,compact_decode(struct.pack('<Hhh',1,*origin)+raw),'old')
    check(off==len(parent),'Parent parse')
    # Equal total weight for old and fresh occupied cells; greedy marginal
    # coverage per actual byte. All masks are temporary.
    refs=[cells_d(x) for x in (old,q) if len(x)]
    ref=np.concatenate(refs)
    weights=np.concatenate([np.full(len(x),1./len(x)/len(refs)) for x in refs])
    tree=cKDTree(ref)
    masks=[]
    for raw,z,source in candidates:
        hits=tree.query_ball_point(original_xy(z),EPS89)
        masks.append(np.unique([i for h in hits for i in h]).astype(int))
    covered=np.zeros(len(ref),bool);chosen=[];chosen_ids=[];used=6
    remaining=list(range(len(candidates)))
    while remaining:
        best=None
        for i in remaining:
            raw,z,source=candidates[i]
            if used+len(raw)>m.BUDGET:continue
            ids=masks[i];gain=float(weights[ids[~covered[ids]]].sum())
            key=(gain/len(raw),gain,-len(raw),-i)
            if gain>1e-12 and (best is None or key>best[0]):best=(key,i)
        if best is None:break
        i=best[1];remaining.remove(i)
        raw,z,source=candidates[i];chosen.append(raw);chosen_ids.append(i);used+=len(raw);covered[masks[i]]=True
    result=struct.pack('<Hhh',len(chosen),*origin)+b''.join(chosen)
    compact_records(result)
    if log is not None:log.update(rejected=rejected,splits=splits,candidates=len(candidates),selected=len(chosen),gain=float(weights[covered].sum()),base_sha256=hashlib.sha256(result).hexdigest())
    return result,candidates,sources,chosen_ids,ref,weights,origin

# V91b: matched local-support optimization with fixed pose stress scenarios.
# Fixed hypothesis, not fit on any development or test episode.
RISK_RADII=(.0125,.025,.05)
RISK_WEIGHTS=np.array([.4]+[.1]*6)
RISK_MAX_EDITS=8
RISK_MIN_GAIN=1e-5
RISK_NOMINAL_SLACK=.005

def scenario_ref(ref,center,heading):
    # Convert support to inverse-transformed query coordinates. A candidate
    # under pose error becomes center+(z-center-shift)*exp(-i*delta).
    cases=[(0j,0.)]
    for sign in (-1,1):
        cases.append((0j,np.deg2rad(sign*2.)))
        cases.append((sign*.025*np.exp(1j*heading),0.))
        cases.append((sign*.025j*np.exp(1j*heading),0.))
    rr=ref[:,0]+1j*ref[:,1]
    return [original_xy(center+(rr-center)*np.exp(1j*delta)+shift)
            for shift,delta in cases]

def risk_update(parent,cloud,center,heading,robust,log=None):
    q=np.asarray(cloud,complex).reshape(-1)
    if not len(q):
        if log is not None:log.update(base_bytes=len(parent),final_bytes=len(parent),edits=0,options=0,nominal_start=0.,nominal_end=0.,risk_start=0.,risk_end=0.,accepted_gain=0.)
        return parent
    base,candidates,sources,chosen,ref,weights,origin=risk_candidates(parent,q)
    # Exact V89a same-parent coarse packet, with no altered geometry origin.
    # Old records remain immutable. Only fresh, locally supported fits can be refined.
    groups=[len(cells_d(z)) for z in (compact_decode(parent),q) if len(z)]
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
            r,_,_=compact_record(chain,order,origin,'combined')
            if r is None or len(r)+6>m.BUDGET:continue
            if bounds88c(r,origin,1.)[0]>1.5*length+.015:continue
            zz=compact_decode(struct.pack('<Hhh',1,*origin)+r)
            if max(ct.query(original_xy(zz))[0].max(),cKDTree(original_xy(zz)).query(original_xy(chain))[0].max())<=EPS89:
                options.append((idx,r,zz))
    # Shared candidate pool and objective for both arms, differing only in
    # scenario weights. Use exact unique support-cell coverage; precision is
    # point-sampled per record (overlap counted); this is a causal proxy.
    query=scenario_ref(ref,center,heading)
    trees=[cKDTree(x) for x in query]
    cut=groups[0] if len(groups)==2 else len(ref)
    rad=np.asarray(RISK_RADII)
    from dwd_v89a import bits_d
    class Stats:
        def __init__(self,idx,raw,z):
            self.idx,self.raw,self.n=idx,raw,len(z)
            self.mask=[]
            self.hit=np.zeros((7,3),dtype=np.int64)
            xy=original_xy(z); ct=cKDTree(xy)
            for si,(r,rt) in enumerate(zip(query,trees)):
                near=ct.query(r)[0]
                back=rt.query(xy)[0]
                self.mask.extend((bits_d(near[:cut]<=tol),bits_d(near[cut:]<=tol)) for tol in rad)
                self.hit[si]=(back[:,None]<=rad).sum(0)
    stats=[Stats(*op) for op in options]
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
        mask,hit,n=agg(selected)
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
            s=stats[j];mk=merge(other,s.mask)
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
            other=merge(prefix[slot],suffix[slot+1])
            for j,s in enumerate(stats):
                if j!=index and s.idx==old.idx:
                    consider(slot,j,other,hit-old.hit,n-old.n,len(s.raw)-len(old.raw),False)
        if best is None:break
        _,slot,j,cost,val=best
        if slot==len(selected):selected.append(j)
        else:selected[slot]=j
        used+=cost;edits+=1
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

def risk_test(budget):
    m.BUDGET=budget;m.CAP=(budget-2)//4
    t=np.linspace(0,1,81);q=t+.018j*np.sin(np.pi*t)
    r=np.array([[1.,0.],[0.,1.]])
    query=scenario_ref(r,0j,0.)
    check(np.array_equal(query[0],r) and not np.allclose(query[1],r),'Scenario test')
    for robust in (False,True):
        p=bytes(6)
        for k in range(3):
            cloud=q+.15*k
            base,*_=risk_candidates(p,cloud)
            check(base==adaptive_update(p,cloud),'V89a candidate replay')
            log={}
            nxt=risk_update(p,cloud,.1*k+0j,0.,robust,log)
            check(nxt==risk_update(p,cloud,.1*k+0j,0.,robust),'Risk determinism')
            check(risk_update(nxt,[],0j,0.,robust)==nxt,'Empty changed state')
            check(len(nxt)<=budget and len(compact_decode(nxt))>0 and np.isfinite(compact_decode(nxt)).all(),'Risk geometry/cap')
            check(log['accepted_gain']>=-1e-12,'Risk objective regression')
            p=nxt
    print('V91b same-parent V89a, pose scenarios, deterministic recurrence, support and byte checks passed')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for flag,folder in [
        ('reference-v78','v78a_20261219_000949_883210'),
        ('inventory','v79a_inventory_20261219_012540_180299'),
        ('reference-v84','v84a_b256_20261219_130908_606604'),
        ('reference-v87','v87a_fix2_b256_20261219_224625_811024')]:
        ap.add_argument('--'+flag,type=Path,default=Path(folder))
    ap.add_argument('--budget',type=int,choices=[120,128,256,512,720,768,1024],default=512)
    ap.add_argument('--reference-v89',type=Path,help='Full original 256-byte V89a result directory')
    ap.add_argument('--run',type=Path)
    ap.add_argument('--reference-v90b',type=Path,help='Completed same-budget V90b run; required at 512 bytes (default known run)')
    ap.add_argument('--stress',action='store_true',help='Also score fixed pose perturbations at evaluation anchors')
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    check(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==SHA,'Frozen V89a source differs')
    self_test(args.budget)
    risk_test(args.budget)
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
    ref90=args.reference_v90b
    if ref90 is None and args.budget==512:
        ref90=Path('v90b_b512_20261220_210703_421286')
    if ref90 is not None:
        ref90=ref90.resolve()
        p90=json.loads((ref90/'protocol.json').read_text())
        check(p90['status']=='complete' and not p90['smoke'] and p90['packet_limit_bytes']==args.budget
              and Path(p90['reference']).resolve()==rd and Path(p90['reference_v89']).resolve()==ref89,
              'V90b reference mismatch')
        for f,digest in p90['protected_hashes'].items():
            check(Path(f).is_file() and sha(f)==digest,'V90b protected input drift: '+f)
        hashes.update(p90['protected_hashes'])
        for filename in ('protocol.json','packet_bytes.csv','audit_windows.csv','paint_windows.csv'):
            hashes[str(ref90/filename)]=sha(ref90/filename)
    out=Path(f'v91b_b{args.budget}_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    meta=dict(status='running',smoke=args.smoke,packet_limit_bytes=args.budget,reference=str(rd),
        reference_v89=str(ref89),v89a_sha256=SHA,protected_hashes=hashes,
        note='Frozen controls and motion; progressive multiscale refinement on causal support. Geometry cap only; raw history diagnostic excluded. Repeated development layouts, exploratory.',
        hierarchy=dict(max_trials=MAX_TRIALS,max_slots=MAX_SLOTS,max_edits=MAX_EDITS,scales_m=SCALES,guard='same-frame causal support only',prefix='V89a unchanged'),
        refinement=dict(max_order=12,radii_m=list(FINE_RADII),coarse_guard='per-cell recall and packet point precision at 2.5 cm',objective='mean multiscale F1 plus clipped-distance term',minimum_gain=MIN_GAIN))
    meta.update(reference_v90b=str(ref90) if ref90 is not None else None,
        risk=dict(source='V90b exact source derivative',parent_sha256='5d0f9fd0295434545cae2c69e0ae1b8bf8c475be97635f27a8fc93d4ac813ac3',
          hypotheses='zero, +/-2 degree yaw, +/-2.5 cm longitudinal, +/-2.5 cm lateral; centered at current observed pose; not empirical residual estimates',
          scenario_weights=RISK_WEIGHTS.tolist(),radii_m=list(RISK_RADII),nominal_slack=RISK_NOMINAL_SLACK,
          max_edits=RISK_MAX_EDITS,minimum_gain=RISK_MIN_GAIN,precision='point-sampled per record',
          support='previous packet plus current observation only',control='same algorithm and candidates, weight 1 on zero error',
          stress=args.stress,training='none; exploratory repeated development episodes'))
    replay.write_json(out/'protocol.json',meta)
    def predict(t,pos,yaw,cmd,key,u):
        _,i,j,dt=key
        f,move,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,dt,cal)
        check(np.array_equal(u,plan),'Plan drift')
        res=a.predict(motion,f)
        pc=pos[i]+(move+complex(*res[:2]))*np.exp(1j*yaw[i])
        ph=yaw[i]+angle+res[2]
        return pc,ph
    rows=[];packets=[];paint_rows=[];alignment=[];timing=[];adaptive_log=[];progressive_log=[];residual_log=[];risk_logs=[];stress_rows=[]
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
            adaptive=st; progressive=st; hierarchical=st; nominal=st; uncertain=st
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
                        cpu=time.process_time_ns()
                        tic=time.perf_counter_ns()
                        packet=fn(packet)
                        check(len(packet)<=args.budget,'Packet overflow: '+name)
                        timing.append(dict(episode=rr.episode,frame=cursor,arm=name,
                            packet_bytes=len(packet),cpu_ms=(time.process_time_ns()-cpu)/1e6,ms=(time.perf_counter_ns()-tic)/1e6))
                        return packet
                    adaptive=update('adaptive',adaptive,lambda p:adaptive_update(p,cloud,log))
                    residual={}
                    hierarchical=update('hierarchical',hierarchical,lambda p:hierarchical_update(p,cloud,residual))
                    check(unpack_b(hierarchical)[0]==adaptive,'Independent V89a prefix drift')
                    residual_log.append(dict(episode=rr.episode,frame=cursor,**residual))
                    refine_log={}
                    progressive=update('progressive',progressive,lambda p:progressive_update(p,cloud,refine_log))
                    progressive_log.append(dict(episode=rr.episode,frame=cursor,**refine_log))
                    for risk_name,risk_parent in [('nominal',nominal),('uncertain',uncertain)]:
                        risk_log={}
                        packet=update(risk_name,risk_parent,lambda p:risk_update(p,cloud,pos[cursor],yaw[cursor],risk_name=='uncertain',risk_log))
                        risk_logs.append(dict(episode=rr.episode,frame=cursor,arm=risk_name,**risk_log))
                        if risk_name=='nominal':nominal=packet
                        else:uncertain=packet
                    st=update('stable_fixed',st,lambda p:stable_update(p,cloud))
                    poly=update('polyline',poly,lambda p:poly_update(p,cloud))
                    dist=update('distance',dist,lambda p:poly_update(p,cloud,'distance',pos[cursor],yaw[cursor]))
                    adaptive_log.append(dict(episode=rr.episode,frame=cursor,**log))
                    cursor+=1
                info=dict(zip(ids,[rr.episode,road_id,i,j]))
                sizes=dict(stable_bytes=len(st),polyline_bytes=len(poly),distance_bytes=len(dist),adaptive_bytes=len(adaptive),progressive_bytes=len(progressive),hierarchical_bytes=len(hierarchical),nominal_bytes=len(nominal),uncertain_bytes=len(uncertain))
                check(tuple(info.values()) in expected.index,'Unexpected window')
                raw=np.concatenate(history) if history else np.empty(0,complex)
                raw=np.unique(raw)
                packets.append(dict(**info,**sizes,raw_points=len(raw)))
                snap,thin,_=grid(raw)
                arms=dict(raw_history=raw,snap_keep=snap,rounded_history=np.unique(snap))
                probes={}
                for tag,z,offset in [('raw',raw,fixed),('stable',compact_decode(st),fixed),
                                     ('adaptive',compact_decode(adaptive),fixed),
                                     ('hierarchical',decode_b(hierarchical),fixed),
                                     ('progressive',compact_decode(progressive),fixed),
                                     ('nominal',compact_decode(nominal),fixed),
                                     ('uncertain',compact_decode(uncertain),fixed),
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
                if args.stress:
                    scenarios=[('zero',0.,0j,0.)]
                    for sign in (-1,1):
                        scenarios.extend([('yaw_deg',sign*2.,0j,np.deg2rad(sign*2.)),
                            ('long_cm',sign*2.5,sign*.025,0.),('lat_cm',sign*2.5,sign*.025j,0.)])
                    mask=masks['historical_only']
                    for target_name,truth,reps in (
                        ('asphalt',road,{k:arms[k] for k in ARMS}),
                        ('paint',paint,{k:probes[k.removesuffix('_grid')][0] for k in PAINT})):
                        target_geom=h.restrict(h.local(truth,tc,th),mask)
                        for axis,amount,shift,rotation in scenarios:
                            for method,z in reps.items():
                                pred=h.restrict(h.local(z,tc+shift*np.exp(1j*th),th+rotation),mask)
                                stress_rows.append(dict(**info,region='historical_only',target_kind=target_name,
                                    arm=method,pose='controlled',axis=axis,amount=amount,**h.continuous(pred,target_geom)))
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
        new=frame[~frame.arm.str.startswith(('progressive','hierarchical','nominal','uncertain'))].set_index(keys).sort_index()
        old=pd.read_csv(ref89/filename)
        old=old[old.arm.isin(new.index.get_level_values('arm').unique())].set_index(keys).sort_index()
        check(new.index.is_unique and old.index.is_unique,'Duplicate metric keys')
        if args.smoke:old=old.loc[new.index]
        check(new.index.equals(old.index),'Reference metric windows drift')
        if args.budget==256:
            pd.testing.assert_frame_equal(new,old[new.columns],check_dtype=False,rtol=1e-10,atol=1e-10)
        matched_reference[filename]=old.reset_index()
        frame.to_csv(out/filename,index=False)
    if ref90 is not None:
        for frame,filename in [(df,'audit_windows.csv'),(pw,'paint_windows.csv')]:
            old=pd.read_csv(ref90/filename).set_index(keys).sort_index()
            new=frame[~frame.arm.str.startswith(('nominal','uncertain'))].set_index(keys).sort_index()
            check(old.index.is_unique and new.index.is_unique,'V90b duplicate metric indices')
            if args.smoke:old=old.loc[new.index]
            check(old.index.equals(new.index),'V90b control window drift')
            pd.testing.assert_frame_equal(new,old[new.columns],check_dtype=False,rtol=1e-9,atol=1e-9)
        old=pd.read_csv(ref90/'packet_bytes.csv').set_index(ids)
        new=pk.set_index(ids)
        bcols=['stable_bytes','distance_bytes','polyline_bytes','adaptive_bytes','progressive_bytes','hierarchical_bytes']
        pd.testing.assert_frame_equal(new[bcols].sort_index(),old.loc[new.index,bcols].sort_index(),check_dtype=False)
        print('V90b exact original metric and byte replay passed')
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
                    F2p5_pct=wide[arm].mean(),F2p5_256_pct=ref[arm].mean() if arm in ref else np.nan))
                if arm in ref:
                    cross.append(dict(target=target,pose=pose,arm=arm,budget=args.budget,reference_budget=256,
                                      **paired(wide[arm]-ref[arm],args.smoke)))
            for arm in arms[1:]:
                comparisons.append(dict(target=target,pose=pose,arm=arms[0],reference=arm,
                    **paired(wide[arms[0]]-wide[arm],args.smoke)))
    summary=pd.DataFrame(summaries)
    summary.to_csv(out/'budget_summary.csv',index=False)
    comp=pd.DataFrame(comparisons);comp.to_csv(out/'uncertain_paired.csv',index=False)
    pd.DataFrame(cross).to_csv(out/'budget_comparison.csv',index=False)
    pd.DataFrame(alignment).to_csv(out/'alignment_windows.csv',index=False)
    pd.DataFrame(adaptive_log).to_csv(out/'adaptive_frames.csv',index=False)
    prog=pd.DataFrame(progressive_log)
    prog.to_csv(out/'progressive_frames.csv',index=False)
    print('Progressive refinement stats:',prog[['base_bytes','final_bytes','extra_bytes','refinements','additions','proxy_gain']].mean().round(4).to_dict())
    bytecols=bytecols+['progressive_bytes','hierarchical_bytes','nominal_bytes','uncertain_bytes']
    rl=pd.DataFrame(residual_log)
    rl.to_csv(out/'residual_frames.csv',index=False)
    print('V90b mean per frame',rl.mean(numeric_only=True).round(5).to_dict())
    risk_frame=pd.DataFrame(risk_logs)
    risk_frame.to_csv(out/'risk_frames.csv',index=False)
    print('Causal proxy diagnostics (per update; not benchmark F1)')
    print(risk_frame.groupby('arm').mean(numeric_only=True).round(4).to_string())
    if args.stress:
        stress_df=pd.DataFrame(stress_rows)
        stress_df.to_csv(out/'stress_windows.csv',index=False)
        se=pd.concat([h.aggregate(g[fields]).assign(layout=key[0],axis=key[1],amount=key[2])
            for key,g in stress_df.groupby(['layout','axis','amount'])],ignore_index=True)
        se.to_csv(out/'stress_episodes.csv',index=False)
        ss=[]
        for (target,axis,amount),g in se.groupby(['target_kind','axis','amount']):
            wide=g.pivot(index=['layout','episode'],columns='arm',values='F2.5')*100
            new_arm='uncertain' if target=='asphalt' else 'uncertain_grid'
            for arm in wide:
                if arm==new_arm:continue
                ss.append(dict(target=target,axis=axis,amount=amount,arm=new_arm,reference=arm,
                    mean=wide[new_arm].mean(),reference_mean=wide[arm].mean(),**paired(wide[new_arm]-wide[arm],args.smoke)))
        pd.DataFrame(ss).to_csv(out/'stress_paired.csv',index=False)
    tim=pd.DataFrame(timing);tim.to_csv(out/'frame_timing.csv',index=False)
    check(tim.packet_bytes.max()<=args.budget and pk[bytecols].max().max()<=args.budget,'Budget overflow')
    sizes=pk[bytecols].agg(['mean','min','max']).T
    sizes['mean_256']=ref_packets.loc[observed,[k for k in bytecols if k in ref_packets]].mean()
    sizes.to_csv(out/'packet_summary.csv')
    print('Historical F1 at 2.5 cm (%) | equal episode weights')
    print(summary.round(4).to_string(index=False))
    print('Anchor packet bytes');print(sizes.round(2).to_string())
    print('Frame update timing (ms)');print(tim.groupby('arm').ms.agg(['mean','median','max']).round(3).to_string())
    profile=tim.groupby('arm').ms.quantile([.5,.95,.99,1]).unstack()
    profile.columns=['median','p95','p99','max']
    profile.to_csv(out/'latency_ms.csv')
    tim.nlargest(30,'ms').to_csv(out/'slowest_updates.csv',index=False)
    print('Wall time (ms), outliers included');print(profile.round(3).to_string())
    print(comp.round(3).to_string(index=False))
    check(all(sha(f)==digest for f,digest in hashes.items()),'Protected input changed')
    meta.update(status='complete',windows=len(pk),episodes=df.episode.nunique(),
        max_packet_bytes=int(tim.packet_bytes.max()),exact_256_control_replay=(args.budget==256),adaptive_prefix_checked=True,exact_v90b_control_replay=ref90 is not None)
    replay.write_json(out/'protocol.json',meta)
    print('Saved',out.resolve())

if __name__=='__main__':main()
