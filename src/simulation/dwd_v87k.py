"""V87k. Matched error decomposition audit. Diagnostic references are unbounded. No motion retraining or evaluation tuning.
Each arm has one persistent packet. Transient optimizer arrays are excluded.
Run next to the original project scripts and reference directories."""
import argparse, sys, json, inspect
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

def original_xy(z):
    z=np.asarray(z,complex)
    return np.column_stack((z.real,z.imag))

import struct
BUDGET=256
CAP=(BUDGET-2)//4
# Multi-polyline packet: uint16 chain count, uint16 vertex count per chain,
# signed int16 centimetre coordinates. No persistent state outside packet.
# Reconstruct chains from observed samples using a local proximity graph.
LINK=.075
STEP=.0125

def poly_chains(packet):
    check(2<=len(packet)<=BUDGET,'Polyline packet length')
    n=struct.unpack_from('<H',packet)[0]; off=2; chains=[]
    for _ in range(n):
        check(off+2<=len(packet),'Truncated chain header')
        k=struct.unpack_from('<H',packet,off)[0]; off+=2
        check(k>0 and off+4*k<=len(packet),'Invalid chain length')
        a=np.frombuffer(packet,dtype='<i2',count=2*k,offset=off).reshape(-1,2);off+=4*k
        chains.append((a[:,0].astype(float)+1j*a[:,1].astype(float))*.01)
    check(off==len(packet),'Trailing polyline bytes')
    return chains

def poly_decode(packet):
    out=[]
    for z in poly_chains(packet):
        out.append(z[:1])
        for a,b in zip(z[:-1],z[1:]):
            k=max(1,int(np.ceil(abs(b-a)/STEP)))
            out.append(a+(b-a)*np.arange(1,k+1)/k)
    return np.concatenate(out) if out else np.empty(0,complex)

def poly_pack(chains):
    chunks=[struct.pack('<H',len(chains))]
    for z in chains:
        a=np.rint(original_xy(z)*100)
        check(np.isfinite(a).all() and np.all((a>=-32768)&(a<=32767)),'Polyline coordinate overflow')
        chunks.extend([struct.pack('<H',len(a)),a.astype('<i2').tobytes()])
    packet=b''.join(chunks);check(len(packet)<=BUDGET,'Polyline budget exceeded');return packet

def poly_update(packet,cloud,mode="native",start=0j,heading=0.):
    cloud=np.asarray(cloud,complex).reshape(-1)
    if not len(cloud):return packet
    z=np.r_[poly_decode(packet),cloud]; a=np.rint(original_xy(z)*100)
    check(np.isfinite(a).all() and np.all((a>=-32768)&(a<=32767)),'Polyline coordinate overflow')
    a=np.unique(a.astype(np.int32),axis=0);z=(a[:,0]+1j*a[:,1])*.01
    # Greedy disjoint nearest-neighbour chains; never connect across a large gap.
    tree=cKDTree(a); adj=tree.query_ball_point(a,LINK*100); unused=np.ones(len(z),bool);chains=[]
    for i in range(len(z)):
        if not unused[i]:continue
        unused[i]=False; ids=[i];cur=i
        while True:
            cand=[j for j in adj[cur] if unused[j]]
            if not cand:break
            j=min(cand,key=lambda j:(abs(z[j]-z[cur]),j));unused[j]=False;ids.append(j);cur=j
        chains.append(z[ids])
    # Preserve endpoints, then allocate vertices to maximum segment error.
    # If even endpoints do not fit, retain longest observed chains first.
    def relevance(q):
        if mode=='native': return np.ones(len(q))
        if mode=='distance': d=abs(q-start)
        else:
            d=np.full(len(q),np.inf)
            for offset in (-15.,0.,15.):
                u=(q-start)*np.exp(-1j*(heading+np.radians(offset)))
                d=np.minimum(d,abs(u-np.clip(u.real,-1.,0.)))
        return 1.+4.*np.exp(-d/.25)
    chains.sort(key=lambda q:(-float(np.sum(abs(np.diff(q))*relevance(q)[1:])),-len(q),q[0].real,q[0].imag))
    selected=[];used=2
    for q in chains:
        ids=[0] if len(q)==1 else [0,len(q)-1];cost=2+4*len(ids)
        if used+cost<=BUDGET:selected.append((q,ids));used+=cost
    while used+4<=BUDGET:
        best=None
        for ci,(q,ids) in enumerate(selected):
            for l,r in zip(ids[:-1],ids[1:]):
                if r<=l+1:continue
                d=q[r]-q[l];v=q[l+1:r]-q[l]
                err=abs(v-d*np.clip((v*d.conjugate()).real/max(abs(d)**2,1e-30),0,1))
                weighted=err*relevance(q[l+1:r]);j=int(np.argmax(weighted));score=float(weighted[j]);candidate=(score,-ci,-(l+1+j))
                if best is None or candidate>best:best=candidate
        if best is None or best[0]<.005:break
        _,ci,j=best;selected[-ci][1].append(-j);selected[-ci][1].sort();used+=4
    return poly_pack([q[ids] for q,ids in selected])

def poly_test():
    empty=struct.pack('<H',0);check(len(poly_decode(empty))==0,'Empty polyline')
    z=np.r_[np.arange(101)*.01+1j,np.arange(101)*.01+3j]
    p=poly_update(empty,z);q=poly_decode(p)
    check(len(p)<=BUDGET and len(q)>0,'Polyline capacity')
    check(np.all(np.minimum(abs(q.imag-1),abs(q.imag-3))<1e-9),'False bridge')
    check(poly_update(p,[])==p and poly_update(empty,z)==p,'Determinism/empty')
    check(len(poly_chains(p))==2,'Disconnected chains')
    print('Polyline synthetic tests passed')

def action_test():
    empty=struct.pack('<H',0)
    z=np.r_[np.arange(101)*.01-1+.2j,np.arange(101)*.01+2j]
    for mode in ('distance','action'):
        p=poly_update(empty,z,mode,0j,0.)
        check(len(p)<=BUDGET and p==poly_update(empty,z,mode,0j,0.),'Action budget/determinism')
        check(poly_update(p,[],mode)==p,'Action empty stability')
    print('Action/distance packet tests passed')


# Open spectral chains: uint16 count; uint8 harmonic count (255 singleton),
# int16 centimetre complex endpoints and signed complex sine coefficients.
def spectral_eval(rec,t):
    a,b,c=rec
    return a+(b-a)*t+np.sin(np.pi*t[:,None]*np.arange(1,len(c)+1))@c

def spectral_records(packet):
    check(2<=len(packet)<=BUDGET,'Spectral packet size')
    n=struct.unpack_from('<H',packet)[0];off=2;out=[]
    for _ in range(n):
        check(off<len(packet),'Missing spectral header');k=packet[off];off+=1
        m=1 if k==255 else 2+k
        check(off+4*m<=len(packet),'Truncated spectral record')
        a=np.frombuffer(packet,dtype='<i2',count=2*m,offset=off).reshape(-1,2);off+=4*m
        z=(a[:,0]+1j*a[:,1])*.01
        out.append((z[0],z[0] if k==255 else z[1],z[2:]))
    check(off==len(packet),'Trailing spectral bytes');return out

def spectral_decode(packet):
    out=[]
    for a,b,c in spectral_records(packet):
        # Derivative upper bound ensures sampling interval <= STEP.
        bound=abs(b-a)+np.pi*np.sum(np.arange(1,len(c)+1)*abs(c))
        n=max(1,int(np.ceil(bound/STEP)))
        out.append(spectral_eval((a,b,c),np.linspace(0,1,n+1)) if bound else np.array([a]))
    return np.concatenate(out) if out else np.empty(0,complex)

def spectral_fit(q,k):
    if len(q)==1:return bytes([255])+np.rint(original_xy(q)*100).astype('<i2').tobytes(),0.
    t=np.r_[0,np.cumsum(abs(np.diff(q)))];t/=t[-1]
    a,b=q[0],q[-1];A=np.sin(np.pi*t[:,None]*np.arange(1,k+1))
    c=np.linalg.lstsq(A,q-a-(b-a)*t,rcond=1e-6)[0] if k else np.empty(0,complex)
    v=np.rint(original_xy(np.r_[a,b,c])*100)
    if not np.isfinite(v).all() or np.any(v<-32768) or np.any(v>32767):return None,np.inf
    z=(v[:,0]+1j*v[:,1])*.01
    pred=spectral_eval((z[0],z[1],z[2:]),t)
    return bytes([k])+v.astype('<i2').tobytes(),float(np.sum(abs(pred-q)**2))

AUDIT_STATE = None

def spectral_update(packet,cloud):
    global AUDIT_STATE
    if not len(cloud):return packet
    a=np.rint(original_xy(np.r_[spectral_decode(packet),cloud])*100)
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
    selected=[];used=2
    for q in chains:
        rec,err=spectral_fit(q,0)
        if used+len(rec)<=BUDGET:selected.append([q,0,rec,err]);used+=len(rec)
    while used+4<=BUDGET:
        best=None
        for i,(q,k,rec,err) in enumerate(selected):
            if k>=min(12,len(q)-2):continue
            new,e=spectral_fit(q,k+1)
            if new is not None and err-e>1e-10 and (best is None or err-e>best[0]):best=(err-e,i,new,e)
        if best is None:break
        _,i,new,e=best;selected[i][1]+=1;selected[i][2:]=[new,e];used+=4
    result=struct.pack('<H',len(selected))+b''.join(r[2] for r in selected)
    check(len(result)<=BUDGET,'Spectral budget exceeded');AUDIT_STATE=(chains,selected,result);return result

def spectral_test():
    empty=struct.pack('<H',0);t=np.linspace(0,1,101);q=t+.15j*np.sin(np.pi*t)
    rec,e=spectral_fit(q,1);p=struct.pack('<H',1)+rec
    check(e<.01 and len(spectral_decode(p))>50,'Spectral curve test')
    z=np.r_[t+1j,t+3j];p=spectral_update(empty,z);r=spectral_decode(p)
    check(len(p)<=BUDGET and len(r)>0 and np.max(np.minimum(abs(r.imag-1),abs(r.imag-3)))<.011,'Spectral disconnected test')
    check(spectral_update(p,[])==p and spectral_update(empty,z)==p,'Spectral deterministic/empty test')
    print('Spectral packet tests passed')


def compact_records(packet):
    check(6<=len(packet)<=BUDGET,'Compact packet size')
    n,ox,oy=struct.unpack_from('<Hhh',packet); off=6; out=[]
    def read(wide,count):
        nonlocal off
        size=(2 if wide else 1)*count
        check(off+size<=len(packet),'Truncated compact record')
        v=np.frombuffer(packet,dtype='<i2' if wide else 'i1',count=count,offset=off).astype(int);off+=size
        return v
    for _ in range(n):
        check(off<len(packet),'Missing compact header'); flag=packet[off];off+=1;k=flag&15
        check(not flag&128 and (k<=12 or k==15),'Invalid compact flag')
        a=read(flag&16,2)+ (np.array([0,0]) if flag&16 else np.array([ox,oy]))
        b=a if k==15 else read(flag&32,2)+(np.array([0,0]) if flag&32 else a)
        c=read(flag&64,2*k).reshape(-1,2) if k!=15 else np.empty((0,2))
        out.append((complex(*a)*.01,complex(*b)*.01,(c[:,0]+1j*c[:,1])*.01))
    check(off==len(packet),'Trailing compact bytes');return out

def compact_decode(packet):
    out=[]
    for a,b,c in compact_records(packet):
        bound=abs(b-a)+np.pi*np.sum(np.arange(1,len(c)+1)*abs(c))
        out.append(spectral_eval((a,b,c),np.linspace(0,1,max(1,int(np.ceil(bound/STEP)))+1)) if bound else np.array([a]))
    return np.concatenate(out) if out else np.empty(0,complex)

def compact_record(q,k,origin,mode):
    raw,err=spectral_fit(q,k)
    if raw is None:return None,err,0
    v=np.frombuffer(raw,dtype='<i2',offset=1).reshape(-1,2).astype(int)
    flag=15 if len(q)==1 else k; chunks=[]
    def add(value,relative,bit,enabled):
        nonlocal flag
        delta=value-relative
        if enabled and np.all((delta>=-128)&(delta<=127)):
            chunks.append(delta.astype('i1').tobytes())
        else:
            flag|=bit;chunks.append(value.astype('<i2').tobytes())
    add(v[0],origin,16,mode in ('endpoint','combined'))
    if len(q)>1:add(v[1],v[0],32,mode in ('endpoint','combined'))
    header=1+sum(map(len,chunks))
    if len(q)>1:add(v[2:],0,64,mode in ('coefficient','combined'))
    return bytes([flag])+b''.join(chunks),err,header

def compact_encode(chains,mode,origin=None):
    z=np.concatenate(chains); a=np.rint(original_xy(z)*100).astype(int)
    if origin is None: origin=np.rint((a.min(axis=0)+a.max(axis=0))/2).astype(int)
    selected=[];used=6
    for q in chains:
        rec,e,h=compact_record(q,0,origin,mode)
        if used+len(rec)<=BUDGET:selected.append([q,0,rec,e,h]);used+=len(rec)
    while True:
        best=None
        for i,(q,k,rec,e,h) in enumerate(selected):
            if k>=min(12,len(q)-2):continue
            new,err,nh=compact_record(q,k+1,origin,mode)
            if new is None:continue
            cost=len(new)-len(rec)
            if used+cost>BUDGET or e-err<=1e-10:continue
            score=(e-err)/max(1,cost)
            if best is None or score>best[0]:best=(score,i,new,err,nh,cost)
        if best is None:break
        _,i,new,e,h,cost=best;selected[i][1]+=1;selected[i][2:]=[new,e,h];used+=cost
    packet=struct.pack('<Hhh',len(selected),*origin)+b''.join(r[2] for r in selected)
    check(len(packet)==used<=BUDGET,'Compact budget');compact_records(packet)
    return packet,selected


OLD_MODES=('endpoint','coefficient','combined')
MODES=OLD_MODES+('stable',)

def stable_update(packet,cloud):
    # Preserve exact bytes of records not touched by current observations.
    global BUDGET
    cloud=np.asarray(cloud,complex)
    if not len(cloud):return packet
    records=compact_records(packet)
    if not records:return compact_update(packet,cloud,'combined')
    _,ox,oy=struct.unpack_from('<Hhh',packet);origin=np.array([ox,oy]);off=6
    keep=[];affected=[];tree=cKDTree(original_xy(cloud))
    for a,b,c in records:
        flag=packet[off];k=flag&15
        size=1+(4 if flag&16 else 2)+(0 if k==15 else (4 if flag&32 else 2)+2*k*(2 if flag&64 else 1))
        raw=packet[off:off+size];off+=size
        one=struct.pack('<Hhh',1,ox,oy)+raw
        z=compact_decode(one)
        if np.min(tree.query(original_xy(z))[0])<=LINK:affected.append(z)
        else:keep.append((raw,z))
    check(off==len(packet),'Stable record parsing')
    # Reserve at least half the packet for newly observed/affected geometry.
    # Evict shortest protected records first; their geometry remains a fit candidate.
    while keep and sum(len(r) for r,z in keep)> (BUDGET-6)//2:
        i=min(range(len(keep)),key=lambda i:(len(keep[i][1]),i))
        affected.append(keep.pop(i)[1])
    if not keep:return compact_update(packet,cloud,'combined')
    merged=np.concatenate([cloud]+affected)
    spectral_update(struct.pack('<H',0),merged)
    chains=AUDIT_STATE[0]
    limit=BUDGET
    try:
        BUDGET=limit-sum(len(r) for r,z in keep)
        fresh,_=compact_encode(chains,'combined',origin)
    finally:BUDGET=limit
    n=struct.unpack_from('<H',fresh)[0]
    result=struct.pack('<Hhh',n+len(keep),ox,oy)+b''.join(r for r,z in keep)+fresh[6:]
    compact_records(result)
    return result

def compact_update(packet,cloud,mode):
    if mode=='stable':return stable_update(packet,cloud)
    if not len(cloud):return packet
    spectral_update(struct.pack('<H',0),np.r_[compact_decode(packet),cloud])
    chains=AUDIT_STATE[0]
    return compact_encode(chains,mode)[0]

def compact_test():
    empty=struct.pack('<Hhh',0,0,0)
    for mode in MODES:
        p=empty
        for j in range(4):
            q=np.linspace(0,1,101)+1j*(3+j*.03+.1*np.sin(np.linspace(0,3,101)))
            new=compact_update(p,q,mode)
            check(new==compact_update(p,q,mode) and len(new)<=BUDGET,'Compact deterministic budget')
            check(len(compact_decode(new))>0 and compact_update(new,[],mode)==new,'Compact decode/no-op')
            p=new
    print('Compact recurrent synthetic tests passed')

VARIANTS=('utility','coverage','guarded')

def choose(options,limit):
    """Multiple choice knapsack. Each option is (record bytes, utility)."""
    score=np.full(limit+1,-np.inf);score[0]=0.
    trace=[]
    for menu in options:
        nxt=np.full_like(score,-np.inf)
        picks=np.full(limit+1,-1,int)
        for j,(rec,val) in enumerate(menu):
            cost=len(rec)
            if cost>limit:continue
            trial=score[:limit+1-cost]+val
            better=trial>nxt[cost:]
            nxt[cost:][better]=trial[better]
            picks[cost:][better]=j
        trace.append(picks);score=nxt
    b=int(np.argmax(score))
    check(np.isfinite(score[b]),'No feasible packet')
    records=[]
    for menu,picks in zip(reversed(options),reversed(trace)):
        rec=menu[picks[b]][0];b-=len(rec)
        if rec:records.append(rec)
    check(b==0,'Allocation traceback')
    return records[::-1]

def allocate(chains,origin,limit):
    if origin is None:
        xy=np.rint(original_xy(np.concatenate(chains))*100)
        origin=np.rint((xy.min(0)+xy.max(0))/2).astype(int)
    options=[]
    for q in chains:
        menu=[]
        for k in range(1+max(0,min(12,len(q)-2))):
            rec,sse,_=compact_record(q,k,origin,'combined')
            if rec is None:continue
            # Quantized fit error at sampled positions. Bounded proxy, not F1.
            value=len(q)/(1+sse/(len(q)*.025**2))
            menu.append((rec,value))
        options.append(menu)
    if sum(len(m[0][0]) for m in options)>limit-6:
        for m in options:m.append((b'',0.))
    recs=choose(options,limit-6)
    pkt=struct.pack('<Hhh',len(recs),*origin)+b''.join(recs)
    check(len(pkt)<=limit,'Allocation overflow')
    return pkt

def cells(z):
    return len(np.unique(np.rint(original_xy(z)/.025).astype(int),axis=0))

def experiment(packet,cloud,mode):
    # Preserve exact bytes of records not touched by current observations.
    global BUDGET
    cloud=np.asarray(cloud,complex)
    if not len(cloud):return packet
    records=compact_records(packet)
    dp=mode=='utility'
    if not records:
        if not dp:return compact_update(packet,cloud,'combined')
        spectral_update(struct.pack('<H',0),cloud)
        return allocate(AUDIT_STATE[0],None,BUDGET)
    _,ox,oy=struct.unpack_from('<Hhh',packet);origin=np.array([ox,oy]);off=6
    keep=[];affected=[];tree=cKDTree(original_xy(cloud))
    for a,b,c in records:
        flag=packet[off];k=flag&15
        size=1+(4 if flag&16 else 2)+(0 if k==15 else (4 if flag&32 else 2)+2*k*(2 if flag&64 else 1))
        raw=packet[off:off+size];off+=size
        one=struct.pack('<Hhh',1,ox,oy)+raw
        z=compact_decode(one)
        if np.min(tree.query(original_xy(z))[0])<=LINK:affected.append(z)
        else:keep.append((raw,z))
    check(off==len(packet),'Stable record parsing')
    cap=(BUDGET-6)//2
    if mode=='coverage' and keep:
        # Retain disjoint spatial coverage efficiently. Marginal value discounts duplicates.
        cap=3*(BUDGET-6)//4
        remaining=[(raw,z,set(map(tuple,np.rint(original_xy(z)/.025).astype(int)))) for raw,z in keep]
        seen=set();keep=[]
        while remaining:
            i=max(range(len(remaining)),key=lambda j:len(remaining[j][2]-seen)/len(remaining[j][0]))
            raw,z,keys=remaining.pop(i)
            if len(raw)<=cap and keys-seen:
                keep.append((raw,z));cap-=len(raw);seen.update(keys)
            else:affected.append(z)
    else:
        while keep and sum(len(r) for r,z in keep)>cap:
            i=min(range(len(keep)),key=lambda i:(len(keep[i][1]),i))
            affected.append(keep.pop(i)[1])
    if not keep and not dp:return compact_update(packet,cloud,'combined')
    merged=np.concatenate([cloud]+affected) if keep else np.r_[compact_decode(packet),cloud]
    spectral_update(struct.pack('<H',0),merged)
    chains=AUDIT_STATE[0]
    remain=BUDGET-sum(len(r) for r,z in keep)
    if dp:
        fresh=allocate(chains,origin if keep else None,remain)
        if not keep:return fresh
    else:
        limit=BUDGET
        try:
            BUDGET=remain
            fresh,_=compact_encode(chains,'combined',origin)
        finally:BUDGET=limit
    n=struct.unpack_from('<H',fresh)[0]
    result=struct.pack('<Hhh',n+len(keep),ox,oy)+b''.join(r for r,z in keep)+fresh[6:]
    compact_records(result)
    return result

def sample_cells(z):
    """Keep a real point nearest each 2.5 cm cell centre. Scoring only."""
    if not len(z):return np.empty(0,complex)
    xy=original_xy(z)/.025
    keys=np.rint(xy).astype(int)
    order=np.argsort(np.sum((xy-keys)**2,axis=1),kind='stable')
    _,idx=np.unique(keys[order],axis=0,return_index=True)
    return z[order[idx]]

def nearest_dist(x,y):
    if not len(y):return np.full(len(x),np.inf)
    return cKDTree(original_xy(y)).query(original_xy(x))[0]

def score_update(before,cloud,packet):
    # Proxy only. Decoded history may already contain errors.
    prev=sample_cells(compact_decode(before))
    fresh=sample_cells(np.asarray(cloud,complex))
    hist=prev[nearest_dist(prev,cloud)>LINK]
    z=compact_decode(packet)
    old_d=nearest_dist(hist,z)
    new_d=nearest_dist(fresh,z)
    back=nearest_dist(sample_cells(z),np.r_[prev,fresh])
    def fraction(d):
        return float(np.mean(d<=.025+1e-10)) if len(d) else np.nan
    def quality(d):
        return float(np.mean(.7*(d<=.025+1e-10)+.3*np.exp(-d/.025))) if len(d) else np.nan
    q=np.array([quality(d) for d in (old_d,new_d,back)])
    valid=np.isfinite(q)
    utility=np.average(q[valid],weights=np.array([.45,.35,.20])[valid]) if valid.any() else 0.
    return dict(old_cells=len(hist),fresh_cells=len(fresh),old_recall=fraction(old_d),
        fresh_recall=fraction(new_d),support=fraction(back),local_score=utility,
        lost_old_cells=int(np.sum(old_d>.025+1e-10)))

def signatures(packet):
    from collections import Counter
    return Counter((a,b,tuple(c)) for a,b,c in compact_records(packet))

def guard(base,alt):
    # Require a strict local gain and limit regressions on each defined component.
    if alt['local_score']<=base['local_score']+1e-9:return False
    for key in ('old_recall','fresh_recall','support'):
        if np.isfinite(base[key]) and (not np.isfinite(alt[key]) or alt[key]+1e-10<base[key]):
            return False
    return True

def advance(prev,cloud,mode):
    if mode=='stable_fixed':return stable_update(prev,cloud),'stable'
    if mode!='guarded':return experiment(prev,cloud,mode),mode
    base=stable_update(prev,cloud)
    alt=experiment(prev,cloud,'coverage')
    if alt!=base and guard(score_update(prev,cloud,base),score_update(prev,cloud,alt)):
        return alt,'coverage'
    return base,'stable'

def test_guard():
    empty=struct.pack('<Hhh',0,0,0)
    old=stable_update(empty,np.linspace(0,1,60)+0j)
    cloud=np.linspace(0,1,61)+1j
    lost=score_update(old,cloud,stable_update(empty,cloud))
    check(lost['old_recall']==0 and lost['fresh_recall']==1,'Lost history detection')
    kept=score_update(old,cloud,old)
    check(kept['old_recall']==1 and kept['fresh_recall']==0,'Lost fresh detection')
    check(not guard(kept,dict(lost,local_score=1.)),'Component guard')
    check(guard(lost,dict(lost,old_recall=1.,local_score=1.)),'Gain rejected')
    p=old
    for q in [cloud,np.empty(0,complex),cloud+.02j,np.linspace(0,2,61)+3j]:
        new,choice=advance(p,q,'guarded')
        check(advance(p,q,'guarded')==(new,choice) and len(new)<=256,'Selection determinism')
        if not len(q):check(new==p,'Empty update')
        check(score_update(p,q,new)['local_score']+1e-10>=score_update(p,q,stable_update(p,q))['local_score'],'Score regression')
        p=new
    print('V87j historical coverage and update guard tests passed')

def test_allocator():
    # A locally unattractive upgrade can be worth buying in full.
    opt=[[(b'a',1.),(b'bbb',6.)],[(b'x',1.),(b'yy',3.)]]
    check(choose(opt,4)==[b'bbb',b'x'],'Knapsack optimum')
    check(choose([[(b'a',1.),(b'',0.)],[(b'b',3.),(b'',0.)]],1)==[b'b'],'Drop')
    zero=struct.pack('<Hhh',0,0,0)
    for mode in ('coverage','utility'):
        p=zero
        for i in range(4):
            x=np.linspace(0,1,65)
            cloud=np.concatenate([x+1j*(j*.22+i*.03+.05*np.sin(9*x)) for j in range(5)])
            if i%2:cloud+=2
            new=experiment(p,cloud,mode)
            check(new==experiment(p,cloud,mode) and 6<len(new)<=256,'Recurrent packet')
            check(experiment(new,[],mode)==new and np.isfinite(compact_decode(new)).all(),'No-op/decode')
            p=new
    check(BUDGET==256,'Global limit changed')
    print('V87j allocation, recurrence, determinism and byte checks passed')

def float_decode(selected):
    out=[]
    for q,k,*_ in selected:
        if len(q)==1:
            out.append(q.copy());continue
        t=np.r_[0,np.cumsum(abs(np.diff(q)))];t/=t[-1]
        a,b=q[0],q[-1]
        A=np.sin(np.pi*t[:,None]*np.arange(1,k+1))
        c=np.linalg.lstsq(A,q-a-(b-a)*t,rcond=1e-6)[0] if k else np.empty(0,complex)
        bound=abs(b-a)+np.pi*np.sum(np.arange(1,k+1)*abs(c))
        out.append(spectral_eval((a,b,c),np.linspace(0,1,max(1,int(np.ceil(bound/STEP)))+1)))
    return np.concatenate(out) if out else np.empty(0,complex)

def snapshot(history):
    if not len(history):
        return history,history,history,6
    spectral_update(struct.pack('<H',0),history)
    chains=AUDIT_STATE[0]
    packet,selected=compact_encode(chains,'combined')
    return np.concatenate(chains),float_decode(selected),compact_decode(packet),len(packet)

def audit_test():
    q=np.linspace(0,1,101)+.15j*np.sin(np.linspace(0,np.pi,101))
    for z in (np.empty(0,complex),q):
        a,b,c,n=snapshot(z)
        check(n<=256 and all(np.isfinite(x).all() for x in (a,b,c)),'Snapshot invalid')
        check(bool(len(a))==bool(len(z)),'Empty mismatch')
    print('V87k snapshot and floating reference tests passed')

def report(result,out):
    rng=np.random.default_rng(871)
    paired=[]
    for (region,pose),group in result.groupby(['region','pose']):
        wide=group.pivot(index=['layout','episode'],columns='arm',values='F2.5')*100
        check(np.isfinite(wide.to_numpy()).all(),'Missing episode score')
        if region=='historical_only':
            print(pose,'historical F1 at 2.5 cm (%)',wide.mean().round(4).to_dict())
        for layout,g in [('ALL',wide)]+list(wide.groupby(level=0)):
            for name in VARIANTS:
                for ref in ('stable_fixed','distance','polyline'):
                    d=(g[name]-g[ref]).to_numpy()
                    boot=d[rng.integers(len(d),size=(10000,len(d)))].mean(1)
                    paired.append(dict(region=region,pose=pose,layout=layout,arm=name,reference=ref,
                        n=len(d),delta_pp=d.mean(),low95=np.percentile(boot,2.5),high95=np.percentile(boot,97.5),
                        wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum())))
    pd.DataFrame(paired).to_csv(out/'paired.csv',index=False)
    hist=result[result.region=='historical_only']
    table=hist.groupby(['arm','pose'])['F2.5'].mean().unstack()*100
    table.to_csv(out/'historical_pct.csv')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:return
    ax=table[['learned','oracle']].plot.barh(figsize=(9,5),color=['#137b79','#92aac6'])
    ax.set_xlabel('Historical F1 at 2.5 cm (%)')
    ax.set_ylabel('')
    ax.set_title('256-byte memory | %d episodes | oracle uses true pose'%hist.episode.nunique())
    ax.set_xlim(0,100)
    plt.tight_layout();plt.savefig(out/'memory_comparison.png',dpi=180);plt.close()

def main():
    ap=argparse.ArgumentParser(description=__doc__)

    for flag,folder in [
        ('reference-v78','v78a_20261219_000949_883210'),
        ('inventory','v79a_inventory_20261219_012540_180299'),
        ('reference-v84','v84a_b256_20261219_130908_606604'),
        ('reference-v87','v87a_fix2_b256_20261219_224625_811024')]:
        ap.add_argument('--'+flag,type=Path,default=Path(folder))
    ap.add_argument('--budget',type=int,choices=[256],default=256)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--run',type=Path)
    args=ap.parse_args()
    global BUDGET,CAP
    BUDGET=args.budget; CAP=(BUDGET-2)//4
    poly_test();action_test();spectral_test();compact_test();test_allocator();test_guard();audit_test()
    if args.self_test:return
    import torch
    import dwd_v77a as original
    import dwd_v78a as replay
    import dwd_v76b as h
    a,b,v,w,D=h.a,h.b,h.v,h.w,h.D
    sha=replay.sha
    D.LIMIT=BUDGET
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
    out=Path('v87k_b256_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    meta=dict(status='running',smoke=args.smoke,packet_limit_bytes=256,reference=str(rd),
              protected_hashes=hashes,primary='matched diagnostic contrasts, historical F2.5 episode mean',
              note='Exploratory repeated layouts. Fixed heuristics without training or tuning. Oracle is diagnostic. Bootstrap conditional on observed episodes. Packet cap excludes predictor and telemetry.')
    replay.write_json(out/'protocol.json',meta)
    def predict(t,pos,yaw,cmd,key,u):
        _,i,j,dt=key
        f,move,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,dt,cal)
        check(np.array_equal(u,plan),'Plan drift')
        res=a.predict(motion,f)
        pc=pos[i]+(move+complex(*res[:2]))*np.exp(1j*yaw[i])
        ph=yaw[i]+angle+res[2]
        return pc,ph
    updates=[]
    rows=[];packets=[];errors=[]
    names={'stable_fixed':'stable_bytes','distance':'distance_bytes','polyline':'polyline_bytes'}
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
            cursor=0
            st=struct.pack('<Hhh',0,0,0)
            history=[]
            dist=poly=struct.pack('<H',0)
            for x,u,y,_,key in (data[:1] if args.smoke else data):
                sig,i,j,dt=key
                check(sig==r.sha256 and cursor<=i<j,'Window mismatch')
                while cursor<i:
                    cloud=np.asarray(clouds[cursor],complex)
                    import time
                    history.append(cloud.copy())
                    st=stable_update(st,cloud)
                    poly=poly_update(poly,cloud)
                    dist=poly_update(dist,cloud,'distance',pos[cursor],yaw[cursor])
                    check(max(map(len,[st,poly,dist]))<=256,'Packet overflow')
                    cursor+=1
                info=dict(zip(ids,[rr.episode,road_id,i,j]))
                sizes=dict(stable_bytes=len(st),polyline_bytes=len(poly),distance_bytes=len(dist))
                check(all(expected.loc[tuple(info.values()),k]==val0 for k,val0 in sizes.items()),'V87a byte drift')
                raw=np.concatenate(history) if history else np.empty(0,complex)
                raw=np.unique(raw)
                rounded,flt,single,nbytes=snapshot(raw)
                packets.append(dict(**info,**sizes,single_bytes=nbytes,raw_points=len(raw)))
                arms={}
                for name,z,offset in [('stable_fixed',compact_decode(st),fixed),('distance',poly_decode(dist),fits['distance'][0]),('polyline',poly_decode(poly),fits['polyline'][0])]:
                    arms[name]=z+offset*original.features(z,pos[i])[1]
                arms.update(raw_history=raw,rounded_history=rounded,single_float=flt,single_quantized=single,stable_raw=compact_decode(st))
                pc,ph=predict(t,pos,yaw,cmd,key,u)
                tc,th=pos[j],yaw[j]
                poses=dict(learned=(pc,ph),oracle=(tc,th))
                masks={k:z[0] for k,z in b.region_masks(torch.from_numpy(x[None]),(y[2]>0)[None]).items()}
                for reg in h.REGIONS:
                    mask=masks[reg]
                    ref=h.restrict(h.local(road,tc,th),mask)
                    for pose,(center,angle) in poses.items():
                        for name,z in arms.items():
                            pred=h.restrict(h.local(z,center,angle),mask)
                            rows.append(dict(**info,region=reg,target_kind='perimeter',arm=name,pose=pose,
                                             decoded_count=len(z),**h.continuous(pred,ref)))
            print(rr.episode,min(len(data),1) if args.smoke else len(data),flush=True)
    check(bool(rows),'No eligible evaluation windows')
    df=pd.DataFrame(rows)
    keys=ids+['region','target_kind','arm','pose']
    old=pd.read_csv(rd/'audit_windows.csv')
    old=old[old.arm.isin(names)].set_index(keys).sort_index()
    new=df[df.arm.isin(names)].set_index(keys).sort_index()
    check(old.index.is_unique and new.index.is_unique,'Duplicate keys')
    if args.smoke:old=old.loc[new.index]
    pd.testing.assert_frame_equal(new,old[new.columns],check_dtype=False,rtol=1e-10,atol=1e-10)
    check(all(sha(f)==digest for f,digest in hashes.items()),'Protected input changed')
    print('V87a matched metrics and packet length replay passed',flush=True)
    df.to_csv(out/'audit_windows.csv',index=False)
    pd.DataFrame(packets).to_csv(out/'packet_bytes.csv',index=False)
    fields=['episode','region','arm','pose','target_kind','nx','ny','d20_sum','e20_sum']+[p+str(tol) for tol in h.TOLS for p in ('px','ry')]
    result=pd.concat([h.aggregate(g[fields]).assign(layout=k) for k,g in df.groupby('layout')],ignore_index=True)
    result.to_csv(out/'audit_episodes.csv',index=False)
    result.groupby(['layout','pose','region','arm'])[['F1.25','F2.5','F5','F10']].mean().to_csv(out/'audit_summary.csv')
    hist=result[result.region=='historical_only']
    table=hist.groupby(['arm','pose'])['F2.5'].mean().unstack()*100
    table.to_csv(out/'historical_pct.csv');print(table.round(4).to_string())
    rng=np.random.default_rng(872)
    contrasts=[('rounded_history','raw_history'),('single_float','rounded_history'),('single_quantized','single_float'),('stable_raw','single_quantized'),('stable_fixed','stable_raw')]
    paired=[]
    for pose,g in hist.groupby('pose'):
        wide=g.pivot(index=['layout','episode'],columns='arm',values='F2.5')*100
        for arm,ref in contrasts:
            d=(wide[arm]-wide[ref]).to_numpy();boot=d[rng.integers(len(d),size=(10000,len(d)))].mean(1)
            paired.append(dict(pose=pose,arm=arm,reference=ref,n=len(d),delta_pp=d.mean(),low95=np.percentile(boot,2.5),high95=np.percentile(boot,97.5)))
    for arm,g in hist.groupby('arm'):
        wide=g.pivot(index=['layout','episode'],columns='pose',values='F2.5')*100
        d=(wide.learned-wide.oracle).to_numpy();boot=d[rng.integers(len(d),size=(10000,len(d)))].mean(1)
        paired.append(dict(pose='learned_minus_oracle',arm=arm,reference=arm,n=len(d),delta_pp=d.mean(),low95=np.percentile(boot,2.5),high95=np.percentile(boot,97.5)))
    pd.DataFrame(paired).to_csv(out/'paired.csv',index=False)
    print(pd.DataFrame(paired).round(4).to_string(index=False))
    meta.update(status='complete',windows=len(packets),episodes=df.episode.nunique())
    replay.write_json(out/'protocol.json',meta)
    print('Saved',out.resolve())

if __name__=='__main__':main()
