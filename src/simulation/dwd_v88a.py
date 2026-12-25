"""V88a. Train-only neural selection of Stable or guarded coefficient refinement.
Windows CMD from the original project directory
  python dwd_v88a.py --budget 256 --self-test
  python dwd_v88a.py --budget 256 --smoke
  python dwd_v88a.py --budget 256
Smoke uses abbreviated training and one window per layout. Full runs retrain
from scratch with a fixed seed. Geometry cap excludes model and workspace.
The original V76b, V77a, V78a modules and their dependencies are required.
 Secondary boundary paint audit. Matched error decomposition audit. Diagnostic references are unbounded. No motion retraining or evaluation tuning.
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


def persistent_update(packet,cloud):
    """Conservative correspondence: preserve supported records, absorb only
    observations within 1 cm of their sampled curve. No extra persistent state."""
    global BUDGET
    cloud=np.asarray(cloud,complex)
    if not len(cloud): return packet
    recs=compact_records(packet)
    if not recs:return stable_update(packet,cloud)
    _,ox,oy=struct.unpack_from('<Hhh',packet)
    off=6; records=[]
    for a,b,c in recs:
        flag=packet[off];k=flag&15
        size=1+(4 if flag&16 else 2)+(0 if k==15 else (4 if flag&32 else 2)+2*k*(2 if flag&64 else 1))
        raw=packet[off:off+size];off+=size
        z=compact_decode(struct.pack('<Hhh',1,ox,oy)+raw)
        dd,ix=cKDTree(original_xy(z)).query(original_xy(cloud))
        hit=dd<=.01
        # Require multiple distinct positions along a curve, not a point contact.
        matched=len(z)>=3 and hit.sum()>=3 and len(np.unique(ix[hit]))>=3
        records.append((raw,z,hit,matched))
    check(off==len(packet),'Correspondence parse')
    # Keep at most half of available payload, same reserve as stable baseline.
    order=sorted(range(len(records)),key=lambda i:(-int(records[i][2].sum()),i))
    chosen=[];used=0
    for i in order:
        raw,z,hit,matched=records[i]
        if matched and used+len(raw)<=(BUDGET-6)//2:
            chosen.append(i);used+=len(raw)
    if not chosen:return stable_update(packet,cloud)
    covered=np.zeros(len(cloud),bool)
    for i in chosen:covered|=records[i][2]
    residual=cloud[~covered]
    if not len(residual):return packet
    # Preserve untouched records when affordable; affected and evicted records
    # remain candidates for the ordinary spectral fitter.
    keep=list(chosen); affected=[]
    tree=cKDTree(original_xy(residual))
    for i,(raw,z,hit,matched) in enumerate(records):
        if i in chosen:continue
        if tree.query(original_xy(z))[0].min()>LINK and used+len(raw)<=(BUDGET-6)//2:
            keep.append(i);used+=len(raw)
        else:affected.append(z)
    merged=np.concatenate([residual]+affected)
    spectral_update(struct.pack('<H',0),merged)
    chains=AUDIT_STATE[0]
    limit=BUDGET
    try:
        BUDGET=limit-used
        fresh,_=compact_encode(chains,'combined',np.array([ox,oy]))
    finally:BUDGET=limit
    n=struct.unpack_from('<H',fresh)[0]
    result=struct.pack('<Hhh',n+len(keep),ox,oy)+b''.join(records[i][0] for i in keep)+fresh[6:]
    compact_records(result)
    return result

def persistent_test():
    p=struct.pack('<Hhh',0,0,0)
    q=np.linspace(0,.5,101)+0j
    p=persistent_update(p,q)
    z=compact_decode(p)
    check(persistent_update(p,[])==p,'Empty update')
    check(persistent_update(p,z)==p,'Exact reobservation should preserve packet')
    r=np.r_[z,np.linspace(.51,.8,30)+0j]
    n=persistent_update(p,r)
    check(n==persistent_update(p,r) and len(n)<=256,'Persistent deterministic budget')
    print('Persistent correspondence tests passed')

def refine(packet,cloud,previous=()):
    """One discrete coordinate step per supported record. Fixed endpoints and byte widths."""
    cloud=np.asarray(cloud,complex)
    recs=compact_records(packet)
    if not recs or not len(cloud):return packet,0
    decoded=compact_decode(packet)
    distances,ids=cKDTree(original_xy(decoded)).query(original_xy(cloud))
    support=np.r_[cloud,np.asarray(previous,complex)]
    gap,near=cKDTree(original_xy(support)).query(original_xy(decoded))
    back=(support[near]-decoded)*np.minimum(1.,.025/np.maximum(gap,1e-9))
    buf=bytearray(packet)
    off=6
    start=changed=0
    for a,b,c in recs:
        flag=packet[off]
        k=len(c)
        off+=1+(4 if flag&16 else 2)+(0 if flag&15==15 else (4 if flag&32 else 2))
        dtype=np.dtype('<i2' if flag&64 else 'i1')
        coeff=np.frombuffer(buf,dtype=dtype,count=2*k,offset=off)
        off+=coeff.nbytes
        bound=abs(b-a)+np.pi*np.sum(np.arange(1,k+1)*abs(c))
        n=max(1,int(np.ceil(bound/STEP)))+1 if bound else 1
        begin=start
        start+=n
        if not k:continue
        sel=(ids>=begin)&(ids<start)&(distances<=.025)
        ix=ids[sel]-begin
        if len(ix)<4:continue
        counts=np.bincount(ix,minlength=n)
        seen=counts>0
        if seen.sum()<4:continue
        # Give each supported curve sample equal weight, even at dense observations.
        residual=np.zeros(n,complex)
        np.add.at(residual,ix,cloud[sel]-decoded[ids[sel]])
        residual/=counts.clip(min=1)
        basis=.01*np.sin(np.pi*np.linspace(0,1,n)[:,None]*np.arange(1,k+1))
        # Squared residual reduction in metres squared. Also pull decoded samples toward the union of prior and fresh geometry.
        cost=(basis*basis).T@np.where(seen,2.15,1.25)
        cross=2*basis.T@(residual+back[begin:start])
        grad=np.column_stack((cross.real,cross.imag)).ravel()
        gain=abs(grad)-np.repeat(cost,2)
        step=np.sign(grad).astype(int)
        proposed=coeff.astype(int)+step
        lim=np.iinfo(dtype)
        gain[(proposed<lim.min)|(proposed>lim.max)]=-np.inf
        j=int(gain.argmax())
        if gain[j]>1e-10:
            coeff[j]=proposed[j]
            changed+=1
    check(off==len(packet) and start==len(decoded),'Direct record mismatch')
    return bytes(buf),changed

def direct_update(packet,cloud):
    base=stable_update(packet,cloud)
    return guard88(packet,cloud,base)

def guard88(packet,cloud,base):
    candidate,count=refine(base,cloud,compact_decode(packet))
    if not count:return base,0,0
    # Guard the serialized candidate on this frame and the previous packet only.
    trees=[cKDTree(original_xy(compact_decode(p))) for p in (base,candidate)]
    for old,q in enumerate((cloud,compact_decode(packet))):
        if not len(q):continue
        d,e=[tree.query(original_xy(q))[0] for tree in trees]
        if (e<=.025).sum()<(d<=.025).sum():return base,count,0
        if np.minimum(e,.05).mean()>np.minimum(d,.05).mean()+(.0005 if old else .0001):
            return base,count,0
    support=cKDTree(original_xy(np.r_[cloud,compact_decode(packet)]))
    before,after=[np.minimum(support.query(tree.data)[0],.05).mean() for tree in trees]
    if after>=before:return base,count,0
    return candidate,count,count

def direct_test():
    p=struct.pack('<HhhBbbbbbb',1,0,0,1,0,0,100,0,0,5)
    t=np.linspace(0,1,121)
    q=t+.06j*np.sin(np.pi*t)
    r,k=refine(p,q)
    check(k==1 and r==p[:-1]+bytes([6]),'Expected one harmonic correction')
    check(refine(p,q+5j)==(p,0),'Unrelated cloud')
    check(direct_update(p,[])[0]==p,'Empty frame changed state')
    z=struct.pack('<Hhh',0,0,0)
    for x in (q,q+.01j,q[::2],q+2j):
        y=direct_update(z,x)
        check(y==direct_update(z,x) and len(y[0])<=256,'Direct recurrence')
        z=y[0]
    print('V87m direct coefficient and budget tests passed')

def grid(z):
    keys=np.rint(original_xy(z)*100).astype(np.int64)
    snap=(keys[:,0]+1j*keys[:,1])*.01
    order=np.argsort(abs(z-snap),kind='stable')
    _,idx,inv=np.unique(keys[order],axis=0,return_index=True,return_inverse=True)
    lookup=np.empty(len(z),int);lookup[order]=inv.ravel()
    return snap,z[order[idx]],lookup

def diagnostics(z,center,road_tree,road,norm,pc,ph,tc,th,mask,h):
    if not len(z):return dict(points=0)
    d,ids=road_tree.query(original_xy(z))
    projected=(road[ids]-z)*norm.conj()
    valid=abs(norm)>.5
    true=h.local(z,tc,th)
    check(np.allclose(world(true,tc,th),z,atol=1e-8,rtol=0),'Pose round trip')
    # Same prediction points and reference under both poses, chosen at true pose.
    a=h.restrict(true,mask)
    ref=h.restrict(h.local(road,tc,th),mask)
    b=h.local(world(a,tc,th),pc,ph)
    moving=h.restrict(h.local(z,pc,ph),mask)
    def hits(q):
        if not len(q) or not len(ref):return np.nan
        return 100*np.mean(h.nearest(q,ref)<=2.5+1e-10)
    return dict(points=len(z),world_median_cm=100*np.median(d),
        world_p90_cm=100*np.percentile(d,90),valid_normals=int(valid.sum()),
        signed_to_road_cm=100*np.median(projected.real[valid]) if valid.any() else np.nan,
        abs_tangent_cm=100*np.median(abs(projected.imag[valid])) if valid.any() else np.nan,
        world_within_2cm=100*np.mean(d<=.02),world_within_2p5cm=100*np.mean(d<=.025+1e-12),
        world_within_3cm=100*np.mean(d<=.03),true_mask_points=len(a),pred_mask_points=len(moving),
        true_hits_pct=hits(a),pred_same_points_pct=hits(b),pred_recropped_pct=hits(moving))

def alignment_test():
    z=np.array([.004j,.001j,.009j])
    snap,s,idx=grid(z)
    check(len(s)==2 and len(snap)==3 and np.allclose(grid(s)[0][idx],snap),'Cell membership')
    check(len(grid(z[:0])[1])==0,'Empty grid')
    check(np.allclose(world(local(z,2j,.5),2j,.5),z),'Round trip')
    print('V87k2 cell membership and pose checks passed')

def summarize(hist,diag,out):
    diag.to_csv(out/'alignment_windows.csv',index=False)
    by=diag.groupby(['layout','episode','arm']).mean(numeric_only=True)
    by.to_csv(out/'alignment_episodes.csv')
    summary=by.groupby('arm').mean()
    summary.to_csv(out/'alignment_summary.csv')
    print('World distances and historical prediction hit rates (window means then episode means)')
    print(summary.round(3).T.to_string())
    wide=hist.pivot(index=['layout','episode'],columns=['arm','pose'],values='F2.5')*100
    rng=np.random.default_rng(872)
    pairs=[]
    for pose in ['oracle','learned']:
        for aa,bb in [('snap_keep','raw_history'),('rounded_history','snap_keep'),('raw_grid','raw_history'),
                      ('rounded_history','raw_grid'),('raw_common','raw_grid'),('stable_common','stable_grid'),
                      ('distance_common','distance_grid'),('polyline_common','polyline_grid'),
                      ('stable_common','raw_common'),('stable_common','distance_common'),
                      ('direct','stable_fixed'),('direct','distance'),('direct','polyline'),('direct','persistent'),('persistent','stable_fixed'),('persistent','distance'),('persistent','polyline'),('stable_fixed','stable_raw'),('distance','distance_raw'),('polyline','polyline_raw')]:
            delta=(wide[aa,pose]-wide[bb,pose]).dropna().to_numpy()
            if not len(delta):continue
            boot=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1) if len(delta)>=5 else [np.nan]
            pairs.append(dict(pose=pose,arm=aa,reference=bb,n=len(delta),delta_pp=delta.mean(),
                low95=np.percentile(boot,2.5),high95=np.percentile(boot,97.5),wins=int((delta>0).sum())))
    pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:return
    table=wide.mean().unstack().loc[['neural','rule','direct','stable_fixed','distance','polyline','raw_history','snap_keep','rounded_history','raw_grid','raw_common','stable_grid','stable_common','distance_grid','distance_common','polyline_grid','polyline_common']]
    ax=table.plot.barh(figsize=(10,6),color=['#177873','#ea9344'])
    ax.set(xlabel='Historical F1 at 2.5 cm (%)',xlim=(0,100),ylabel='',title='Alignment audit | %d episodes'%len(wide))
    plt.tight_layout();plt.savefig(out/'alignment.png',dpi=180);plt.close()

def triangles(g):
    parts=[]
    for s in g['surfaces']:
        if s.get('layer')!='paint' or 'road boundary' not in str(s.get('label','')).lower():
            continue
        v=np.asarray(s['vertices_xyz_m'],float).reshape(-1,3)[:,:2]
        ix=s.get('triangle_indices')
        if ix is not None and len(ix):
            ix=np.asarray(ix,int).reshape(-1,3)
            check(ix.min()>=0 and ix.max()<len(v),'Invalid paint indices')
            parts.append(v[ix])
        else:
            parts.append(v.reshape(-1,3,2))
    check(bool(parts),'No road boundary paint surfaces')
    t=np.concatenate(parts)
    check(np.isfinite(t).all(),'Nonfinite paint')
    return t

def raster(tris,step=.004):
    # Intersect horizontal scan lines with each triangle on a fixed world grid.
    runs=[]
    for tri in tris/step:
        y=np.arange(np.ceil(tri[:,1].min()),np.ceil(tri[:,1].max()),dtype=int)
        if not len(y): continue
        lo=np.full(len(y),np.inf)
        hi=-lo
        for a,b in zip(tri,tri[[1,2,0]]):
            if a[1]==b[1]: continue
            ok=(y>=min(a[1],b[1]))&(y<max(a[1],b[1]))
            x=a[0]+(y[ok]-a[1])*(b[0]-a[0])/(b[1]-a[1])
            lo[ok]=np.minimum(lo[ok],x)
            hi[ok]=np.maximum(hi[ok],x)
        check(np.isfinite(lo).all(),'Invalid scan')
        left=np.ceil(lo-1e-9).astype(int)
        count=np.floor(hi+1e-9).astype(int)-left+1
        idx=np.repeat(np.arange(len(y)),count)
        xx=left[idx]+np.arange(len(idx))-(count.cumsum()-count)[idx]
        if len(idx): runs.append(xx+1j*y[idx])
    check(bool(runs),'Empty paint grid')
    return np.unique(np.concatenate(runs))*step

def paint_test():
    g={'surfaces':[dict(layer='paint',label='yellow road boundary',
        vertices_xyz_m=[0,0,0, .04,0,0, .04,.04,0, 0,.04,0],
        triangle_indices=[0,1,2,0,2,3])]}
    t=triangles(g)
    z=raster(t)
    check(len(z)==110 and np.array_equal(z,raster(t[:,::-1])),'Paint grid mismatch')
    print('Paint mesh and grid tests passed')

def zipcheck(path):
    from zipfile import ZipFile
    with ZipFile(path) as f:
        gs=[p for p in f.namelist() if 'geometry/road_' in p and p.endswith('.json')]
        cs=[p for p in f.namelist() if p.endswith('image-samples.csv')]
        check(len(gs)==len(cs)==1,'Expected one road geometry and one image-samples.csv')
        g=json.loads(f.read(gs[0]).decode('utf-8-sig'))
        paint=raster(triangles(g))
        with f.open(cs[0]) as src:
            d=pd.read_csv(src,usecols=['region_label','world_x_m','world_z_m'])
    d=d[d.region_label.str.contains('road boundary',case=False,na=False)]
    check(len(d)>0,'Missing boundary samples')
    tree=cKDTree(original_xy(paint))
    print('Geometry coordinates',g.get('coordinate_frame'))
    check('-Three.js z' in str(g.get('coordinate_frame')),'Verify coordinate convention')
    q=np.c_[d.world_x_m,-d.world_z_m]
    check(np.isfinite(q).all(),'Invalid world points')
    dist=tree.query(q)[0]*100
    print('Boundary samples',len(dist),'within 5 mm of sampled paint',int((dist<=.5).sum()))
    print('Median to paint grid (cm)',round(np.median(dist),4))
    parts=[]
    for line in g['boundaries']:
        if line['kind']!='perimeter': continue
        z=np.asarray(line['polyline_xyz_m'],float).reshape(-1,3)[:,:2]
        if line['closed']: z=np.vstack([z,z[0]])
        for a,b in zip(z,z[1:]):
            n=max(1,int(np.ceil(np.linalg.norm(b-a)/.001)))
            parts.append(np.linspace(a,b,n+1))
    check(bool(parts),'Missing road perimeter')
    edge=cKDTree(np.concatenate(parts)).query(q)[0]*100
    print('Median to perimeter (cm)',round(np.median(edge),4),'within 2.5 cm',int((edge<=2.5).sum()))


from time import perf_counter_ns as clock
FEATURES = ['packet_bytes','records','harmonics','energy','old_count','fresh_count','edits',
            'fresh_mm','history_mm','support_mm','fresh_gain_mm','history_gain_mm',
            'support_gain_mm','fresh_recall_gain','history_recall_gain','support_precision_gain']
SEED=88

def pair88(p,q):
    # Same serialized parent and observations for both actions.
    s=stable_update(p,q)
    d,_,accepted=guard88(p,q,s)
    check(len(s)==len(d)<=256,'Unmatched candidate budget')
    return s,d,accepted

def describe88(p,q,s,d,k):
    old=compact_decode(p)
    support=cKDTree(original_xy(np.r_[q,old]))
    def measures(packet):
        z=compact_decode(packet)
        tree=cKDTree(original_xy(z))
        ds=[tree.query(original_xy(u))[0] if len(u) else np.zeros(1) for u in (q,old)]
        ds.append(support.query(original_xy(z))[0])
        return np.array([np.minimum(x,.05).mean()*1000 for x in ds]+[np.mean(x<=.025) for x in ds])
    a,b=measures(s),measures(d)
    rec=compact_records(s)
    x=np.r_[len(s),len(rec),sum(len(c) for _,_,c in rec),sum(float(abs(c).sum()) for _,_,c in rec),
            len(old),len(q),k,a[:3],a[:3]-b[:3],b[3:]-a[3:]].astype('f')
    check(x.shape==(16,) and np.isfinite(x).all(),'Nonfinite controller features')
    return x

def score88(p,ref):
    z=grid(compact_decode(p))[1]
    if not len(z) or not len(ref):return 0.
    a=cKDTree(original_xy(z)).query(original_xy(ref))[0]
    b=cKDTree(original_xy(ref)).query(original_xy(z))[0]
    # Training proxy: symmetric history F1 and a small continuous tie breaker.
    r,pr=np.mean(a<=.025),np.mean(b<=.025)
    return 2*r*pr/max(r+pr,1e-12)-.5*(np.minimum(a,.05).mean()+np.minimum(b,.05).mean())

def examples88(clouds,n,episode):
    # Teacher trajectory follows Stable. Only the label branch accesses raw
    # history and the next training observation. Never used in deployment.
    p=bytes(6)
    hist=np.empty(0,complex)
    for i in range(n):
        q=np.asarray(clouds[i],complex)
        s,d,k=pair88(p,q)
        hist=grid(np.r_[hist,q])[1]
        if s!=d:
            x=describe88(p,q,s,d,k)
            gain=score88(d,hist)-score88(s,hist)
            if i+1<n:
                future=np.asarray(clouds[i+1],complex)
                ref=grid(np.r_[hist,future])[1]
                gain=.5*(gain+score88(stable_update(d,future),ref)-score88(stable_update(s,future),ref))
            yield dict(sha256=episode,frame=i,gain=float(gain),**dict(zip(FEATURES,x)))
        p=s

def forward88(m,x):
    z=np.clip((x-m['mean'])/m['std'],-6,6)
    a=np.maximum(z@m['W1']+m['b1'],0)
    b=np.maximum(a@m['W2']+m['b2'],0)
    return z,a,b,b@m['W3']+m['b3']

def fit88(df,epochs):
    check(len(df)>0,'No eligible training decisions. Try full training if running smoke.')
    X=df[FEATURES].to_numpy(dtype='f')
    g=df.gain.to_numpy(float)
    check(np.isfinite(X).all() and np.isfinite(g).all(),'Invalid training examples')
    Y=np.eye(2,dtype='f')[(g>0).astype(int)]
    # Weight decisions by utility magnitude, normalize within each episode.
    weights=pd.Series(np.clip(abs(g)*100,.01,3),index=df.index)
    weights=(weights/weights.groupby(df.sha256).transform('sum')).to_numpy('f')
    weights/=weights.sum()
    rng=np.random.default_rng(SEED)
    m=dict(mean=X.mean(0),std=np.maximum(X.std(0),1e-6))
    for i,(a,b) in enumerate([(16,32),(32,16),(16,2)],1):
        m['W'+str(i)]=(rng.normal(size=(a,b))*np.sqrt(2/a)).astype('f')
        m['b'+str(i)]=np.zeros(b,'f')
    avg,sq={},{}
    losses=[]
    for t in range(1,epochs+1):
        z,a,b,h=forward88(m,X)
        prob=np.exp(h-h.max(1,keepdims=True))
        prob/=prob.sum(1,keepdims=True)
        losses.append(float(-weights@(Y*np.log(prob.clip(1e-20))).sum(1)))
        dh=(prob-Y)*weights[:,None]
        db=(dh@m['W3'].T)*(b>0)
        da=(db@m['W2'].T)*(a>0)
        for i,(inp,der) in enumerate(((z,da),(a,db),(b,dh)),1):
            for name,grad in [('W'+str(i),inp.T@der),('b'+str(i),der.sum(0))]:
                avg[name]=.9*avg.get(name,0)+.1*grad
                sq[name]=.999*sq.get(name,0)+.001*grad**2
                m[name]-=.003*(avg[name]/(1-.9**t)/(np.sqrt(sq[name]/(1-.999**t))+1e-8)+.0001*m[name])
    check(all(np.isfinite(v).all() for v in m.values()),'Training diverged')
    return m,losses

def step88(p,q,m):
    tick=clock()
    s,d,k=pair88(p,q)
    us=np.nan
    take=False
    if s!=d:
        x=describe88(p,q,s,d,k)
        if m is None:
            # Matched heuristic: accept only if no mean distance gets worse.
            take=bool(np.all(x[10:13]>=0))
        else:
            start=clock()
            logits=forward88(m,x)[-1]
            take=bool(logits[1]>logits[0])
            us=(clock()-start)/1000
    result=d if take else s
    return result,dict(choice_available=s!=d,corrected=take,mlp_us=us,
                       total_ms=(clock()-tick)/1e6,packet_bytes=len(result))

def train88(train,h,cal,sha,out,smoke,protected):
    examples=[]
    manifest=[]
    for r in train.sort_values('sha256').itertuples(index=False):
        ep=Path(r.path)
        check(r.role=='train' and sha(ep/'data.csv')==r.sha256,'Training identity drift')
        windows=[z[4] for z in h.b.a.read(r,cal) if z[4][3]==2.]
        check(all(k[0]==r.sha256 and k[1]<k[2] for k in windows),'Training window identity')
        n=max([k[1] for k in windows],default=0)
        if smoke:n=min(n,40)
        before=len(examples)
        if n:
            d,t,*_=h.v.telemetry(r)
            idx=h.v.load(ep/'world_model/index.json')
            records={h.v.key(z['image']):z for z in idx['records']}
            clouds=h.w.depth(ep,d,t,records)
            examples.extend(examples88(clouds,n,r.sha256))
        manifest.append(dict(sha256=r.sha256,frames=n,decisions=len(examples)-before))
        print('Train',ep.name,n,'frames',len(examples)-before,'choices',flush=True)
        if smoke and len(examples)>=12 and len(manifest)>=2:break
    pd.DataFrame(manifest).to_csv(out/'training_manifest.csv',index=False)
    df=pd.DataFrame(examples)
    check(len(df)>0 and set(df.sha256)<=set(train.sha256),'No matched training examples or split error')
    df.to_csv(out/'training_choices.csv',index=False)
    model,loss=fit88(df,10 if smoke else 80)
    pd.DataFrame({'weighted_cross_entropy':loss}).to_csv(out/'training_loss.csv',index=False)
    file=out/'controller.npz'
    np.savez(file,**model)
    with np.load(file,allow_pickle=False) as saved:
        check(all(np.array_equal(saved[k],v) for k,v in model.items()),'Checkpoint mismatch')
    protected[str(file.resolve())]=sha(file)
    info=dict(parameters=sum(v.size for k,v in model.items() if k[0] in 'Wb'),
              parameter_bytes=sum(v.nbytes for k,v in model.items() if k[0] in 'Wb'),
              normalization_bytes=model['mean'].nbytes+model['std'].nbytes,
              checkpoint_bytes=file.stat().st_size,features=FEATURES,seed=SEED,epochs=len(loss),
              examples=len(df),episodes=int(df.sha256.nunique()),direct_labels=int((df.gain>0).sum()),
              supervision='Stable trajectory, history F1 minus capped distance now and after one stable step. Ties favor stable.')
    print('Controller',info,flush=True)
    if info['direct_labels'] in (0,len(df)):print('WARNING single-class labels. Interpret only as a pipeline check.')
    return model,info

def test88():
    x=np.random.default_rng(3).normal(size=(96,16)).astype('f')
    df=pd.DataFrame(x,columns=FEATURES)
    df['gain']=np.sign(x[:,0])*.01
    df['sha256']=np.arange(len(x))%3
    m,loss=fit88(df,80)
    m2,_=fit88(df,80)
    check(loss[-1]<loss[0] and all(np.array_equal(m[k],m2[k]) for k in m),'Training determinism')
    check(sum(v.nbytes for k,v in m.items() if k[0] in 'Wb')==4424,'Network storage')
    p=bytes(6)
    t=np.linspace(0,1,101)
    for q in [np.empty(0,complex),t+.06j*np.sin(t*np.pi),t+.03j,t+2j]:
        s,d,k=pair88(p,q)
        check(s==stable_update(p,q) and d==direct_update(p,q)[0],'Unmatched actions')
        a=step88(p,q,m)[0]
        check(a in (s,d) and a==step88(p,q,m)[0] and len(a)<=256,'Invalid controller')
        p=a
    check(step88(p,[],m)[0]==p,'Empty drift')
    rng=np.random.default_rng(1)
    t=np.linspace(0,1,150)
    frames=[t+1j*(.1*np.sin(6*t)+rng.normal(0,.008,len(t))) for _ in range(20)]
    samples=list(examples88(frames,len(frames),'synthetic'))
    check(bool(samples),'Synthetic choice coverage')
    i=samples[0]['frame']
    prefix=next(examples88(frames[:i+1],i+1,'synthetic'))
    check(all(prefix[k]==samples[0][k] for k in FEATURES),'Feature lookahead')
    net,_=fit88(pd.DataFrame(samples),10)
    parent=bytes(6)
    for q in frames[:i+1]:
        child,details=step88(parent,q,net)
        if details['choice_available']:
            check(np.isfinite(details['mlp_us']) and child in pair88(parent,q)[:2],'Inference')
            break
        parent=child
    else:raise RuntimeError('No network call')
    print('V88a MLP fit, determinism, matched actions and packet tests passed')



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
    ap.add_argument('--episode-zip',type=Path)
    args=ap.parse_args()
    paint_test()
    if args.episode_zip:
        return zipcheck(args.episode_zip)
    global BUDGET,CAP
    BUDGET=args.budget; CAP=(BUDGET-2)//4
    poly_test();action_test();spectral_test();compact_test();alignment_test();persistent_test();direct_test();test88()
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
    out=Path('v88a_b256_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    meta=dict(status='running',smoke=args.smoke,packet_limit_bytes=256,reference=str(rd),
              protected_hashes=hashes,primary='asphalt learned historical F2.5 neural vs stable_fixed, episode mean',
              note='Exploratory repeated layouts. Train-only MLP, matched stable/direct actions, rule requires three nonnegative distance gains. Other contrasts exploratory. Oracle is diagnostic. Bootstrap conditional on observed episodes. Packet cap excludes predictor and telemetry.')
    replay.write_json(out/'protocol.json',meta)
    def predict(t,pos,yaw,cmd,key,u):
        _,i,j,dt=key
        f,move,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,dt,cal)
        check(np.array_equal(u,plan),'Plan drift')
        res=a.predict(motion,f)
        pc=pos[i]+(move+complex(*res[:2]))*np.exp(1j*yaw[i])
        ph=yaw[i]+angle+res[2]
        return pc,ph
    check(set(train.role)=={'train'} and not set(train.sha256)&set(val.sha256),'Invalid train split')
    check(set(candidates.episode).isdisjoint(train.episode),'Train/evaluation episode overlap')
    check(set(expected.index.get_level_values('episode'))<=set(candidates.episode),'Missing reference episodes')
    model,meta['controller']=train88(train,h,cal,sha,out,args.smoke,hashes)
    replay.write_json(out/'protocol.json',meta)
    timing=[]
    edits=[]
    meta['direct']='Stable then one signed 1 cm coefficient step per supported curve, 2.5 cm matching, guarded current/old distances and recall. Frozen stable offset.'
    paint_rows=[]
    meta['persistent']='Fixed 1 cm association, >=3 distinct decoded positions, half-payload reserve; frozen stable correction; no extra recurrent state.'
    meta['paint']='Secondary diagnostic. Boundary paint mesh sampled on 4 mm world grid. Unshifted predictions thinned by 1 cm cells. Raw history unlimited. No feedback into prediction.'
    alignment=[]
    meta.update(stable_shift_m=fixed,distance_shift_m=fits['distance'][0],polyline_shift_m=fits['polyline'][0],
        diagnostic='raw_history exact unique. snap_keep rounds without merging. rounded_history merges after rounding. grid uses one unsnapped representative per cm cell. common adds frozen stable offset after grid selection. All historical references unlimited. World nearest perimeter offsets use anchor-oriented PCA normals. Same-point hit rates hold oracle mask membership fixed and measure precision only.')
    print('Frozen offsets (cm)',fixed*100,fits['distance'][0]*100,fits['polyline'][0]*100)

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
            road_tree=cKDTree(original_xy(road))
            paint=raster(triangles(json.loads(gs[0].read_text(encoding='utf-8-sig'))))
            md=np.median(road_tree.query(original_xy(paint))[0])*100
            print('Paint grid points',len(paint),'median perimeter distance (cm)',round(md,3),flush=True)
            cursor=0
            st=struct.pack('<Hhh',0,0,0)
            neural=rule=direct=persistent=st
            history=[]
            dist=poly=struct.pack('<H',0)
            for x,u,y,_,key in (data[:1] if args.smoke else data):
                sig,i,j,dt=key
                check(sig==r.sha256 and cursor<=i<j,'Window mismatch')
                while cursor<i:
                    cloud=np.asarray(clouds[cursor],complex)
                    import time
                    history.append(cloud.copy())
                    neural,nt=step88(neural,cloud,model)
                    rule,rt=step88(rule,cloud,None)
                    for label,detail in [('neural',nt),('rule',rt)]:
                        timing.append(dict(episode=rr.episode,frame=cursor,arm=label,**detail))
                    direct,tried,accepted=direct_update(direct,cloud)
                    edits.append(dict(episode=rr.episode,frame=cursor,tried=tried,accepted=accepted,packet_bytes=len(direct)))
                    st=stable_update(st,cloud)
                    persistent=persistent_update(persistent,cloud)
                    poly=poly_update(poly,cloud)
                    dist=poly_update(dist,cloud,'distance',pos[cursor],yaw[cursor])
                    check(max(map(len,[st,poly,dist,persistent,direct,neural,rule]))<=256,'Packet overflow')
                    cursor+=1
                info=dict(zip(ids,[rr.episode,road_id,i,j]))
                sizes=dict(stable_bytes=len(st),polyline_bytes=len(poly),distance_bytes=len(dist))
                check(all(expected.loc[tuple(info.values()),k]==val0 for k,val0 in sizes.items()),'V87a byte drift')
                raw=np.concatenate(history) if history else np.empty(0,complex)
                raw=np.unique(raw)
                packets.append(dict(**info,**sizes,raw_points=len(raw),persistent_bytes=len(persistent),direct_bytes=len(direct),neural_bytes=len(neural),rule_bytes=len(rule)))
                snap,thin,_=grid(raw)
                arms=dict(raw_history=raw,snap_keep=snap,rounded_history=np.unique(snap))
                probes={}
                for tag,z,offset in [('raw',raw,fixed),('stable',compact_decode(st),fixed),
                                     ('neural',compact_decode(neural),fixed),('rule',compact_decode(rule),fixed),
                                     ('direct',compact_decode(direct),fixed),('persistent',compact_decode(persistent),fixed),('distance',poly_decode(dist),fits['distance'][0]),('polyline',poly_decode(poly),fits['polyline'][0])]:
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
    observed=pd.DataFrame(packets).set_index(ids).index
    check(observed.is_unique and (args.smoke or set(observed)==set(expected.index)), 'Development window drift')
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
    summarize(hist,pd.DataFrame(alignment),out)
    pw=pd.DataFrame(paint_rows)
    check(len(pw)==len(packets)*len(h.REGIONS)*16,'Missing paint rows')
    pw.to_csv(out/'paint_windows.csv',index=False)
    pe=pd.concat([h.aggregate(g[fields]).assign(layout=k) for k,g in pw.groupby('layout')],ignore_index=True)
    pe.to_csv(out/'paint_episodes.csv',index=False)
    phist=pe[pe.region=='historical_only']
    pt=phist.groupby(['arm','pose'])['F2.5'].agg(['mean','count'])
    pt['mean_pct']=100*pt.pop('mean')
    print('Secondary paint area | historical F1 at 2.5 cm | raw_grid unlimited')
    print(pt.round(4).to_string())
    pt.to_csv(out/'paint_summary.csv')
    contrasts=[]
    for pose,group in phist.groupby('pose'):
        wide=group.pivot(index='episode',columns='arm',values='F2.5')*100
        for ref in ('stable_grid','distance_grid','polyline_grid','raw_grid'):
            delta=(wide.persistent_grid-wide[ref]).dropna().to_numpy()
            n=len(delta)
            lo=hi=np.nan
            if n>=5 and not args.smoke:
                draws=np.random.default_rng(87).choice(delta,size=(10000,n),replace=True)
                lo,hi=np.percentile(draws.mean(axis=1),[2.5,97.5])
            contrasts.append(dict(pose=pose,arm='persistent_grid',reference=ref,n=n,
                delta_pp=delta.mean() if n else np.nan,low95=lo,high95=hi,
                wins=int((delta>0).sum()),losses=int((delta<0).sum())))
    pd.DataFrame(contrasts).to_csv(out/'paint_paired.csv',index=False)
    stats=pd.DataFrame(edits)
    stats.to_csv(out/'direct_updates.csv',index=False)
    print('Record edits proposed / accepted',stats.tried.sum(),stats.accepted.sum())
    print('Mean bytes at anchors',pd.DataFrame(packets).filter(regex='_bytes$').mean().round(2).to_dict())
    ticks=pd.DataFrame(timing)
    ticks.to_csv(out/'controller_frames.csv',index=False)
    costs=ticks.groupby('arm').agg(frames=('frame','size'),choices=('choice_available','sum'),
        corrections=('corrected','sum'),mean_bytes=('packet_bytes','mean'),max_bytes=('packet_bytes','max'),
        update_ms=('total_ms','mean'),p95_update_ms=('total_ms',lambda x:x.quantile(.95)),
        inference_calls=('mlp_us','count'),mean_mlp_us=('mlp_us','mean'),p95_mlp_us=('mlp_us',lambda x:x.quantile(.95)))
    print('CPU wall time. MLP timing only on distinct candidates. Update includes candidate generation.')
    print(costs.round(3).to_string())
    costs.to_csv(out/'controller_costs.csv')
    comparisons=[]
    for target,data,arm,refs in [
        ('asphalt',hist,'neural',['stable_fixed','direct','rule','distance','polyline','persistent']),
        ('paint',phist,'neural_grid',['stable_grid','direct_grid','rule_grid','distance_grid','polyline_grid','persistent_grid']),
        ('asphalt',hist,'direct',['stable_fixed','distance','polyline','persistent']),
                                  ('paint',phist,'direct_grid',['stable_grid','distance_grid','polyline_grid','persistent_grid'])]:
        for pose,g in data.groupby('pose'):
            wide=g.pivot(index=['layout','episode'],columns='arm',values='F2.5')*100
            for ref in refs:
                delta=(wide[arm]-wide[ref]).dropna().to_numpy()
                n=len(delta)
                lo=hi=np.nan
                if n>=5 and not args.smoke:
                    lo,hi=np.percentile(np.random.default_rng(87).choice(delta,(10000,n)).mean(1),[2.5,97.5])
                comparisons.append(dict(target=target,pose=pose,arm=arm,reference=ref,n=n,
                    delta_pp=delta.mean() if n else np.nan,low95=lo,high95=hi,wins=int((delta>0).sum()),losses=int((delta<0).sum())))
    comp=pd.DataFrame(comparisons)
    comp[comp.arm.str.startswith('direct')].to_csv(out/'direct_paired.csv',index=False)
    comp=comp[comp.arm.str.startswith('neural')].copy()
    comp['ties']=comp.n-comp.wins-comp.losses
    comp.to_csv(out/'neural_paired.csv',index=False)
    print(comp.round(3).to_string(index=False))
    meta.update(status='complete',windows=len(packets),episodes=df.episode.nunique())
    replay.write_json(out/'protocol.json',meta)
    print('Saved',out.resolve())

if __name__=='__main__':main()
