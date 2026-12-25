"""V89a. Support-constrained local spectral memory.
Run alongside the existing project scripts and V88c reference folders.
python dwd_v89a.py --budget 256 --self-test
python dwd_v89a.py --budget 256 --smoke
python dwd_v89a.py --budget 256
No training. All methods have separate packet state. The cap excludes
temporary workspace, frozen predictor and offline diagnostic references.
"""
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
    table=wide.mean().unstack().loc[['coverage','dp','stable_fixed','distance','polyline','raw_history','snap_keep','rounded_history','raw_grid','raw_common','stable_grid','stable_common','distance_grid','distance_common','polyline_grid','polyline_common']]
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


# V88b. Same minimum records, origin, 12-order ceiling and protection rule as
# Stable. Only the fresh-record harmonic order optimizer changes.
def choose88b(groups,capacity):
    """Exact multiple-choice knapsack. Each item is (record, SSE, order).
    Index by exact byte cost. Backtrack from cheapest minimum loss."""
    loss=np.full(capacity+1,np.inf)
    loss[0]=0.
    parents=[]
    for options in groups:
        cur=np.full_like(loss,np.inf)
        back=np.full(len(cur),-1,dtype=int)
        for j,(rec,err,_) in enumerate(options):
            cost=len(rec)
            if cost>capacity:continue
            propose=loss[:len(loss)-cost]+err
            better=propose<cur[cost:]
            cur[cost:][better]=propose[better]
            back[cost:][better]=j
        parents.append(back)
        loss=cur
    used=int(np.argmin(loss))
    check(np.isfinite(loss[used]),'No feasible order allocation')
    total=float(loss[used])
    records=[]
    for options,back in zip(reversed(groups),reversed(parents)):
        j=int(back[used])
        check(j>=0,'Broken allocation traceback')
        records.append(options[j])
        used-=len(options[j][0])
    check(used==0,'Traceback cost mismatch')
    return records[::-1],total

# V88c. Gate serialized candidates, independently of the motion and evaluation.
# For z(t)=a+(b-a)t+sum c_j sin(pi*j*t), orthogonality gives
# integral |z'|^2 = |b-a|^2 + sum (pi*j*|c_j|)^2 / 2.
# Its square root bounds the entire curve length by Cauchy-Schwarz.
# On each knot gap h the departure from the chord between fitted samples is
# <= h^2 sup |z''| / 8. This does not guarantee low error at the knots.
STRETCH=1.5
ROUND_SLACK=.015  # metres, slightly over two half-cell diagonal errors

def bounds88c(record,origin,maxgap):
    a,b,c=compact_records(struct.pack('<Hhh',1,*origin)+record)[0]
    w=np.pi*np.arange(1,len(c)+1)
    amp=abs(c)
    rms=float(np.sqrt(abs(b-a)**2+.5*np.sum((w*amp)**2)))
    bow=float(maxgap**2*np.sum(w*w*amp)/8)
    return rms,bow

def allocate88c(chains,mode,origin=None,log=None):
    if origin is None:
        a=np.rint(original_xy(np.concatenate(chains))*100).astype(int)
        origin=np.rint((a.min(0)+a.max(0))/2).astype(int)
    greedy,items=compact_encode(chains,mode,origin)
    # The zero-order record remains feasible. Never fall back to an
    # unchecked greedy packet, even if the constrained SSE is higher.
    groups=[]
    rejected=examined=0
    largest=0.
    for q,k,rec,err,_ in items:
        ds=abs(np.diff(q))
        length=float(ds.sum())
        gap=float(ds.max()/length) if length else 0.
        choices=[]
        for j in range(max(0,min(12,len(q)-2))+1):
            if j==k:r,e=rec,err
            else:r,e,_=compact_record(q,j,origin,mode)
            if r is None or not np.isfinite(e):continue
            rms,bow=bounds88c(r,origin,gap)
            examined+=1
            if rms>STRETCH*length+ROUND_SLACK or bow>LINK:
                rejected+=1
                largest=max(largest,rms)
                continue
            choices.append((r,e,j))
        check(choices and choices[0][2]==0,'Missing feasible linear record')
        groups.append(choices)
    best,sse=choose88b(groups,BUDGET-6)
    if log is not None and log.get('_capture'):
        log['_context']=(origin,groups,items,best)
    packet=struct.pack('<Hhh',len(best),*origin)+b''.join(row[0] for row in best)
    compact_records(packet)
    if log is not None:
        log.update(changed=packet!=greedy,greedy_sse=sum(row[3] for row in items),dp_sse=sse,
            greedy_bytes=len(greedy)+256-BUDGET,dp_bytes=len(packet)+256-BUDGET,
            examined=examined,rejected=rejected,max_rejected_length_bound_m=largest,
            retained=len(items),dropped=len(chains)-len(items))
    return packet

def regression88c():
    # Translation of a failed 13-point development chain. Regression fixture only.
    q=np.array([0j,.01j,.01+0j,.01-.01j,.02-.01j,.02-.02j,.03-.02j,
                .04-.03j,.02+0j,.07-.05j,.08-.05j,.08-.06j,.13-.11j])
    origin=np.zeros(2,int)
    length=sum(abs(np.diff(q)))
    gap=max(abs(np.diff(q)))/length
    bad,_,_=compact_record(q,10,origin,'combined')
    rms,bow=bounds88c(bad,origin,gap)
    check(rms>100 and bow>LINK,'Regression fixture changed')
    stats={}
    p=allocate88c([q],'combined',origin,stats)
    z=compact_decode(p)
    check(stats['rejected'] and sum(abs(np.diff(z)))<=STRETCH*length+ROUND_SLACK+1e-8,'Unbounded fit')
    print('V88c unstable order-10 regression passed. Selected order',len(compact_records(p)[0][2]))

def math_test():
    from itertools import product
    rng=np.random.default_rng(88)
    for _ in range(30):
        groups=[[(bytes(2+2*j),float(rng.random()),j) for j in range(4)] for _ in range(4)]
        chosen,val=choose88b(groups,18)
        brute=min(sum(c[1] for c in row) for row in product(*groups) if sum(len(c[0]) for c in row)<=18)
        check(abs(val-brute)<1e-12 and sum(len(c[0]) for c in chosen)<=18,'DP vs exhaustive')
    t=np.linspace(0,1,101)
    q=t+.08j*np.sin(2*np.pi*t)
    old,_=compact_encode([q],'combined')
    log={}
    new=allocate88c([q],'combined',log=log)
    check(log['changed'] and log['dp_sse']<log['greedy_sse'] and len(new)<=256,'Second harmonic test')
    print('Synthetic S curve, greedy and DP harmonics',len(compact_records(old)[0][2]),len(compact_records(new)[0][2]))
    p=bytes(6)
    for i in range(8):
        cloud=q+1j*(i%3)+.01*i
        a=math_update(p,cloud,{})
        check(a==math_update(p,cloud,{}) and len(a)<=256 and math_update(a,[],{})==a,'Recurrence')
        p=a
    print('V88c exhaustive allocation, budget, determinism and empty tests passed')

def math_update(packet,cloud,log):
    # Preserve exact bytes of records not touched by current observations.
    global BUDGET
    cloud=np.asarray(cloud,complex)
    if not len(cloud):return packet
    records=compact_records(packet)
    if not records:return math_fresh(packet,cloud,log)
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
    if not keep:return math_fresh(packet,cloud,log)
    merged=np.concatenate([cloud]+affected)
    spectral_update(struct.pack('<H',0),merged)
    chains=AUDIT_STATE[0]
    limit=BUDGET
    try:
        BUDGET=limit-sum(len(r) for r,z in keep)
        fresh=allocate88c(chains,'combined',origin,log)
    finally:BUDGET=limit
    n=struct.unpack_from('<H',fresh)[0]
    result=struct.pack('<Hhh',n+len(keep),ox,oy)+b''.join(r for r,z in keep)+fresh[6:]
    compact_records(result)
    return result

def math_fresh(packet,cloud,log):
    if not len(cloud):return packet
    spectral_update(struct.pack('<H',0),np.r_[compact_decode(packet),cloud])
    chains=AUDIT_STATE[0]
    return allocate88c(chains,'combined',log=log)

# V88d. Score the entire decoded packet on unique 1 cm cell centres.
# All candidate masks and references live for one update only.
RADII_D=(.0125,.025,.05)
def cells_d(z):
    return np.unique(np.rint(original_xy(z)*100).astype(np.int64),axis=0)*.01

def bits_d(flags):
    return int.from_bytes(np.packbits(flags,bitorder='little').tobytes(),'little')

def count_d(b):
    return b.bit_count() if hasattr(int,'bit_count') else bin(b).count('1')

def masks_d(ref,proposals):
    # One bit per unique support cell for recall. One bit per possible
    # prediction cell for precision. OR counts overlaps just once.
    pool=np.unique(np.concatenate([z for z in proposals if len(z)]),axis=0)
    pc=cKDTree(pool)
    nearest=cKDTree(ref).query(pool)[0]
    valid=[bits_d(nearest<=r+1e-10) for r in RADII_D]
    masks=[]
    for z in proposals:
        if not len(z):
            masks.append((0,0,0,0))
            continue
        hit=np.zeros(len(pool),bool)
        hit[pc.query(z)[1]]=True
        d=cKDTree(z).query(ref,distance_upper_bound=RADII_D[-1]+1e-8)[0]
        masks.append((bits_d(hit),*(bits_d(d<=r+1e-10) for r in RADII_D)))
    return masks,valid

def score_d(union,valid,old_mask,fresh_mask):
    size=count_d(union[0])
    if not size:return (0.,0.,0.,0.)
    no,nf=count_d(old_mask),count_d(fresh_mask)
    vals=[]
    for hit,ok in zip(union[1:],valid):
        prec=count_d(union[0]&ok)/size
        fresh=count_d(hit&fresh_mask)/nf
        old=count_d(hit&old_mask)/no if no else fresh
        recall=(old+fresh)/2
        vals.append((2*prec*recall/max(1e-15,prec+recall),old,fresh,prec))
    return (sum(v[0] for v in vals)/len(vals),*vals[1][1:])

def select_d(parent,cloud,base,context,log):
    origin,groups,items,best=context
    # Protected records are a byte-identical prefix in the returned DP packet.
    n,ox,oy=struct.unpack_from('<Hhh',base)
    check((ox,oy)==tuple(origin),'Origin mismatch')
    tail=b''.join(r for r,_,_ in best)
    check(base.endswith(tail),'Unexpected packet layout')
    prefix=base[6:len(base)-len(tail)]
    def decode(records,count):
        return cells_d(compact_decode(struct.pack('<Hhh',count,ox,oy)+records))
    protected=decode(prefix,n-len(groups))
    old=cells_d(compact_decode(parent))
    fresh=cells_d(cloud)
    ref,inv=np.unique(np.vstack((old,fresh)),axis=0,return_inverse=True)
    inv=inv.ravel()
    def membership(ids):
        flags=np.zeros(len(ref),bool)
        flags[ids]=True
        return bits_d(flags)
    historical=membership(inv[:len(old)])
    current=membership(inv[len(old):])
    options=[b'']
    proposals=[protected]
    indices=[]
    stable=[]
    initial=[]
    for group,item,dp in zip(groups,items,best):
        ids=[]
        for rec,_,_ in group:
            ids.append(len(options))
            options.append(rec)
            proposals.append(decode(rec,1))
        initial.append(next(j for j in ids if options[j]==dp[0]))
        stable.append(next((j for j in ids if options[j]==item[2]),None))
        indices.append(ids)
    masks,valid=masks_d(ref,proposals)
    def evaluate(ids):
        pred,a,b,c=masks[0]
        for j in ids:
            v,x,y,z=masks[j]
            pred|=v
            a|=x
            b|=y
            c|=z
        return score_d((pred,a,b,c),valid,historical,current)
    def cost(ids):return 6+len(prefix)+sum(len(options[j]) for j in ids)
    def pack(ids):
        return struct.pack('<Hhh',n,ox,oy)+prefix+b''.join(options[j] for j in ids)
    check(pack(initial)==base,'DP reconstruction drift')
    safe=all(j is not None for j in stable)
    # Anchor old coverage and false-positive control to the safe Stable packet
    # when possible. Otherwise use the checked V88c packet as the floor.
    chosen=stable.copy() if safe else initial.copy()
    start=evaluate(chosen)
    value=start
    used=cost(chosen)
    def better(v,b):
        return (b<=256 and v[1]>=start[1]-1e-12 and v[3]>=start[3]-1e-12
                and (v[0]>value[0]+1e-12 or (abs(v[0]-value[0])<=1e-12 and b<used)))
    dpval=evaluate(initial)
    if better(dpval,len(base)):
        chosen,value,used=initial.copy(),dpval,len(base)
    # Bounded coordinate search, exact full-packet score for each trial.
    # First release low-value bytes, then revisit earlier chains in reverse.
    moves=0
    for order in (range(len(groups)),reversed(range(len(groups)))):
        for i in order:
            before=chosen[i]
            for j in indices[i]:
                if j==chosen[i]:continue
                size=used-len(options[chosen[i]])+len(options[j])
                if size>256:continue
                trial=chosen.copy()
                trial[i]=j
                v=evaluate(trial)
                if better(v,size):
                    chosen,value,used=trial,v,size
            moves+=int(before!=chosen[i])
    p=pack(chosen)
    check(len(p)==used<=256 and value[0]>=start[0]-1e-12,'Coverage or byte failure')
    compact_records(p)
    log.update(stable_feasible=safe,initial_score=start[0],dp_score=dpval[0],
        selected_score=value[0],gain=value[0]-start[0],old_recall=value[1] if len(old) else None,
        fresh_recall=value[2],precision=value[3],moves=moves,same_as_dp=p==base,
        same_as_stable=safe and chosen==stable)
    return p

def coverage_update(parent,cloud,log=None):
    q=np.asarray(cloud,complex).reshape(-1)
    check(len(parent)<=256 and np.isfinite(q).all(),'Invalid coverage input')
    if not len(q):return parent
    capture={'_capture':True}
    base=math_update(parent,q,capture)
    return select_d(parent,q,base,capture.pop('_context'),log if log is not None else {})

def coverage_tests():
    ref=np.array([[0.,0.],[.01,0.],[.12,0.]])
    masks,valid=masks_d(ref,[ref[:2],ref[1:],np.array([[1.,1.]])])
    merged=tuple(a|b for a,b in zip(masks[0],masks[1]))
    check(score_d(merged,valid,3,6)==(1.,1.,1.,1.),'Overlap mismatch')
    bad=tuple(a|b for a,b in zip(merged,masks[2]))
    check(score_d(bad,valid,3,6)[3]==.75,'Unsupported precision')
    p=bytes(6)
    t=np.linspace(0,1,101)
    for shift in (0.,.01,.5,1.5,2.,2.5,3.):
        q=t+1j*(shift+.08*np.sin(2*np.pi*t))
        log={}
        a=coverage_update(p,q,log)
        check(a==coverage_update(p,q) and len(a)<=256 and coverage_update(a,[])==a,'Recurrent update')
        if log['stable_feasible']:
            check((a==stable_update(p,q))==log['same_as_stable'],'Stable comparison')
        p=a
    print('V88d packet coverage, overlap, precision, stability and budget tests passed')



# V89a: bounded local spectral records. No external recurrent state.
EPS89=.025
def adaptive_update(parent,cloud,log=None):
    q=np.asarray(cloud,complex).reshape(-1)
    if not len(q):return parent
    check(np.isfinite(q).all(),'Nonfinite observation')
    old=compact_decode(parent)
    _,ox,oy=struct.unpack_from('<Hhh',parent)
    origin=np.array([ox,oy]) if len(old) else np.rint(original_xy(q).mean(0)*100).astype(int)
    # Build fresh chains only, never connect unrelated historical records.
    spectral_update(struct.pack('<H',0),q)
    chains=AUDIT_STATE[0]
    candidates=[]
    rejected=0
    splits=0
    def add(raw,z,source):
        candidates.append((raw,z,source))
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
                add(raw,z,'fresh');return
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
    covered=np.zeros(len(ref),bool);chosen=[];used=6
    remaining=list(range(len(candidates)))
    while remaining:
        best=None
        for i in remaining:
            raw,z,source=candidates[i]
            if used+len(raw)>BUDGET:continue
            ids=masks[i];gain=float(weights[ids[~covered[ids]]].sum())
            key=(gain/len(raw),gain,-len(raw),-i)
            if gain>1e-12 and (best is None or key>best[0]):best=(key,i)
        if best is None:break
        i=best[1];remaining.remove(i)
        raw,z,source=candidates[i];chosen.append(raw);used+=len(raw);covered[masks[i]]=True
    result=struct.pack('<Hhh',len(chosen),*origin)+b''.join(chosen)
    compact_records(result)
    if log is not None:log.update(rejected=rejected,splits=splits,candidates=len(candidates),selected=len(chosen),gain=float(weights[covered].sum()))
    return result

def adaptive_tests():
    t=np.linspace(0,np.pi,101);q=.5*np.exp(1j*t)
    p=bytes(6);log={}
    r=adaptive_update(p,q,log)
    z=compact_decode(r)
    check(len(z)>0 and len(r)<=256,'Adaptive budget')
    check(cKDTree(original_xy(q)).query(original_xy(z))[0].max()<=EPS89+.008,'Arc shortcut')
    check(adaptive_update(p,q)==r and adaptive_update(r,[])==r,'Determinism/empty')
    check(log['rejected']>0,'Chord must be rejected')
    print('V89a arc support, budget, deterministic and empty tests passed')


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
    poly_test();action_test();spectral_test();compact_test();alignment_test();persistent_test();direct_test();math_test();regression88c();coverage_tests();adaptive_tests()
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
    out=Path('v89a_b256_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    meta=dict(status='running',smoke=args.smoke,packet_limit_bytes=256,reference=str(rd),
              protected_hashes=hashes,primary='coverage vs stable_fixed learned asphalt historical F2.5 episode mean',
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
    edits=[]
    dp_log=[]
    coverage_log=[]
    adaptive_log=[]
    meta["adaptive"]=dict(tolerance_m=EPS89, max_order=6, historical="exact record retention; no historical refitting", association="fresh-only proximity chains; no cross-record joins", selection="greedy weighted coverage per serialized byte; no global optimality guarantee")
    meta['coverage']=dict(tolerances_m=RADII_D,grid_m=.01,training='none',
        objective='Average F1 across tolerances, precision against union, equal old and fresh recall, fresh alone on first step.',
        constraints='No lower old recall or union precision at 2.5 cm than safe same-parent Stable, otherwise DP. V88c bounds.',
        search='Two sweeps over feasible harmonic orders with protected prefix and retained chains fixed. Whole-packet scoring, no optimality guarantee.')
    meta['bounds']=dict(stretch=STRETCH,round_slack_m=ROUND_SLACK,max_inter_sample_bow_m=LINK,
        scope='Each candidate after quantization on its own input chain. Does not bound absolute road error.',
        provenance='Exploratory safeguards introduced after observing V88b development failure.')
    meta['dp']='Constrained multiple-choice byte allocation for summed quantized arc-parameter SSE on the greedy retained fresh chains. Same protected bytes and correction rule. No training. Greedy audit is on DP parent state.'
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
            adaptive=cov=dp=direct=persistent=st
            history=[]
            dist=poly=struct.pack('<H',0)
            for x,u,y,_,key in (data[:1] if args.smoke else data):
                sig,i,j,dt=key
                check(sig==r.sha256 and cursor<=i<j,'Window mismatch')
                while cursor<i:
                    cloud=np.asarray(clouds[cursor],complex)
                    import time
                    history.append(cloud.copy())
                    audit=dict(episode=rr.episode,frame=cursor,changed=False)
                    start_ns=time.perf_counter_ns()
                    dp=math_update(dp,cloud,audit)
                    audit.update(ms=(time.perf_counter_ns()-start_ns)/1e6,actual_bytes=len(dp))
                    check(len(dp)<=256,'V88c packet overflow')
                    dp_log.append(audit)
                    rec=dict(episode=rr.episode,frame=cursor)
                    tic=time.perf_counter_ns()
                    cov=coverage_update(cov,cloud,rec)
                    rec.update(ms=(time.perf_counter_ns()-tic)/1e6,packet_bytes=len(cov))
                    coverage_log.append(rec)
                    ar=dict(episode=rr.episode,frame=cursor)
                    tic=time.perf_counter_ns()
                    adaptive=adaptive_update(adaptive,cloud,ar)
                    ar.update(ms=(time.perf_counter_ns()-tic)/1e6,packet_bytes=len(adaptive))
                    adaptive_log.append(ar)
                    direct,tried,accepted=direct_update(direct,cloud)
                    edits.append(dict(episode=rr.episode,frame=cursor,tried=tried,accepted=accepted,packet_bytes=len(direct)))
                    st=stable_update(st,cloud)
                    persistent=persistent_update(persistent,cloud)
                    poly=poly_update(poly,cloud)
                    dist=poly_update(dist,cloud,'distance',pos[cursor],yaw[cursor])
                    check(max(map(len,[st,poly,dist,persistent,direct,dp,cov,adaptive]))<=256,'Packet overflow')
                    cursor+=1
                info=dict(zip(ids,[rr.episode,road_id,i,j]))
                sizes=dict(stable_bytes=len(st),polyline_bytes=len(poly),distance_bytes=len(dist))
                check(all(expected.loc[tuple(info.values()),k]==val0 for k,val0 in sizes.items()),'V87a byte drift')
                raw=np.concatenate(history) if history else np.empty(0,complex)
                raw=np.unique(raw)
                packets.append(dict(**info,**sizes,raw_points=len(raw),persistent_bytes=len(persistent),direct_bytes=len(direct),dp_bytes=len(dp),coverage_bytes=len(cov),adaptive_bytes=len(adaptive)))
                snap,thin,_=grid(raw)
                arms=dict(raw_history=raw,snap_keep=snap,rounded_history=np.unique(snap))
                probes={}
                for tag,z,offset in [('raw',raw,fixed),('stable',compact_decode(st),fixed),
                                     ('adaptive',compact_decode(adaptive),fixed),('coverage',compact_decode(cov),fixed),('dp',compact_decode(dp),fixed),('direct',compact_decode(direct),fixed),('persistent',compact_decode(persistent),fixed),('distance',poly_decode(dist),fits['distance'][0]),('polyline',poly_decode(poly),fits['polyline'][0])]:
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
    align=pd.DataFrame(alignment)
    summarize(hist,align,out)
    worst=align[align.arm=='dp'].sort_values('world_p90_cm',ascending=False)
    worst.to_csv(out/'dp_geometry_by_window.csv',index=False)
    print('Highest world P90 errors in constrained DP, cm')
    print(worst[['episode','anchor','points','world_median_cm','world_p90_cm']].head(5).to_string(index=False))
    pw=pd.DataFrame(paint_rows)
    check(len(pw)==len(packets)*len(h.REGIONS)*18,'Missing paint rows')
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
    audit=pd.DataFrame(dp_log)
    audit.to_csv(out/'dp_frames.csv',index=False)
    if 'rejected' in audit:
        print('Rejected',int(audit.rejected.sum()),'of',int(audit.examined.sum()),'candidate records')
    print('DP changed the same-parent greedy allocation on',audit.changed.sum(),'of',len(audit),'updates. Mean ms',round(audit.ms.mean(),3))
    logs=pd.DataFrame(coverage_log)
    logs.to_csv(out/'coverage_frames.csv',index=False)
    print('Coverage update ms mean / P95',logs.ms.mean(),logs.ms.quantile(.95))
    if 'gain' in logs:print('Positive proxy gains',int((logs.gain>1e-12).sum()),'of',logs.gain.count())
    worst_cov=align[align.arm=='coverage'].sort_values('world_p90_cm',ascending=False)
    worst_cov.to_csv(out/'coverage_geometry_by_window.csv',index=False)
    print('Highest coverage P90 errors in cm')
    print(worst_cov[['episode','anchor','points','world_median_cm','world_p90_cm']].head().to_string(index=False))
    pd.DataFrame(adaptive_log).to_csv(out/'adaptive_frames.csv',index=False)
    comparisons=[]
    for target,data,arm,refs in [
        ('asphalt',hist,'adaptive',['stable_fixed','dp','coverage','distance','polyline']),
        ('paint',phist,'adaptive_grid',['stable_grid','dp_grid','coverage_grid','distance_grid','polyline_grid']),
        ('asphalt',hist,'coverage',['stable_fixed','dp','distance','polyline','direct','persistent']),
        ('paint',phist,'coverage_grid',['stable_grid','dp_grid','distance_grid','polyline_grid','direct_grid','persistent_grid']),
        ('asphalt',hist,'dp',['stable_fixed','distance','polyline','direct','persistent']),
        ('paint',phist,'dp_grid',['stable_grid','distance_grid','polyline_grid','direct_grid','persistent_grid']),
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
    comp[comp.arm.str.startswith('dp')].to_csv(out/'dp_paired.csv',index=False)
    ac=comp[comp.arm.str.startswith('adaptive')].copy()
    ac['ties']=ac.n-ac.wins-ac.losses
    ac.to_csv(out/'adaptive_paired.csv',index=False)
    print(ac.round(3).to_string(index=False))
    comp=comp[comp.arm.str.startswith('coverage')].copy()
    comp['ties']=comp.n-comp.wins-comp.losses
    comp.to_csv(out/'coverage_paired.csv',index=False)
    print(comp.round(3).to_string(index=False))
    meta.update(status='complete',windows=len(packets),episodes=df.episode.nunique())
    replay.write_json(out/'protocol.json',meta)
    print('Saved',out.resolve())

if __name__=='__main__':main()
