"""DWD V87h | frozen 256-byte V87a memory and train-only heading residual calibration.
Run in the original project directory. No checkpoint writes. The map budget
excludes pose weights, telemetry, transient arrays and evaluation targets.
Only learned and calibrated are prediction modes. Every other pose is diagnostic.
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

def wrap(x):
    return np.angle(np.exp(1j*x))

def inputs(t,pos,yaw,i,move,angle):
    # Only commanded motion and telemetry through the anchor. No future poses.
    z=[float(move.real),float(move.imag),float(angle),float(abs(move)),float(abs(angle))]
    for lag in (1,3,7):
        k=max(0,i-lag)
        dt=float(t[i]-t[k])
        if dt<=1e-6:
            z.extend([0.,0.,0.])
            continue
        vel=(pos[i]-pos[k])*np.exp(-1j*yaw[i])/dt
        z.extend([vel.real,vel.imag,wrap(yaw[i]-yaw[k])/dt])
    return np.asarray(z,float)

# Heading-only residual calibration. All translation predictions remain frozen.

def physics(t,yaw,i,angle):
    # Recent observed rates versus the commanded 2-second mean turn rate.
    # No post-anchor sensor values. Exponential decay integrates the mismatch.
    tt=np.asarray(t[:i+1],float)
    yy=np.asarray(yaw[:i+1],float)
    dt=np.diff(tt)
    good=(dt>1e-5)&(dt<.6)
    rates=wrap(np.diff(yy)[good])/dt[good]
    age=tt[-1]-tt[1:][good]
    cmd=float(angle)/2
    def rate(seconds):
        z=rates[(age>=0)&(age<seconds)]
        return np.median(z) if len(z) else cmd
    fast,slow=rate(.3),rate(1.)
    return np.array([fast-cmd,slow-cmd,fast-slow,cmd,cmd*abs(cmd)])

# Sensor-only additions to the frozen predictor. Raw values must use documented units.
CHANNELS=['rpm_left','rpm_right','imu_yaw_deg','odom_yaw_deg','motor_i_left_A','motor_i_right_A']
BLOCKS={'rpm':[0],'imu':[1],'odom':[2],'current':[3],'imu_odom':[1,2],'all':[0,1,2,3],'nonlinear':[0,1,2,3]}

def sensors(raw,d,t):
    check('sim_time_s' in raw,'Missing sim_time_s')
    ts=pd.to_numeric(raw.sim_time_s,errors='coerce').to_numpy(float)
    check(np.isfinite(ts).all() and np.all(np.diff(ts)>=0),'Invalid raw sensor clock')
    # Prefer the raw clock carried by the aligned frame. Reject ambiguous offsets.
    if 'sim_time_s' in d:
        clock=pd.to_numeric(d.sim_time_s,errors='coerce').to_numpy(float)
    elif len(t)==len(ts) and np.allclose(t,ts,rtol=0,atol=1e-6):
        clock=ts
    elif 'image' in d and 'image' in raw and raw.image.is_unique:
        clock=d.image.map(pd.Series(ts,index=raw.image)).to_numpy(float)
    else:
        raise ValueError('Cannot align sim_time_s with telemetry. Check image IDs and clock offsets.')
    check(len(clock)==len(t) and np.isfinite(clock).all() and np.all(np.diff(clock)>=0),'Invalid aligned clock')
    vals=raw.reindex(columns=CHANNELS).apply(pd.to_numeric,errors='coerce').to_numpy(float)
    return ts,vals,clock

def history(stream,i):
    ts,v,clock=stream
    now=clock[i]
    # Strictly earlier timestamps only. Never interpolate with a future sample.
    lo,hi=np.searchsorted(ts,[now-1.,now],side='left')
    times=ts[lo:hi]
    rows=v[lo:hi]
    if len(times)<2 or now-times[-1]>.35:return np.full(16,np.nan)
    keep=np.r_[np.diff(times)>0,True]
    times,rows=times[keep],rows[keep]
    if len(times)<2:return np.full(16,np.nan)
    def summary(z,stamp):
        if not np.isfinite(z).all():return [np.nan]*4
        short=z[stamp>=now-.35]
        if not len(short):return [np.nan]*4
        return [z[-1],short.mean(),z.mean(),z.std()]
    f=summary(rows[:,1]-rows[:,0],times)
    for col in [2,3]:
        rate=wrap(np.deg2rad(np.diff(rows[:,col])))/np.diff(times)
        f+=summary(rate,times[1:])
    f+=summary(rows[:,5]-rows[:,4],times)
    return np.asarray(f)

def design(x,kind):
    # x columns 0..18 contain V87g features, followed by 4 sensor blocks.
    blocks=[x[:,19+4*b:23+4*b] for b in BLOCKS[kind]]
    if kind in ('imu_odom','all','nonlinear'):
        blocks.append(x[:,23:26]-x[:,27:30])
    z=np.column_stack(blocks)
    if kind=='nonlinear':
        z=np.column_stack([z,z*abs(x[:,2:3]),z*abs(z)])
    return z

def fit_model(x,y,ep,param,kind):
    if kind=='baseline':return np.zeros(1),np.ones(1),np.zeros(1),kind
    z=design(x,kind)
    ok=np.isfinite(z).all(axis=1)
    if ok.sum()<10 or len(np.unique(ep[ok]))<2:
        return fit_model(x,y,ep,0,'baseline')
    z=z[ok];target=y[ok,2]
    mu=z.mean(0);sd=np.maximum(z.std(0),1e-6)
    h=np.column_stack([np.ones(len(z)),np.clip((z-mu)/sd,-4,4)])
    _,ids,n=np.unique(ep[ok],return_inverse=True,return_counts=True)
    w=1/n[ids];w/=w.sum()
    reg=np.eye(h.shape[1])*param
    c=np.zeros(h.shape[1])
    for _ in range(6):
        diff=wrap(target-h@c)
        q=w*np.minimum(1,np.deg2rad(1.5)/np.maximum(abs(diff),1e-10))
        c=np.linalg.solve((h.T*q)@h+reg,(h.T*q)@(h@c+diff))
    return mu,sd,c,kind

def corrected(model,x):
    mu,sd,c,kind=model
    delta=np.zeros((len(x),3))
    if kind!='baseline':
        z=(design(x,kind)-mu)/sd
        ok=np.isfinite(z).all(1)&(abs(z)<=5).all(1)
        delta[ok,2]=np.clip(c[0]+z[ok]@c[1:],-np.deg2rad(6),np.deg2rad(6))
    return delta

def select(x,y,ep,groups):
    check(np.isfinite(y).all(),'Invalid labels')
    folds=groups if len(np.unique(groups))>=2 else ep
    check(len(np.unique(folds))>=2,'Insufficient training episodes')
    def errors(p):
        return pd.Series(abs(np.rad2deg(wrap(y[:,2]-p)))).groupby(ep).mean()
    base=errors(0)
    scores=[]
    for kind in ['baseline']+list(BLOCKS):
        for param in ([0.] if kind=='baseline' else [.05,.5]):
            p=np.zeros(len(x))
            if kind!='baseline':
                for k in np.unique(folds):
                    a=folds!=k
                    model=fit_model(x[a],y[a],ep[a],param,kind)
                    p[~a]=corrected(model,x[~a])[:,2]
            e=errors(p)
            scores.append(dict(kind=kind,param=param,heading_mae_deg=float(e.mean()),
                wins=int((e<base).sum()),losses=int((e>base).sum()),changed_windows=int(np.count_nonzero(p)),
                split='group' if folds is groups else 'episode'))
    best=min(scores[1:],key=lambda r:r['heading_mae_deg'])
    use=best if best['heading_mae_deg']<.99*base.mean() else scores[0]
    return fit_model(x,y,ep,use['param'],use['kind']),use['param'],scores

def pose_set(pc,ph,tc,th,yaw,delta):
    new=pc+complex(*delta[:2])*np.exp(1j*yaw)
    return dict(learned=(pc,ph),calibrated=(new,ph+delta[2]),
        true_position=(tc,ph),true_heading=(pc,th),oracle=(tc,th),
        shift_left_2cm=(tc+.02j*np.exp(1j*th),th),
        shift_right_2cm=(tc-.02j*np.exp(1j*th),th),
        yaw_plus_1deg=(tc,th+np.deg2rad(1)),yaw_minus_1deg=(tc,th-np.deg2rad(1)))

def test_pose():
    rng=np.random.default_rng(55)
    x=rng.normal(size=(120,35))
    ep=np.repeat(np.arange(12),10)
    y=np.zeros((len(x),3)); y[:,2]=.01*x[:,19]
    model,alpha,_=select(x,y,ep,ep)
    check(alpha>0 and np.linalg.norm(y-corrected(model,x))<np.linalg.norm(y),'Synthetic calibration')
    check(select(x,y*0,ep,ep)[1]==0,'Zero fallback')
    check(not corrected(model,x[:1]+100).any(),'Extrapolation fallback')
    t=np.arange(10.)
    p=t+1j*t
    a=inputs(t,p,t,5,.5j,.1)
    p[6:]+=500
    check(np.array_equal(a,inputs(t,p,t,5,.5j,.1)),'Future access')
    z=pose_set(0j,0.,1j,1.,np.pi/2,[.02,0,.1])
    check(abs(z['calibrated'][0]-.02j)<1e-9 and z['true_position']==(1j,0.),'Pose frame')
    yaw=t*.1
    z=physics(t*.1,yaw,5,.3)
    yaw[6:]+=3
    check(np.array_equal(z,physics(t*.1,yaw,5,.3)),'Future yaw leak')
    check(abs(z[0]-.85)<1e-9,'Yaw rate')
    check(not corrected(model,x)[:,:2].any(),'Position changed')
    check(select(x,y*0,ep,ep)[0][3]=='baseline','Fallback label')
    raw=pd.DataFrame(np.tile(np.arange(12.)[:,None],(1,6)),columns=CHANNELS)
    raw['sim_time_s']=np.arange(12.)*.1
    raw.imu_yaw_deg=(179+raw.imu_yaw_deg+180)%360-180
    hist=lambda:history(sensors(raw,raw,raw.sim_time_s.to_numpy()),9)
    prior=hist()
    check(abs(prior[4]-np.deg2rad(10))<1e-8,'Wrapped IMU rate')
    raw.loc[9:,CHANNELS]=999
    check(np.array_equal(prior,hist()),'Future sensor access')
    check(not corrected(model,np.full((1,35),np.nan)).any(),'Missing input fallback')
    print('Causal sensor, angle wrap and missing channel tests passed')
    print('V87h correction, fallback and pose controls passed')

def report(result,out):
    hist=result[result.region=='historical_only']
    wide=hist.pivot(index=['layout','episode'],columns=['arm','pose'],values='F2.5')*100
    check(np.isfinite(wide.to_numpy()).all(),'Missing historical episode score')
    rng=np.random.default_rng(87)
    paired=[]
    for layout,g in [('ALL',wide)]+list(wide.groupby(level=0)):
        for pose in ['learned','calibrated','true_position','true_heading','oracle']:
            for ref,rpose in [('stable_fixed','learned'),('distance',pose),('polyline',pose)]:
                d=(g['stable_fixed',pose]-g[ref,rpose]).to_numpy()
                if ref=='stable_fixed' and pose=='learned':continue
                boot=d[rng.integers(len(d),size=(10000,len(d)))].mean(1)
                paired.append(dict(layout=layout,pose=pose,reference=ref,ref_pose=rpose,n=len(d),
                    delta_pp=d.mean(),low95=np.percentile(boot,2.5),high95=np.percentile(boot,97.5),
                    wins=int((d>0).sum()),losses=int((d<0).sum())))
    pd.DataFrame(paired).to_csv(out/'paired.csv',index=False)
    table=wide.mean().unstack()
    table.to_csv(out/'historical_pct.csv')
    print('Historical F1 at 2.5 cm (%) | equal episode weights')
    labels=['learned','calibrated','true_position','true_heading','oracle']
    print(table[labels].round(3).to_string(),flush=True)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('Install matplotlib for PNG output')
        return
    fig,ax=plt.subplots(figsize=(10,5))
    for i,(name,color) in enumerate([('stable_fixed','#007d73'),('distance','#e58e36'),('polyline','#516995')]):
        ax.bar(np.arange(5)+(i-1)*.24,table.loc[name,labels],.235,label=name,color=color)
    ax.set_xticks(range(5))
    ax.set_xticklabels(['Original','Calibrated','True position','True heading','Both true'])
    ax.set_ylabel('Historical F1 at 2.5 cm (%)')
    ax.set_title('256-byte geometry limit | %d episodes | last three groups use ground truth'%len(wide))
    ax.set_ylim(0,110)
    ax.legend(ncol=3,frameon=False)
    fig.tight_layout()
    fig.savefig(out/'pose_comparison.png',dpi=180)
    plt.close(fig)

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
    ap.add_argument('--force-replay',action='store_true')
    ap.add_argument('--screen-only',action='store_true')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--run',type=Path)
    args=ap.parse_args()
    global BUDGET,CAP
    BUDGET=args.budget; CAP=(BUDGET-2)//4
    poly_test();action_test();spectral_test();compact_test();test_pose()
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
    out=Path('v87h_b256_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    meta=dict(status='running',smoke=args.smoke,packet_limit_bytes=256,reference=str(rd),
              protected_hashes=hashes,primary='historical_only F2.5 episode mean, stable calibrated vs learned',
              note='Exploratory repeated layouts. Training CV screens an add-on to an already fitted predictor. Only learned and calibrated use no oracle pose. Packet cap excludes predictor and telemetry.')
    replay.write_json(out/'protocol.json',meta)
    def predict(t,pos,yaw,cmd,key,u):
        _,i,j,dt=key
        f,move,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,dt,cal)
        check(np.array_equal(u,plan),'Plan drift')
        res=a.predict(motion,f)
        pc=pos[i]+(move+complex(*res[:2]))*np.exp(1j*yaw[i])
        ph=yaw[i]+angle+res[2]
        return pc,ph,np.r_[inputs(t,pos,yaw,i,move,angle),physics(t,yaw,i,angle)]
    X=[];Y=[];episodes=[];groups=[];channels=[];training=[]
    for r in train.itertuples(index=False):
        d,t,pos,yaw,cmd=v.telemetry(r)
        raw=pd.read_csv(Path(r.path)/'data.csv',low_memory=False)
        stream=sensors(raw,d,t)
        import re
        for col in raw.columns:
            z=pd.to_numeric(raw[col],errors='coerce').replace([np.inf,-np.inf],np.nan).dropna()
            channels.append(dict(episode=r.episode,channel=col,numeric=len(z),rows=len(raw),
                varying=z.nunique()>1,motion=bool(re.search('rpm|wheel|motor|yaw|gyro|slip|angular|steer|speed|accel|time|veloc',col,re.I))))
        print('Screening',r.episode,flush=True)
        for _,u,_,_,key in b.a.read(r,cal):
            sig,i,j,dt=key
            if dt!=2.:continue
            check(sig==r.sha256 and i<j,'Training identity')
            pc,ph,x=predict(t,pos,yaw,cmd,key,u)
            err=(pos[j]-pc)*np.exp(-1j*yaw[i])
            X.append(np.r_[x,history(stream,i)]);Y.append([err.real,err.imag,wrap(yaw[j]-ph)])
            training.append(dict(episode=r.episode,anchor=i,target=j,duration_s=float(t[j]-t[i]),
                signed_error_deg=np.rad2deg(wrap(yaw[j]-ph)),rate_gap_deg_s=np.rad2deg(x[14]),
                turn_deg=np.rad2deg(x[2])))
            episodes.append(sig);groups.append(r.group)
    check(len(X)>0,'No training windows')
    xx=np.array(X)
    coverage={key:int(np.isfinite(design(xx,key)).all(1).sum()) for key in BLOCKS}
    print('Usable training windows by sensor',coverage)
    meta.update(channel_order=CHANNELS,coverage=coverage,history_seconds=1.,strictly_past=True)
    model,alpha,scores=select(np.array(X),np.array(Y),np.array(episodes),np.array(groups))
    np.savez(out/'pose_fit.npz',mu=model[0],sd=model[1],coef=model[2],kind=model[3],param=alpha)
    pd.DataFrame(scores).to_csv(out/'train_screen.csv',index=False)
    meta.update(train_windows=len(X),train_episodes=len(set(episodes)),param=alpha,model=model[3],
                fit_array_bytes=sum(z.nbytes for z in model[:3]))
    pd.DataFrame(training).to_csv(out/'training_errors.csv',index=False)
    fields=pd.DataFrame(channels)
    fields.to_csv(out/'telemetry_inventory.csv',index=False)
    print('Varying motion fields (inventory only):',sorted(fields[fields.motion & fields.varying].channel.unique()))
    print('Train windows',len(X),'episodes',len(set(episodes)))
    print(pd.DataFrame(scores).sort_values('heading_mae_deg').round(5).to_string(index=False))
    print('Best candidate',min(scores[1:],key=lambda r:r['heading_mae_deg']))
    print('ACTIVE',model[3],'| parameter is ridge penalty')
    if args.screen_only or (model[3]=='baseline' and not args.force_replay):
        if model[3]=='baseline':print('No 1% reduction in heading MAE. Skipping unchanged evaluation. Use --force-replay for diagnostics.')
        check(all(sha(f)==digest for f,digest in hashes.items()),'Protected input changed')
        meta.update(status='screen_only')
        replay.write_json(out/'protocol.json',meta)
        print('Saved',out.resolve())
        return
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
            stream=sensors(pd.read_csv(ep/'data.csv',low_memory=False),d,t)
            idx=v.load(ep/'world_model/index.json')
            records={v.key(z['image']):z for z in idx['records']}
            clouds=w.depth(ep,d,t,records)
            road=h.perimeter(ep,idx,[records[v.key(name)] for name in d.image])
            data=sorted([z for z in b.a.read(r,cal) if z[4][3]==2.],key=lambda z:z[4][1])
            cursor=0
            st=struct.pack('<Hhh',0,0,0)
            dist=poly=struct.pack('<H',0)
            for x,u,y,_,key in (data[:1] if args.smoke else data):
                sig,i,j,dt=key
                check(sig==r.sha256 and cursor<=i<j,'Window mismatch')
                while cursor<i:
                    cloud=np.asarray(clouds[cursor],complex)
                    st=stable_update(st,cloud)
                    poly=poly_update(poly,cloud)
                    dist=poly_update(dist,cloud,'distance',pos[cursor],yaw[cursor])
                    check(max(map(len,[st,poly,dist]))<=256,'Packet overflow')
                    cursor+=1
                info=dict(zip(ids,[rr.episode,road_id,i,j]))
                sizes=dict(stable_bytes=len(st),polyline_bytes=len(poly),distance_bytes=len(dist))
                check(all(expected.loc[tuple(info.values()),k]==val0 for k,val0 in sizes.items()),'V87a byte drift')
                packets.append(dict(**info,**sizes))
                arms={}
                for name,z,offset in [('stable_fixed',compact_decode(st),fixed),('distance',poly_decode(dist),fits['distance'][0]),('polyline',poly_decode(poly),fits['polyline'][0])]:
                    arms[name]=z+offset*original.features(z,pos[i])[1]
                pc,ph,feat=predict(t,pos,yaw,cmd,key,u)
                delta=corrected(model,np.r_[feat,history(stream,i)][None])[0]
                tc,th=pos[j],yaw[j]
                poses=pose_set(pc,ph,tc,th,yaw[i],delta)
                for deg in (.25,.5,1.,2.,3.):
                    for sign in (-1,1):
                        poses[f'heading_oracle_{sign*deg:+g}deg']=(pc,th+np.deg2rad(sign*deg))
                for pose in ('learned','calibrated'):
                    center,angle=poses[pose]
                    errors.append(dict(**info,pose=pose,position_cm=100*abs(center-tc),heading_deg=abs(np.rad2deg(wrap(angle-th)))))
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
    new=df[df.pose.isin(['learned','oracle'])].set_index(keys).sort_index()
    check(old.index.is_unique and new.index.is_unique,'Duplicate keys')
    if args.smoke:old=old.loc[new.index]
    pd.testing.assert_frame_equal(new,old[new.columns],check_dtype=False,rtol=1e-10,atol=1e-10)
    check(all(sha(f)==digest for f,digest in hashes.items()),'Protected input changed')
    print('V87a matched metrics and packet length replay passed',flush=True)
    df.to_csv(out/'audit_windows.csv',index=False)
    pd.DataFrame(packets).to_csv(out/'packet_bytes.csv',index=False)
    err=pd.DataFrame(errors)
    err.to_csv(out/'pose_errors.csv',index=False)
    print(err.groupby(['episode','pose'])[['position_cm','heading_deg']].mean().groupby('pose').mean())
    fields=['episode','region','arm','pose','target_kind','nx','ny','d20_sum','e20_sum']+[p+str(tol) for tol in h.TOLS for p in ('px','ry')]
    result=pd.concat([h.aggregate(g[fields]).assign(layout=k) for k,g in df.groupby('layout')],ignore_index=True)
    result.to_csv(out/'audit_episodes.csv',index=False)
    result.groupby(['layout','pose','region','arm'])[['F1.25','F2.5','F5','F10']].mean().to_csv(out/'audit_summary.csv')
    report(result,out)
    meta.update(status='complete',windows=len(packets),episodes=df.episode.nunique())
    replay.write_json(out/'protocol.json',meta)
    print('Saved',out.resolve())

if __name__=='__main__':main()
