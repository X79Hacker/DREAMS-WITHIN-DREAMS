"""V87d: matched stable memory with cap 14 and two-step harmonic lookahead; frozen corrections."""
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

def displacement(z, ref, n, moved):
    # Fixed oracle nearest correspondence; normal oriented as V77A.
    good=abs(n)>0
    g=(z-ref)[good]; e=(moved-z)[good]; n=n[good]
    gn=(g*n.conj()).real; gt=(g*n.conj()).imag
    en=(e*n.conj()).real; et=(e*n.conj()).imag
    def mean(x): return float(np.mean(x)) if len(x) else np.nan
    return dict(normal_points=len(n),normal_cm=100*mean(gn),tangent_cm=100*mean(gt),
        abs_normal_cm=100*mean(abs(gn)),abs_tangent_cm=100*mean(abs(gt)),
        pose_normal_cm=100*mean(en),pose_tangent_cm=100*mean(et),
        cancellation_cm2=-20000*mean((g*e.conj()).real),
        geometry_mse_cm2=10000*mean(abs(g)**2),pose_mse_cm2=10000*mean(abs(e)**2),
        combined_mse_cm2=10000*mean(abs(g+e)**2))

def self_test():
    z=np.arange(40)*.025+.5j; ref=z+.06j; n=np.ones(len(z))*1j
    moved=world(local(z,-.06j,0),0j,0)
    d=displacement(z,ref,n,moved)
    check(np.isclose(d['normal_cm'],-6) and np.isclose(d['combined_mse_cm2'],0),'Cancellation test')
    check(np.isclose(d['cancellation_cm2'],72),'Cross term test')
    check(np.allclose(world(local(z,3+2j,.4),3+2j,.4),z),'Rigid transform test')
    check(displacement(z[:0],ref[:0],n[:0],z[:0])['normal_points']==0,'Empty test')
    print('Synthetic displacement, cancellation, transform and empty tests passed')

AGE_EDGES = (0., 1., 2., 4., 8., 16., np.inf)
AGE_LABELS = ('0-1s','1-2s','2-4s','4-8s','8-16s','16s+')

def observe(last, road_tree, cloud, time, radius):
    # Evaluation-only visibility proxy: a depth sample near a map point.
    for ids in road_tree.query_ball_point(original_xy(cloud), radius):
        last[ids] = time

def original_xy(z):
    z=np.asarray(z,complex)
    return np.column_stack((z.real,z.imag))

def age_mask(last, now, lo, hi):
    age=now-last
    return np.isfinite(last)&(age>=lo)&(age<hi)

def retention_self_test():
    road=np.array([0j,1+0j,2+0j]); last=np.full(3,-np.inf)
    tree=cKDTree(original_xy(road))
    observe(last,tree,np.array([0j,1+0j]),0.,.05)
    observe(last,tree,np.array([1+0j]),3.,.05)
    check(age_mask(last,4.,4.,8.).tolist()==[True,False,False],'Age bin test')
    check(age_mask(last,4.,1.,2.).tolist()==[False,True,False],'Refresh test')
    observe(last,tree,np.empty(0,complex),4.,.05)
    check(not age_mask(last,4.,0.,np.inf)[2],'Never seen test')
    print('Retention age, refresh, empty and never-seen tests passed')

def path_clearance(points, start, heading, distance):
    """Exact point-to-straight-segment distance, metres; empty means unknown."""
    points=np.asarray(points,complex)
    if not len(points):return np.nan
    z=(points-start)*np.exp(-1j*heading)
    return float(np.min(abs(z-np.clip(z.real,-distance,0.))))

def reverse_self_test():
    check(np.isclose(path_clearance([-0.5+.2j],0j,0.,1.),.2),'Side clearance')
    check(np.isclose(path_clearance([-1.3+0j],0j,0.,1.),.3),'Endpoint clearance')
    check(np.isnan(path_clearance([],0j,0.,1.)),'Unknown clearance')
    check(np.isclose(path_clearance([.5j-.2],0j,0.,1.),path_clearance([( .5j-.2)*np.exp(.7j)+2j],2j,.7,1.)),'Rotation invariance')
    print('Reverse segment clearance tests passed')

def visual(out, ep, image_name, key, start, heading, road, last, recent, arms, radius):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    folder=out/'visuals'; folder.mkdir(exist_ok=True)
    fig, axs=plt.subplots(2,3,figsize=(16,10),constrained_layout=True)
    ax=axs[0,0]; ax.axis('off'); ax.set_title('Anchor camera (display only)')
    name=Path(str(image_name)).name
    candidates=[ep/str(image_name),ep/name]+list(ep.rglob(name))
    image=next((f for f in candidates if f.is_file()),None)
    if image is not None:
        try: ax.imshow(plt.imread(image))
        except Exception:
            from PIL import Image
            ax.imshow(Image.open(image).convert('RGB'))
    else: ax.text(.5,.5,'Camera image not found: '+name,ha='center',wrap=True)
    def scatter(ax,z,**kw):
        z=local(np.asarray(z,complex),start,heading); ax.scatter(z.real,z.imag,**kw)
    def base(ax,title):
        ax.set_title(title); ax.set_aspect('equal'); ax.set_xlim(-2,2); ax.set_ylim(-2,2)
        ax.set_xlabel('Forward (m)'); ax.set_ylabel('Lateral (m)'); ax.grid(alpha=.2)
        ax.plot(0,0,'k^',markersize=8)
    ax=axs[0,1]; base(ax,'Reference perimeter + last depth cloud'); scatter(ax,road,s=3,c='0.65'); scatter(ax,recent,s=5,c='tab:blue')
    ax=axs[0,2]; base(ax,'Frozen 1 KiB decoded geometry'); scatter(ax,road,s=3,c='0.8'); scatter(ax,arms['fixed'],s=5,c='tab:orange',label='Fixed'); scatter(ax,arms['learned'],s=4,c='tab:blue',label='Learned'); ax.legend()
    ax=axs[1,0]; base(ax,'Previously observed reference (age proxy)'); scatter(ax,road,s=3,c='0.85'); scatter(ax,road[np.isfinite(last)],s=5,c='tab:green'); scatter(ax,recent,s=3,c='tab:blue')
    ax=axs[1,1]; base(ax,'Nominal reverse candidates (mean clearance)'); scatter(ax,road,s=3,c='0.75'); scatter(ax,arms['learned'],s=3,c='tab:blue')
    for distance in (.25,.5,1.):
        for offset in (-15.,0.,15.):
            angle=heading+np.radians(offset); end=-distance*np.exp(1j*np.radians(offset))
            f=path_clearance(arms['fixed'],start,angle,distance); l=path_clearance(arms['learned'],start,angle,distance)
            go=np.isfinite(f+l) and (f+l)/2>radius+.025
            ax.plot([0,end.real],[0,end.imag],color='tab:green' if go else 'tab:red',alpha=.65)
    ax=axs[1,2]; base(ax,'Learned point-to-reference error (cm)'); scatter(ax,road,s=3,c='0.85')
    z=arms['learned']
    if len(z) and len(road):
        err=cKDTree(original_xy(road)).query(original_xy(z))[0]*100
        zz=local(z,start,heading); sc=ax.scatter(zz.real,zz.imag,c=err,s=8,cmap='magma',vmin=0,vmax=20); fig.colorbar(sc,ax=ax,label='cm (clipped at 20)')
    fig.suptitle(f'{ep.name} | anchor {key[1]} | target {key[2]} | external candidate (independence unverified)')
    fig.savefig(folder/f'{ep.name}_anchor_{key[1]:05d}.png',dpi=140); plt.close(fig)


# Persistent baseline state is only the serialized packet. Fixed 1 cm grid,
# signed int16 world coordinates; two-byte count, four bytes per point.
import struct
BUDGET=1024
CAP=(BUDGET-2)//4

def point_decode(packet):
    n=struct.unpack_from('<H',packet)[0]
    check(len(packet)==2+4*n and n<=CAP,'Invalid point packet')
    a=np.frombuffer(packet,dtype='<i2',offset=2).reshape(-1,2)
    return (a[:,0].astype(float)+1j*a[:,1].astype(float))*.01

def point_update(packet,cloud,mode):
    z=np.r_[point_decode(packet),np.asarray(cloud,complex)]
    check(np.isfinite(z).all(),'Nonfinite input')
    a=np.rint(original_xy(z)*100)
    check(np.all((a>=-32768)&(a<=32767)),'Point quantization overflow')
    a=a.astype('<i2')
    # Keep the last occurrence of each coordinate, in temporal order.
    _,idx=np.unique(a[::-1],axis=0,return_index=True)
    a=a[np.sort(len(a)-1-idx)]
    if len(a)>CAP:
        if mode=='recent': a=a[-CAP:]
        else:
            # Greedy farthest-point coverage, deterministic; no hidden state.
            f=a.astype(float); center=f.mean(axis=0)
            k=int(np.argmax(np.sum((f-center)**2,axis=1)))
            chosen=[]; dist=np.full(len(f),np.inf)
            for _ in range(CAP):
                chosen.append(k)
                dist=np.minimum(dist,np.sum((f-f[k])**2,axis=1));dist[chosen]=-1
                k=int(np.argmax(dist))
            a=a[np.sort(chosen)]
    result=struct.pack('<H',len(a))+a.astype('<i2').tobytes()
    check(len(result)<=BUDGET,'Point budget exceeded')
    return result

def point_test():
    for mode in ('recent','coverage'):
        p=struct.pack('<H',0)
        check(len(point_decode(p))==0,'Empty point packet')
        z=np.arange(600)*.01+1j
        p=point_update(p,z,mode)
        check(len(p)==2+4*CAP and len(point_decode(p))==CAP,'Capacity test')
        check(p==point_update(p,[],mode),'Empty update stability')
        check(np.allclose(point_decode(point_update(struct.pack('<H',0),[.123+.456j],mode)),[.12+.46j]),'Quantization test')
    print('Point baseline packet tests passed')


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


def distances(a,b):
    if not len(a) or not len(b): return float('nan'),float('nan')
    d=cKDTree(original_xy(b)).query(original_xy(a))[0]
    return float(np.mean(d)*100),float(np.mean(d<=.025))

def float_fit(q,k):
    if len(q)==1:return q.copy()
    t=np.r_[0,np.cumsum(abs(np.diff(q)))];t/=t[-1]
    A=np.sin(np.pi*t[:,None]*np.arange(1,k+1))
    c=np.linalg.lstsq(A,q-q[0]-(q[-1]-q[0])*t,rcond=1e-6)[0] if k else np.empty(0,complex)
    return spectral_eval((q[0],q[-1],c),t)

def inspect_packet(state,key):
    chains,selected,packet=state
    chosen={id(r[0]):r for r in selected}; rows=[]
    for i,q in enumerate(chains):
        r=chosen.get(id(q)); k=r[1] if r else 0
        row=dict(**key,chain=i,points=len(q),length_m=float(sum(abs(np.diff(q)))),retained=r is not None,harmonics=k,record_bytes=len(r[2]) if r else 0)
        if len(q)>2:
            d=np.diff(q);row['max_turn_deg']=float(np.max(abs(np.angle(d[1:]/d[:-1])))*180/np.pi)
        for h in (0,1,2,4,8,12,16,32):
            pred=float_fit(q,min(h,max(0,len(q)-2)))
            row[f'float_rmse_cm_k{h}']=float(np.sqrt(np.mean(abs(pred-q)**2))*100)
        if r:
            pred=float_fit(q,k);row['allocated_float_rmse_cm']=float(np.sqrt(np.mean(abs(pred-q)**2))*100)
            row['allocated_quantized_rmse_cm']=float(np.sqrt(r[3]/len(q))*100)
        rows.append(row)
    z=np.concatenate(chains) if chains else np.empty(0,complex); dec=spectral_decode(packet)
    a,b=distances(z,dec);c,d=distances(dec,z)
    return rows,dict(**key,packet_bytes=len(packet),chains=len(chains),retained_chains=len(selected),input_points=len(z),retained_input_points=sum(len(r[0]) for r in selected),decoded_points=len(dec),input_to_decode_cm=a,input_recall_2p5=b,decode_to_input_cm=c,decode_precision_2p5=d)

def drift_audit(packet,key):
    global AUDIT_STATE
    saved=AUDIT_STATE; original=spectral_decode(packet);p=packet;rows=[]
    try:
        for i in range(101):
            if i in (0,1,5,10,25,50,100):
                z=spectral_decode(p);a,b=distances(original,z);c,d=distances(z,original)
                rows.append(dict(**key,cycle=i,bytes=len(p),original_to_decode_cm=a,recall_2p5=b,decode_to_original_cm=c,precision_2p5=d))
            if i<100:p=spectral_update(struct.pack('<H',0),spectral_decode(p))
    finally:AUDIT_STATE=saved
    return rows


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
        check(not flag&128 and (k<=14 or k==15),'Invalid compact flag')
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


def adaptive_encode(chains,mode,origin=None):
    z=np.concatenate(chains); a=np.rint(original_xy(z)*100).astype(int)
    if origin is None: origin=np.rint((a.min(axis=0)+a.max(axis=0))/2).astype(int)
    selected=[];used=6
    for q in chains:
        rec,e,h=compact_record(q,0,origin,mode)
        if used+len(rec)<=BUDGET:selected.append([q,0,rec,e,h]);used+=len(rec)
    while True:
        best=None
        for i,(q,k,rec,e,h) in enumerate(selected):
            for nk in range(k+1,min(k+2,14,len(q)-2)+1):
                new,err,nh=compact_record(q,nk,origin,mode)
                if new is None:continue
                cost=len(new)-len(rec)
                if used+cost>BUDGET or e-err<=1e-10:continue
                score=(e-err)/max(1,cost)
                if best is None or score>best[0]:best=(score,i,new,err,nh,cost,nk)
        if best is None:break
        _,i,new,e,h,cost,nk=best;selected[i][1]=nk;selected[i][2:]=[new,e,h];used+=cost
    packet=struct.pack('<Hhh',len(selected),*origin)+b''.join(r[2] for r in selected)
    check(len(packet)==used<=BUDGET,'Compact budget');compact_records(packet)
    return packet,selected


OLD_MODES=('endpoint','coefficient','combined')
MODES=OLD_MODES+('stable',)
ALL_MODES=MODES+('adaptive',)
ADAPTIVE=False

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
    if mode=='adaptive':
        global ADAPTIVE
        previous=ADAPTIVE; ADAPTIVE=True
        try:return stable_update(packet,cloud)
        finally:ADAPTIVE=previous
    if not len(cloud):return packet
    spectral_update(struct.pack('<H',0),np.r_[compact_decode(packet),cloud])
    chains=AUDIT_STATE[0]
    return compact_encode(chains,mode)[0]

def compact_test():
    empty=struct.pack('<Hhh',0,0,0)
    for mode in ALL_MODES:
        p=empty
        for j in range(4):
            q=np.linspace(0,1,101)+1j*(3+j*.03+.1*np.sin(np.linspace(0,3,101)))
            new=compact_update(p,q,mode)
            check(new==compact_update(p,q,mode) and len(new)<=BUDGET,'Compact deterministic budget')
            check(len(compact_decode(new))>0 and compact_update(new,[],mode)==new,'Compact decode/no-op')
            p=new
    print('Compact recurrent synthetic tests passed')


from collections import Counter
AUDIT_UPDATES=[]
AUDIT_DRIFT=[]
AUDIT_CONTEXT=None
ENCODE_EVENTS=[]
_original_encode=compact_encode
_original_stable=stable_update

def raw_records(packet):
    compact_records(packet)
    n,ox,oy=struct.unpack_from('<Hhh',packet); off=6; result=[]
    for _ in range(n):
        flag=packet[off]; k=flag&15
        size=1+(4 if flag&16 else 2)+(0 if k==15 else (4 if flag&32 else 2)+2*k*(2 if flag&64 else 1))
        result.append(packet[off:off+size]); off+=size
    check(off==len(packet),'Raw record parse')
    return (ox,oy),result

def compact_encode(chains,mode,origin=None):
    packet,selected=(adaptive_encode if ADAPTIVE else _original_encode)(chains,mode,origin)
    if AUDIT_CONTEXT is not None and mode=='combined':
        _,ox,oy=struct.unpack_from('<Hhh',packet); origin=np.array([ox,oy])
        remaining=BUDGET-len(packet); positive=0; affordable=0; capped=0
        for q,k,rec,e,h in selected:
            if k>=min(14 if ADAPTIVE else 12,len(q)-2): capped+=1; continue
            new,err,_=compact_record(q,k+1,origin,mode)
            if new is not None and e-err>1e-10:
                positive+=1; affordable+=int(len(new)-len(rec)<=remaining)
        ENCODE_EVENTS.append(dict(fit_budget=BUDGET,fit_bytes=len(packet),candidate_chains=len(chains),selected_chains=len(selected),capped_chains=capped,positive_next_harmonics=positive,affordable_next_harmonics=affordable))
    return packet,selected

def stable_update(packet,cloud):
    ENCODE_EVENTS.clear()
    result=_original_stable(packet,cloud)
    if AUDIT_CONTEXT is None:return result
    origin,old=raw_records(packet); new_origin,new=raw_records(result)
    common=Counter(old)&Counter(new) if origin==new_origin else Counter()
    unaffected=[]; old_points=compact_decode(packet); new_points=compact_decode(result)
    cloud=np.asarray(cloud,complex)
    tree=cKDTree(original_xy(cloud)) if len(cloud) else None
    for raw in old:
        z=compact_decode(struct.pack('<Hhh',1,*origin)+raw)
        if tree is None or np.min(tree.query(original_xy(z))[0])>LINK:unaffected.append(raw)
    preserved=Counter(unaffected)&common
    def count(c):return sum(c.values())
    def bytecount(c):return sum(len(k)*v for k,v in c.items())
    _,old_recall=distances(old_points,new_points); _,new_recall=distances(cloud,new_points)
    _,input_precision=distances(new_points,np.r_[old_points,cloud])
    row=dict(**AUDIT_CONTEXT,cloud_points=len(cloud),old_bytes=len(packet),new_bytes=len(result),unused_bytes=BUDGET-len(result),old_records=len(old),new_records=len(new),unaffected_records=len(unaffected),unchanged_records=count(common),unchanged_record_bytes=bytecount(common),unaffected_preserved=count(preserved),unaffected_preserved_bytes=bytecount(preserved),old_geometry_recall_2p5=old_recall,new_observation_recall_2p5=new_recall,input_precision_2p5=input_precision,harmonics=sum((r[0]&15) for r in new if (r[0]&15)!=15),zero_harmonic_records=sum((r[0]&15)==0 for r in new),singleton_records=sum((r[0]&15)==15 for r in new),origin_changed=origin!=new_origin)
    if ENCODE_EVENTS:row.update(ENCODE_EVENTS[-1])
    AUDIT_UPDATES.append(row)
    return result

def audit_drift(packet,key):
    global AUDIT_CONTEXT,AUDIT_STATE
    saved=AUDIT_CONTEXT; state=AUDIT_STATE; AUDIT_CONTEXT=None
    try:
        original=compact_decode(packet); p=packet
        for cycle in range(101):
            if cycle in (0,1,5,10,25,50,100):
                z=compact_decode(p); a,b=distances(original,z); c,d=distances(z,original)
                AUDIT_DRIFT.append(dict(**key,cycle=cycle,packet_bytes=len(p),recall_2p5=b,precision_2p5=d,original_to_decode_cm=a,decode_to_original_cm=c,empty_update_identical=stable_update(packet,[])==packet))
            if cycle<100:p=compact_update(struct.pack('<Hhh',0,0,0),compact_decode(p),'combined')
    finally:AUDIT_CONTEXT=saved; AUDIT_STATE=state

def instrumentation_test():
    global AUDIT_CONTEXT
    AUDIT_CONTEXT=dict(episode='synthetic',layout='synthetic',frame=0)
    p=struct.pack('<Hhh',0,0,0); q=np.linspace(0,1,101)+1j
    p=stable_update(p,q); p2=stable_update(p,q+3j)
    check(len(p2)<=BUDGET and AUDIT_UPDATES[-1]['unaffected_preserved']>0,'Preservation instrumentation test')
    check(stable_update(p2,[])==p2,'Empty instrumentation test')
    AUDIT_CONTEXT=None; AUDIT_UPDATES.clear(); ENCODE_EVENTS.clear()
    print('V87c instrumentation tests passed')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inventory',type=Path)
    ap.add_argument('--reference-v87',type=Path)
    ap.add_argument('--reference-v86f',type=Path)
    ap.add_argument('--reference-v86',type=Path,required=False)
    ap.add_argument("--reference-v84",type=Path)
    ap.add_argument("--extent",type=float,default=2.)
    ap.add_argument('--run',type=Path)
    ap.add_argument('--reference-v78',type=Path)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--source-self-test',action='store_true')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--visual-stride',type=int,default=1)
    ap.add_argument('--observation-radius-cm',type=float,default=5.)
    ap.add_argument('--radius-m',type=float,required=False,default=.20,help='Assumed circular robot radius; replace with measured radius')
    ap.add_argument("--budget",type=int,choices=[128,256,512,768,1024],default=1024)
    ap.add_argument("--reference-v81b",type=Path)
    ap.add_argument("--reference-v82a",type=Path)
    ap.add_argument("--reference-v80b",type=Path,required=False)
    args=ap.parse_args();
    global BUDGET,CAP
    BUDGET=args.budget; CAP=(BUDGET-2)//4
    self_test(); retention_self_test(); reverse_self_test(); point_test(); poly_test(); action_test()
    check(np.isfinite(args.radius_m) and args.radius_m>0,'Invalid robot radius')
    check(np.isfinite(args.observation_radius_cm) and args.observation_radius_cm>0,'Invalid observation radius')
    audit_test(); spectral_test(); compact_test(); instrumentation_test()
    q=np.linspace(0,1,101)+.1j*np.sin(14*np.pi*np.linspace(0,1,101))
    rec,_,_=compact_record(q,14,np.array([0,0]),'combined')
    packet=struct.pack('<Hhh',1,0,0)+rec
    if len(packet)<=BUDGET:check(len(compact_records(packet)[0][2])==14,'Extended harmonic decode')
    print('V87d adaptive synthetic checks passed',flush=True)
    if args.self_test:return
    check(args.visual_stride>0,"Invalid visual stride")
    import torch
    import dwd_v77a as original
    import dwd_v78a as replay
    import dwd_v76b as h
    a,b,base_codec,p,v,w,D=h.a,h.b,h.c,h.p,h.v,h.w,h.D
    sha=replay.sha
    # V75D explicitly uses LIMIT for base update, packing and decoding.
    check(Path(D.__file__).stem=='dwd_v75d' and D.LIMIT==1024 and D.c is base_codec,
          'Unexpected V75D codec or base module')
    if args.source_self_test:
        replay.source_self_test(original,h);return
    D.LIMIT=BUDGET
    def fine_update(packet,q,time):
        return D.update(packet,q,time,True)
    # Exercise actual base codec before any dataset fitting.
    rng=np.random.default_rng(81)
    raw=fine=p.empty()
    for i in range(8):
        q=(rng.uniform(-1,1,120)+1j*rng.uniform(-1,1,120)) if i!=1 else np.empty(0,complex)
        raw=base_codec.update(raw,q,float(i),BUDGET,'fourier_residual')
        fine=fine_update(fine,q,float(i))
        check(D.unpack(fine)[0]==raw and max(len(raw),len(fine))<=BUDGET,'Actual codec budget/replay preflight failed')
        h.packet_points(fine)
    print('Actual V75D codec budget preflight passed:',BUDGET,flush=True)

    check(args.reference_v78 is not None,'Supply --reference-v78 pointing to completed V78A output')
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
    checkpoint=reference/'exact/geometry_fit.npz'
    with np.load(checkpoint,allow_pickle=False) as f:
        coef=f['coefficients'].copy();fixed=float(f['fixed_m'])
    check(coef.shape==(5,) and np.isfinite(coef).all() and np.isfinite(fixed),'Invalid frozen fit')
    coef.setflags(write=False)
    files += [checkpoint,reference/'protocol.json',reference/'windows.csv',Path(__file__)]
    files += [Path(m.__file__) for name,m in list(sys.modules.items()) if name.startswith('dwd_') and getattr(m,'__file__',None)]
    hashes.update({str(f.resolve()):sha(f) for f in files})
    for f,digest in protocol['protected_hashes'].items():
        check(Path(f).is_file() and sha(f)==digest,'V78A protected input drift: '+f)
    hashes.update(protocol['protected_hashes'])
    out=Path('v87d_b'+str(BUDGET)+'_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    replay.write_json(out/'protocol.json',dict(status='running',reference=reference,smoke=args.smoke,packet_limit_bytes=BUDGET,coefficients=coef.tolist(),fixed_m=fixed,protected_hashes=hashes))
    chain_rows=[]; stage_rows=[]; drift_rows=[]; timing=[]
    def windows(r):
        global AUDIT_STATE,AUDIT_CONTEXT
        AUDIT_STATE=None
        drift_done=False
        ep=Path(r.path)
        d,t,pos,yaw,cmd=v.telemetry(r)
        idx=v.load(ep/'world_model/index.json')
        records={v.key(z['image']):z for z in idx['records']}
        clouds=w.depth(ep,d,t,records)
        road=h.perimeter(ep,idx,[records[v.key(name)] for name in d.image])
        tree=cKDTree(original.xy(road))
        data=sorted([z for z in b.a.read(r,cal) if z[4][3]==2.],key=lambda z:z[4][1])
        if not data:
            print('WARNING: No eligible 2s windows for '+str(r.episode), flush=True)
            return
        raw=fine=p.empty();cursor=0
        compact_packets={m:struct.pack("<Hhh",0,0,0) for m in ALL_MODES}
        spectral_packet=recent_packet=coverage_packet=poly_packet=action_packet=distance_packet=struct.pack('<H',0)
        last=np.full(len(road),-np.inf)
        for x,u,y,_,key in (data[:1] if args.smoke and r.role=="external_candidate" else data):
            sig,i,j,dt=key
            check(sig==r.sha256 and j>i and cursor<=i,'Window identity/clock')
            while cursor<i:
                q=np.asarray(clouds[cursor],complex);time=float(t[cursor])
                observe(last,tree,q,time,args.observation_radius_cm/100)
                import time as clock
                tick=clock.perf_counter()
                spectral_packet=spectral_update(spectral_packet,q)
                baseline_elapsed=clock.perf_counter()-tick
                tick=clock.perf_counter()
                for m in ALL_MODES:
                    AUDIT_CONTEXT=dict(episode=r.episode,layout=r.family,frame=cursor,variant=m) if m in ("stable","adaptive") else None
                    tick=clock.perf_counter();compact_packets[m]=compact_update(compact_packets[m],q,m)
                    AUDIT_CONTEXT=None
                    timing.append(dict(episode=r.episode,frame=cursor,mode=m,seconds=clock.perf_counter()-tick,baseline_seconds=baseline_elapsed,packet_bytes=len(compact_packets[m])))
                poly_packet=poly_update(poly_packet,q)
                action_packet=poly_update(action_packet,q,"action",pos[cursor],yaw[cursor])
                distance_packet=poly_update(distance_packet,q,"distance",pos[cursor],yaw[cursor])
                recent_packet=point_update(recent_packet,q,'recent')
                coverage_packet=point_update(coverage_packet,q,'coverage')
                raw=base_codec.update(raw,q,time,BUDGET,'fourier_residual')
                fine=fine_update(fine,q,time)
                check(D.unpack(fine)[0]==raw and max(len(raw),len(fine))<=BUDGET,'Packet replay or budget')
                cursor+=1
            if not drift_done and len(compact_decode(compact_packets['stable'])):
                audit_drift(compact_packets['stable'],dict(episode=r.episode,layout=r.family,anchor=i));drift_done=True
            check(base_codec.decode(raw)[0]<t[i],'Historical packet includes anchor')
            coarse,q,_=h.packet_points(fine)
            X,n=original.features(q,pos[i])
            f,move,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,dt,cal)
            check(np.array_equal(u,plan),'Original plan drift')
            res=a.predict(motion,f)
            pc=pos[i]+(move+complex(*res[:2]))*np.exp(1j*yaw[i])
            ph=yaw[i]+angle+res[2]
            masks={k:z[0] for k,z in b.region_masks(torch.from_numpy(x[None]),(y[2]>0)[None]).items()}
            yield point_decode(recent_packet),point_decode(coverage_packet),len(recent_packet),len(coverage_packet),len(fine),str(d.image.iloc[i]),pos[i],float(yaw[i]),last.copy(),float(t[i]),key,coarse,q,X,n,road,tree,[('learned',pc,ph),('oracle',pos[j],yaw[j])],masks,y,np.asarray(clouds[i-1],complex) if i else np.empty(0,complex),poly_decode(poly_packet),len(poly_packet),poly_decode(action_packet),len(action_packet),poly_decode(distance_packet),len(distance_packet),poly_chains(poly_packet),spectral_decode(spectral_packet),len(spectral_packet),{m:compact_decode(pk) for m,pk in compact_packets.items()},{m:len(pk) for m,pk in compact_packets.items()}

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
    check(args.reference_v86 is not None,'Supply --reference-v86')
    rd86=args.reference_v86.resolve(); pr86=json.loads((rd86/'protocol.json').read_text())
    check(pr86['status']=='complete' and not pr86['smoke'] and pr86['packet_limit_bytes']==BUDGET and Path(pr86['reference']).resolve()==rd84,'Invalid V86 reference')
    for f,digest in pr86['protected_hashes'].items():
        check(Path(f).is_file() and sha(f)==digest,'V86 protected input drift: '+f)
    for f in ('protocol.json','spectral_fit.json','audit_windows.csv','packet_bytes.csv'):
        hashes[str(rd86/f)]=sha(rd86/f)
    fit=json.loads((rd86/'spectral_fit.json').read_text());sf=float(fit['fixed_m']);sc=np.asarray(fit['coefficients'],float)
    check(np.isfinite(sf) and sc.shape==(5,) and np.isfinite(sc).all(),'Invalid spectral fit')
    replay.write_json(out/'spectral_fit.json',fit)
    check(args.reference_v86f is not None,'Supply --reference-v86f')
    rd86f=args.reference_v86f.resolve();pr86f=json.loads((rd86f/'protocol.json').read_text())
    check(pr86f['status']=='complete' and not pr86f['smoke'] and pr86f['packet_limit_bytes']==BUDGET and Path(pr86f['reference']).resolve()==rd84,'Invalid V86f reference')
    for f,digest in pr86f['protected_hashes'].items():
        check(Path(f).is_file() and sha(f)==digest,'V86f protected input drift: '+f)
    hashes.update(pr86f['protected_hashes'])
    for f in ('protocol.json','audit_windows.csv','packet_bytes.csv','compact_fits.json'):
        hashes[str(rd86f/f)]=sha(rd86f/f)
    check(args.reference_v87 is not None,'Supply --reference-v87')
    rd87=args.reference_v87.resolve(); pr87=json.loads((rd87/'protocol.json').read_text())
    check(pr87['status']=='complete' and not pr87['smoke'] and pr87['packet_limit_bytes']==BUDGET and Path(pr87['reference']).resolve()==rd84,'Invalid V87 reference')
    for f,digest in pr87['protected_hashes'].items():
        check(Path(f).is_file() and sha(f)==digest,'V87 protected input drift: '+f)
    hashes.update(pr87['protected_hashes'])
    for f in ('protocol.json','audit_windows.csv','packet_bytes.csv','compact_fits.json'):
        hashes[str(rd87/f)]=sha(rd87/f)
    saved_fits=json.loads((rd87/'compact_fits.json').read_text())
    check(set(saved_fits)==set(MODES),'Invalid V87 fit keys')
    compact_fits={m:(float(f['fixed_m']),np.asarray(f['coefficients'],float)) for m,f in saved_fits.items()}
    check(all(np.isfinite(f) and c.shape==(5,) and np.isfinite(c).all() for f,c in compact_fits.values()),'Invalid V87 frozen fit')
    compact_fits['adaptive']=compact_fits['stable']
    saved_fits['adaptive']=saved_fits['stable']
    replay.write_json(out/'compact_fits.json',saved_fits)
    expected_packets=pd.read_csv(rd84/'packet_bytes.csv').set_index(['episode','layout','anchor','target'])
    check(expected_packets.index.is_unique,'Duplicate reference windows')
    check(args.extent>0 and np.isfinite(args.extent),'Invalid extent')
    from types import SimpleNamespace
    check(args.inventory is not None,'Supply --inventory V79A directory')
    inv=args.inventory.resolve()
    ip=json.loads((inv/'protocol.json').read_text())
    check(Path(ip['reference']).resolve()==reference and ip['split_sha256']==sha(run/'split.csv') and not ip['history_errors'],'Inventory reference mismatch')
    inventory=pd.read_csv(inv/'inventory.csv',dtype=str,keep_default_na=False)
    candidates=inventory[inventory.status=='review_candidate']
    check(len(candidates)>0 and not candidates.episode.duplicated().any(),'Invalid candidates')
    hashes.update({str(f):sha(f) for f in (inv/'protocol.json',inv/'inventory.csv')})
    rows=[]; nav=[]; counts=[]; seen=set(); budgets=[]
    for road_id,group in candidates.groupby('road',sort=True):
        for rr in (group.head(1) if args.smoke else group).itertuples(index=False):
            ep=Path(rr.path)
            gs=sorted(ep.glob('world_model/geometry/road_*.json'))
            check(len(gs)==1 and sha(gs[0])==rr.geometry_sha256 and gs[0].stem.split('_s100_')[0]==road_id,'Geometry changed')
            check(not rr.prior_roles and not rr.missing and rr.known_road_or_hash_overlap.lower()=='false','Candidate not eligible')
            # New episode identity is local to this audit, not a training split hash.
            r=SimpleNamespace(path=str(ep),episode=rr.episode,sha256=sha(ep/'data.csv'),family=road_id,group=road_id,role='external_candidate',status='native_candidate')
            check(r.sha256 not in set(train.sha256)|set(val.sha256),'Episode identity overlap')
            count=0
            for recent_points,coverage_points,recent_bytes,coverage_bytes,fourier_bytes,image_name,start,heading,last,now,key,coarse,q,X,n,road,tree,poses,masks,y,last_cloud,poly_points,poly_bytes,action_points,action_bytes,distance_points,distance_bytes,chains,spectral_points,spectral_bytes,compact_points,compact_bytes in windows(r):
                check(key not in seen,'Duplicate window');seen.add(key);count+=1
                arms=dict(coarse=coarse,detail=q,fixed=q+fixed*n,learned=original.correct(q,X,n,coef))
                ff,fc=fits['fourier']; arms.update(fourier_refit_fixed=q+ff*n,fourier_refit_learned=original.correct(q,X,n,fc))
                budgets.append(dict(episode=rr.episode,layout=road_id,anchor=key[1],target=key[2],recent_bytes=recent_bytes,coverage_bytes=coverage_bytes,fourier_bytes=fourier_bytes,polyline_bytes=poly_bytes,action_bytes=action_bytes,distance_bytes=distance_bytes,spectral_bytes=spectral_bytes,**{m+"_bytes":n for m,n in compact_bytes.items()}))
                arms.update(point_recent=recent_points,point_coverage=coverage_points,polyline=poly_points,action=action_points,distance=distance_points)
                for name,z in [('point_recent',recent_points),('point_coverage',coverage_points),('polyline',poly_points),('action',action_points),('distance',distance_points)]:
                    Xp,np_=original.features(z,start)
                    fp,cp=fits[name]
                    arms[name+'_fixed']=z+fp*np_
                    arms[name+'_learned']=original.correct(z,Xp,np_,cp)
                k=(rr.episode,road_id,key[1],key[2])
                expected=expected_packets.loc[k]
                if BUDGET==256: check(all(int(expected[n])==budgets[-1][n] for n in ('recent_bytes','coverage_bytes','fourier_bytes','polyline_bytes','action_bytes','distance_bytes')),'V84 packet length drift')
                check(max(v for k,v in budgets[-1].items() if k.endswith('_bytes'))<=BUDGET,'Budget exceeded')
                sx,sn=original.features(spectral_points,start)
                audit=dict(fourier=arms['fourier_refit_fixed'],polyline=arms['polyline_fixed'],point=arms['point_coverage_fixed'],distance=arms['distance_fixed'],action=arms['action_fixed'],spectral=spectral_points,spectral_fixed=spectral_points+sf*sn,spectral_learned=original.correct(spectral_points,sx,sn,sc))
                for m,z in compact_points.items():
                    px,pn=original.features(z,start);mf,mc=compact_fits[m]
                    audit.update({m:z,m+'_fixed':z+mf*pn,m+'_learned':original.correct(z,px,pn,mc),m+'_frozen':z+sf*pn})
                _,tc,th=poses[1];target=h.local(road,tc,th)
                for reg in h.REGIONS:
                    mask=masks[reg];ref=h.restrict(target,mask)
                    for mode,pp,hh in poses:
                        for name,z in audit.items():
                            rows.append(dict(episode=rr.episode,layout=road_id,anchor=key[1],target=key[2],region=reg,target_kind='perimeter',arm=name,pose=mode,decoded_count=len(z),**h.continuous(h.restrict(h.local(z,pp,hh),mask),ref)))
                if False:
                    audit_render(out,ep,key,start,heading,road,last_cloud,audit,args.extent)
            counts.append(dict(episode=rr.episode,layout=road_id,windows=count))
            print(road_id,rr.episode,count,flush=True)
    if not args.smoke and BUDGET==256:
        actual=pd.DataFrame(budgets).set_index(['episode','layout','anchor','target'])
        pd.testing.assert_frame_equal(actual[expected_packets.columns].sort_index(),expected_packets.sort_index(),check_dtype=False)
    check(all(sha(f)==digest for f,digest in hashes.items()),'Protected input changed')
    check(bool(rows),'No eligible windows')
    df=pd.DataFrame(rows)
    keys=['episode','layout','anchor','target','region','target_kind','arm','pose']
    old=pd.read_csv(rd86/'audit_windows.csv').set_index(keys).sort_index();new=df[~df.arm.str.startswith(ALL_MODES)].set_index(keys).sort_index()
    check(old.index.is_unique and new.index.is_unique,'Duplicate replay keys')
    if args.smoke:old=old.loc[new.index]
    pd.testing.assert_frame_equal(new,old[new.columns],check_dtype=False,rtol=1e-10,atol=1e-10)
    oldb=pd.read_csv(rd86/'packet_bytes.csv').set_index(['episode','layout','anchor','target']).sort_index()
    newb=pd.DataFrame(budgets).drop(columns=[m+"_bytes" for m in ALL_MODES]).set_index(oldb.index.names).sort_index()
    if args.smoke:oldb=oldb.loc[newb.index]
    pd.testing.assert_frame_equal(newb,oldb[newb.columns],check_dtype=False)
    print('V86 window metrics and packet lengths replay passed',flush=True)
    oldf=pd.read_csv(rd86f/'audit_windows.csv').set_index(keys).sort_index()
    newf=df[~df.arm.str.startswith(('stable','adaptive'))].set_index(keys).sort_index()
    if args.smoke:oldf=oldf.loc[newf.index]
    pd.testing.assert_frame_equal(newf,oldf[newf.columns],check_dtype=False,rtol=1e-10,atol=1e-10)
    oldfb=pd.read_csv(rd86f/'packet_bytes.csv').set_index(oldb.index.names).sort_index()
    newfb=pd.DataFrame(budgets).drop(columns=['stable_bytes','adaptive_bytes']).set_index(oldb.index.names).sort_index()
    if args.smoke:oldfb=oldfb.loc[newfb.index]
    pd.testing.assert_frame_equal(newfb,oldfb[newfb.columns],check_dtype=False)
    print('V86f exact metric and packet-length replay passed',flush=True)
    old87=pd.read_csv(rd87/'audit_windows.csv').set_index(keys).sort_index()
    new87=df[~df.arm.str.startswith('adaptive')].set_index(keys).sort_index()
    old87b=pd.read_csv(rd87/'packet_bytes.csv').set_index(oldb.index.names).sort_index()
    new87b=pd.DataFrame(budgets).drop(columns=['adaptive_bytes']).set_index(oldb.index.names).sort_index()
    if args.smoke:old87=old87.loc[new87.index];old87b=old87b.loc[new87b.index]
    pd.testing.assert_frame_equal(new87,old87[new87.columns],check_dtype=False,rtol=1e-10,atol=1e-10)
    pd.testing.assert_frame_equal(new87b,old87b[new87b.columns],check_dtype=False)
    print('V87a exact metric and packet-length replay passed',flush=True)
    updates=pd.DataFrame(AUDIT_UPDATES); drift=pd.DataFrame(AUDIT_DRIFT)
    updates.to_csv(out/'stable_updates.csv',index=False);drift.to_csv(out/'forced_refit_drift.csv',index=False)
    print(updates.groupby('variant').mean(numeric_only=True).to_string(),flush=True)
    print(drift.groupby('cycle')[['packet_bytes','recall_2p5','precision_2p5']].mean().to_string(),flush=True)
    for name,records in [('encoding_timing',timing)]:
        pd.DataFrame(records).to_csv(out/(name+'.csv'),index=False)
    df.to_csv(out/'audit_windows.csv',index=False)
    parts=[]
    for layout,g in df.groupby('layout'):
        fields=['episode','region','arm','pose','target_kind','nx','ny','d20_sum','e20_sum']+[prefix+str(t) for t in h.TOLS for prefix in ('px','ry')]
        part=h.aggregate(g[fields]);part['layout']=layout;parts.append(part)
    result=pd.concat(parts,ignore_index=True);result.to_csv(out/'audit_episodes.csv',index=False)
    summary=result.groupby(['layout','pose','region','arm'])[list(replay.METRICS)].mean();summary.to_csv(out/'audit_summary.csv')
    print(summary.to_string(),flush=True)
    paired=[]; rng=np.random.default_rng(86)
    for (pose,region),g in result.groupby(['pose','region']):
        for metric in replay.METRICS:
            wide=g.pivot(index=['layout','episode'],columns='arm',values=metric)
            for arm,ref in [(m+suffix,ref) for m in ALL_MODES for suffix,ref in [('', 'spectral'),('_fixed','spectral_fixed'),('_frozen','spectral_fixed'),('_learned','spectral_learned'),('_fixed','distance'),('_fixed','polyline')]]+[("stable"+suffix,"combined"+suffix) for suffix in ('','_fixed','_frozen','_learned')]+[("adaptive"+suffix,"stable"+suffix) for suffix in ('','_fixed','_frozen','_learned')]:
                delta=(wide[arm]-wide[ref]).dropna().to_numpy(); n=len(delta)
                if not n:continue
                boot=delta[rng.integers(0,n,(10000,n))].mean(axis=1)
                paired.append(dict(pose=pose,region=region,metric=metric,arm=arm,reference=ref,episodes=n,delta=delta.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),positive=int((delta>0).sum())))
    pd.DataFrame(paired).to_csv(out/'paired.csv',index=False)
    pd.DataFrame(budgets).to_csv(out/'packet_bytes.csv',index=False)
    replay.write_json(out/'protocol.json',dict(status='complete',reference=str(rd84),smoke=args.smoke,windows=len(seen),packet_limit_bytes=BUDGET,protected_hashes=hashes,note='V87d exploratory matched comparison: cap14 and two-step lookahead jointly changed; frozen V87 corrections; forced combined refit drift is a stress test, not normal stable update; instrumented timing not comparable; exploratory layouts.'))
    print('Saved',out.resolve(),flush=True)

def render(out,ep,image_name,key,start,heading,road,last,recent,arms,storage,extent,obs_radius,radius):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    folder=out/'visuals';folder.mkdir(exist_ok=True)
    fig,axs=plt.subplots(2,5,figsize=(20,9),layout='constrained')
    ax=axs.flat[0];ax.axis('off');ax.set_title('A | Anchor RGB (display only)')
    name=Path(image_name).name
    image=next((f for f in [ep/image_name,ep/name,*ep.rglob(name)] if f.is_file()),None)
    if image is not None: ax.imshow(Image.open(image).convert('RGB'))
    else: ax.text(.5,.5,'RGB unavailable',ha='center')
    def scatter(ax,z,color,size=4):
        q=local(np.asarray(z,complex),start,heading);ax.scatter(q.imag,q.real,c=color,s=size,linewidths=0)
    def base(ax,title):
        ax.set_title(title);ax.set_aspect('equal');ax.set_xlim(-extent,extent);ax.set_ylim(-extent,extent)
        ax.set_xlabel('Lateral (m)');ax.set_ylabel('Forward (m)');ax.grid(alpha=.15)
        ax.scatter([0],[0],marker='^',c='black',s=50,zorder=10)
    ax=axs.flat[1];base(ax,'B | Latest depth (anchor - 1)');scatter(ax,recent,'#2677b8')
    ax=axs.flat[2];base(ax,'C | Reference perimeter');scatter(ax,road,'#666666')
    ax=axs.flat[3];base(ax,'D | Historical observation proxy');scatter(ax,road,'#d0d0d0')
    current=np.zeros(len(road),bool)
    if len(recent):current=cKDTree(original_xy(recent)).query(original_xy(road))[0]<=obs_radius
    scatter(ax,road[np.isfinite(last)&~current],'#25956c');scatter(ax,recent,'#2677b8')
    ax=axs.flat[4];ax.axis('off');ax.text(.5,.5,f'{BUDGET} B cap\nFrozen 256 B corrections',ha='center',va='center')
    for ax,(label,arm,field) in zip(axs.flat[5:],[('E | Points','point_coverage_fixed','coverage_bytes'),('F | Fourier','fourier_refit_fixed','fourier_bytes'),('G | Polyline','polyline_fixed','polyline_bytes'),('H | Action-aware','action_fixed','action_bytes'),('I | Distance-aware','distance_fixed','distance_bytes')]):
        base(ax,f'{label} ({storage[field]} B)');scatter(ax,road,'#d0d0d0');scatter(ax,arms[arm],'#d47722',7)
        if arm=='action_fixed':
            for d in (.25,.5,1.):
                for off in (-15,0,15):
                    theta=np.radians(off);end=-d*np.exp(1j*theta)
                    est=path_clearance(arms[arm],start,heading+theta,d)
                    go=np.isfinite(est) and est>radius+.03
                    ax.plot([0,end.imag],[0,end.real],c='#25956c' if go else '#c43d3d',lw=1,alpha=.7)
    fig.suptitle(f'{ep.name} | anchor {key[1]} | {BUDGET} B cap | anchor-frame geometry, not future prediction',fontsize=13)
    fig.supxlabel('Gray: reference (evaluation only) | Blue: latest depth | Green points: earlier observation proxy | Orange: decoded corrected memory | Paths: provisional go/stop',fontsize=10)
    stem=folder/f'{ep.name}_anchor_{key[1]:05d}'
    fig.savefig(stem.with_suffix('.png'),dpi=160);plt.close(fig)

def interpolate(z):
    z=np.asarray(z,complex)
    if len(z)<2:return z.copy()
    z=np.unique(z); out=[z]
    if len(z)<2:return z
    dist,ind=cKDTree(original_xy(z)).query(original_xy(z),k=2)
    for i,j in enumerate(ind[:,1]):
        if i<j and ind[j,1]==i and 0<dist[i,1]<=.075:
            k=int(np.ceil(dist[i,1]/.0125));out.append(z[i]+(z[j]-z[i])*np.arange(1,k)/k)
    return np.concatenate(out)

def thin(z,n):
    z=np.asarray(z,complex)
    if n>=len(z):return z.copy()
    if n==0:return z[:0]
    # Deterministic farthest-point selection, no reference geometry.
    ids=[int(np.argmax(abs(z-z.mean())))];d=abs(z-z[ids[0]]);d[ids]=-1
    while len(ids)<n:
        i=int(np.argmax(d));ids.append(i);d=np.minimum(d,abs(z-z[i]));d[ids]=-1
    return z[ids]

def audit_test():
    z=np.array([0j,.05+0j,1+0j,1.05+0j]);q=interpolate(z)
    check(len(q)>len(z) and not np.any((q.real>.05)&(q.real<1)),'Interpolation gap test')
    check(len(thin(q,3))==3 and len(thin(q,0))==0,'Matched density test')
    print('Decoder audit synthetic tests passed')

def audit_render(out,ep,key,start,heading,road,recent,arms,extent):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=out/'visuals';folder.mkdir(exist_ok=True)
    fig,axs=plt.subplots(2,5,figsize=(20,8),layout='constrained')
    for ax,(name,z) in zip(axs.flat,[('Latest depth',recent),('Reference',road),*arms.items()]):
        for points,color in [(road,'#cccccc'),(z,'#d47722')]:
            q=local(points,start,heading);ax.scatter(q.imag,q.real,s=4,c=color,linewidths=0)
        ax.scatter(0,0,marker='^',c='black');ax.set(xlim=(-extent,extent),ylim=(-extent,extent),title=f'{name} | n={len(z)}',xlabel='Lateral (m)',ylabel='Forward (m)');ax.set_aspect('equal');ax.grid(alpha=.15)
    fig.suptitle(f'{ep.name} | anchor {key[1]} | {BUDGET} B | continuous spectral memory audit')
    fig.savefig(folder/f'{ep.name}_anchor_{key[1]:05d}.png',dpi=160);plt.close(fig)

if __name__=='__main__':main()
