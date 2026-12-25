"""V83cd: independent cubic Bezier and uniform cubic B-spline memory baselines."""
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

def poly_update(packet,cloud):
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
    chains.sort(key=lambda q:(-float(np.sum(abs(np.diff(q)))),-len(q),q[0].real,q[0].imag))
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
                j=int(np.argmax(err));score=float(err[j]);candidate=(score,-ci,-(l+1+j))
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

# Whole-packet adaptive selector: one persistent packet, one tag byte.
def adaptive_update(packet, cloud, time, D, h, p):
    global BUDGET,CAP
    limit=BUDGET; oldcap=CAP; oldlimit=D.LIMIT
    cloud=np.asarray(cloud,complex).reshape(-1)
    def decode(tag, payload):
        if tag==0:return point_decode(payload)
        if tag==1:return poly_decode(payload)
        if tag==2:return h.packet_points(payload)[1]
        raise ValueError('Unknown adaptive tag')
    if not len(cloud):return packet
    try:
        BUDGET=limit-1;CAP=(BUDGET-2)//4;D.LIMIT=BUDGET
        prior=decode(packet[0],packet[1:]); z=np.r_[prior,cloud]
        # Equal spatial weighting on a 1 cm grid; no reference or future input.
        xy=np.unique(np.rint(original_xy(z)*100),axis=0)*.01
        z=xy[:,0]+1j*xy[:,1];tree=cKDTree(xy)
        empty=struct.pack('<H',0)
        candidates=[point_update(empty,z,'coverage'),poly_update(empty,z),D.update(p.empty(),z,time,True)]
        scores=[]
        for tag,payload in enumerate(candidates):
            q=decode(tag,payload)
            if not len(q):score=.4
            else:
                qxy=original_xy(q)
                score=float(np.minimum(cKDTree(qxy).query(xy)[0],.20).mean()+np.minimum(tree.query(qxy)[0],.20).mean())
            scores.append((score,len(payload),tag))
        tag=min(scores)[2]; result=bytes([tag])+candidates[tag]
        check(len(result)<=limit,'Adaptive budget exceeded')
        return result
    finally:
        BUDGET=limit;CAP=oldcap;D.LIMIT=oldlimit

def adaptive_decode(packet,h):
    if packet[0]==0:return point_decode(packet[1:])
    if packet[0]==1:return poly_decode(packet[1:])
    if packet[0]==2:return h.packet_points(packet[1:])[1]
    raise ValueError('Unknown adaptive tag')


# Independent cubic curve packets: uint16 count; each record is four
# int16 XY control points (16 bytes). Degenerate curves encode singletons.
def curve_decode(packet, mode):
    from scipy.interpolate import BSpline
    check(2<=len(packet)<=BUDGET,'Curve packet budget')
    n=struct.unpack_from('<H',packet)[0]
    check(len(packet)==2+16*n,'Curve packet length')
    out=[]
    for a in np.frombuffer(packet,dtype='<i2',offset=2).reshape(n,4,2):
        z=(a[:,0]+1j*a[:,1])*.01
        k=max(1,int(np.ceil(3*np.max(abs(np.diff(z)))/STEP)))
        t=np.linspace(0,1,k+1)
        if mode=='bezier':
            q=(1-t)**3*z[0]+3*t*(1-t)**2*z[1]+3*t*t*(1-t)*z[2]+t**3*z[3]
        else:
            q=BSpline(np.arange(8,dtype=float),z,3)(3+t)
        out.append(q)
    return np.concatenate(out) if out else np.empty(0,complex)

def curve_basis(t,mode):
    t=np.asarray(t)
    if mode=='bezier':return np.column_stack(((1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3))
    return np.column_stack(((1-t)**3,3*t**3-6*t*t+4,-3*t**3+3*t*t+3*t+1,t**3))/6

def curve_update(packet,cloud,mode):
    if not len(cloud):return packet
    z=np.r_[curve_decode(packet,mode),np.asarray(cloud,complex)]
    a=np.unique(np.rint(original_xy(z)*100).astype(np.int64),axis=0)
    z=(a[:,0]+1j*a[:,1])*.01
    adj=cKDTree(a).query_ball_point(a,LINK*100);unused=np.ones(len(z),bool);chains=[]
    for i in range(len(z)):
        if not unused[i]:continue
        unused[i]=False;ids=[i];cur=i
        while True:
            cand=[j for j in adj[cur] if unused[j]]
            if not cand:break
            j=min(cand,key=lambda j:(abs(z[j]-z[cur]),j));unused[j]=False;ids.append(j);cur=j
        chains.append(z[ids])
    def fit(q):
        length=np.r_[0,np.cumsum(abs(np.diff(q)))];L=length[-1]
        t=length/L if L else np.zeros(len(q))
        # Fit in Bezier basis with exact endpoints, then convert to uniform
        # cubic B-spline span controls. Quantize before scoring.
        A=curve_basis(t,'bezier');ends=A[:,0]*q[0]+A[:,3]*q[-1]
        if len(q)<4:
            c=np.linspace(q[0],q[-1],4)
        else:
            mid=np.linalg.lstsq(A[:,1:3],q-ends,rcond=None)[0];c=np.r_[q[0],mid,q[-1]]
        if mode=='spline':
            u=np.linspace(0,1,4);c=np.linalg.solve(curve_basis(u,'spline'),curve_basis(u,'bezier')@c)
        a=np.rint(original_xy(c)*100)
        if not np.isfinite(a).all() or np.any(abs(a)>32767):return None,float('inf'),0
        c=(a[:,0]+1j*a[:,1])*.01
        err=abs(curve_basis(t,mode)@c-q)
        return a.astype('<i2'),float(err.max()),int(np.argmax(err))
    cap=(BUDGET-2)//16
    chains.sort(key=lambda q:(-float(np.sum(abs(np.diff(q)))),-len(q),q[0].real,q[0].imag))
    selected=chains[:cap]
    while len(selected)<cap:
        fs=[fit(q) for q in selected]
        choices=[(f[1],i,f[2]) for i,f in enumerate(fs) if len(selected[i])>3 and f[1]>.0125]
        if not choices:break
        _,i,j=max(choices);q=selected[i];j=max(1,min(len(q)-2,j));selected[i:i+1]=[q[:j+1],q[j:]]
    records=[fit(q)[0] for q in selected];records=[a for a in records if a is not None]
    result=struct.pack('<H',len(records))+b''.join(a.tobytes() for a in records)
    check(len(result)<=BUDGET,'Curve budget exceeded');return result

def curve_test():
    empty=struct.pack('<H',0);z=np.r_[np.linspace(0,1,101)+1j,np.linspace(0,1,101)+3j]
    for mode in ('bezier','spline'):
        p=curve_update(empty,z,mode);q=curve_decode(p,mode)
        check(len(p)<=BUDGET and len(q)>0,'Curve capacity')
        check(np.max(np.minimum(abs(q.imag-1),abs(q.imag-3)))<.011,'Curve false bridge')
        check(curve_update(p,[],mode)==p and curve_update(empty,z,mode)==p,'Curve determinism')
        check(len(curve_decode(empty,mode))==0,'Curve empty')
    print('Bezier and B-spline synthetic tests passed')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inventory',type=Path)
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
    ap.add_argument('--reference-v82a',type=Path)
    ap.add_argument('--reference-v83a',type=Path,required=False)
    ap.add_argument("--reference-v80b",type=Path,required=False)
    args=ap.parse_args();
    global BUDGET,CAP
    BUDGET=args.budget; CAP=(BUDGET-2)//4
    self_test(); retention_self_test(); reverse_self_test(); point_test(); poly_test(); curve_test()
    check(np.isfinite(args.radius_m) and args.radius_m>0,'Invalid robot radius')
    check(np.isfinite(args.observation_radius_cm) and args.observation_radius_cm>0,'Invalid observation radius')
    if args.self_test:return
    check(args.visual_stride>0,"Invalid visual stride")
    import torch
    import dwd_v77a as original
    import dwd_v78a as replay
    import dwd_v76b as h
    a,b,c,p,v,w,D=h.a,h.b,h.c,h.p,h.v,h.w,h.D
    sha=replay.sha
    # V75D explicitly uses LIMIT for base update, packing and decoding.
    check(Path(D.__file__).stem=='dwd_v75d' and D.LIMIT==1024 and D.c is c,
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
        raw=c.update(raw,q,float(i),BUDGET,'fourier_residual')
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
    out=Path('v83cd_b'+str(BUDGET)+'_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    replay.write_json(out/'protocol.json',dict(status='running',reference=reference,smoke=args.smoke,packet_limit_bytes=BUDGET,coefficients=coef.tolist(),fixed_m=fixed,protected_hashes=hashes))
    def windows(r):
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
        recent_packet=coverage_packet=poly_packet=struct.pack('<H',0)
        adaptive_packet=b"\x00\x00\x00"
        bezier_packet=spline_packet=struct.pack('<H',0)
        last=np.full(len(road),-np.inf)
        for x,u,y,_,key in (data[:1] if args.smoke else data):
            sig,i,j,dt=key
            check(sig==r.sha256 and j>i and cursor<=i,'Window identity/clock')
            while cursor<i:
                q=np.asarray(clouds[cursor],complex);time=float(t[cursor])
                observe(last,tree,q,time,args.observation_radius_cm/100)
                poly_packet=poly_update(poly_packet,q)
                bezier_packet=curve_update(bezier_packet,q,'bezier')
                spline_packet=curve_update(spline_packet,q,'spline')
                adaptive_packet=adaptive_update(adaptive_packet,q,time,D,h,p)
                recent_packet=point_update(recent_packet,q,'recent')
                coverage_packet=point_update(coverage_packet,q,'coverage')
                raw=c.update(raw,q,time,BUDGET,'fourier_residual')
                fine=fine_update(fine,q,time)
                check(D.unpack(fine)[0]==raw and max(len(raw),len(fine))<=BUDGET,'Packet replay or budget')
                cursor+=1
            check(c.decode(raw)[0]<t[i],'Historical packet includes anchor')
            coarse,q,_=h.packet_points(fine)
            X,n=original.features(q,pos[i])
            f,move,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,dt,cal)
            check(np.array_equal(u,plan),'Original plan drift')
            res=a.predict(motion,f)
            pc=pos[i]+(move+complex(*res[:2]))*np.exp(1j*yaw[i])
            ph=yaw[i]+angle+res[2]
            masks={k:z[0] for k,z in b.region_masks(torch.from_numpy(x[None]),(y[2]>0)[None]).items()}
            yield point_decode(recent_packet),point_decode(coverage_packet),len(recent_packet),len(coverage_packet),len(fine),str(d.image.iloc[i]),pos[i],float(yaw[i]),last.copy(),float(t[i]),key,coarse,q,X,n,road,tree,[('learned',pc,ph),('oracle',pos[j],yaw[j])],masks,y,np.asarray(clouds[i-1],complex) if i else np.empty(0,complex),poly_decode(poly_packet),len(poly_packet),adaptive_decode(adaptive_packet,h),len(adaptive_packet),adaptive_packet[0],curve_decode(bezier_packet,'bezier'),len(bezier_packet),curve_decode(spline_packet,'spline'),len(spline_packet)

    # Fit each point representation using exactly the V77a correspondence rule.
    check(args.reference_v83a is not None,'Supply V83a reference')
    ref83=args.reference_v83a.resolve()
    rp=json.loads((ref83/'protocol.json').read_text())
    check(rp['status']=='complete' and not rp['smoke'] and rp['packet_limit_bytes']==BUDGET,'Invalid V83a reference')
    for fn in ('protocol.json','point_fits.json','packet_bytes.csv','prediction_windows.csv'):
        hashes[str(ref83/fn)]=sha(ref83/fn)
    fits={k:(float(vv['fixed_m']),np.asarray(vv['coefficients'])) for k,vv in json.loads((ref83/'point_fits.json').read_text()).items()}
    for name,index in [('bezier',26),('spline',28)]:
        groups=[]
        for r in (train.head(3) if args.smoke else train).itertuples(index=False):
            xx=[]; yy=[]
            for item in windows(r):
                z=item[index]; start=item[6]; road=item[15]; tree=item[16]
                if not len(z): continue
                Xp,np_=original.features(z,start)
                dist,ids=tree.query(original.xy(z))
                good=(abs(np_)>0)&(dist<=.20)
                if good.any():
                    xx.append(Xp[good]); yy.append(np.clip(((road[ids]-z)*np_.conj()).real[good],-.15,.15))
            if xx: groups.append((np.concatenate(xx),np.concatenate(yy)))
        check(bool(groups),'No training correspondences for '+name)
        fits[name]=(float(np.mean([y.mean() for X,y in groups])),original.fit(groups))
        print('Train-only correction',name,len(groups),fits[name],flush=True)
    replay.write_json(out/'point_fits.json',{k:dict(fixed_m=f,coefficients=c.tolist()) for k,(f,c) in fits.items()})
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
            for recent_points,coverage_points,recent_bytes,coverage_bytes,fourier_bytes,image_name,start,heading,last,now,key,coarse,q,X,n,road,tree,poses,masks,y,last_cloud,poly_points,poly_bytes,adaptive_points,adaptive_bytes,adaptive_tag,bezier_points,bezier_bytes,spline_points,spline_bytes in windows(r):
                check(key not in seen,'Duplicate window');seen.add(key);count+=1
                arms=dict(coarse=coarse,detail=q,fixed=q+fixed*n,learned=original.correct(q,X,n,coef))
                ff,fc=fits['fourier']; arms.update(fourier_refit_fixed=q+ff*n,fourier_refit_learned=original.correct(q,X,n,fc))
                budgets.append(dict(episode=rr.episode,layout=road_id,anchor=key[1],target=key[2],recent_bytes=recent_bytes,coverage_bytes=coverage_bytes,fourier_bytes=fourier_bytes,polyline_bytes=poly_bytes,adaptive_bytes=adaptive_bytes,adaptive_tag=adaptive_tag,bezier_bytes=bezier_bytes,spline_bytes=spline_bytes))
                arms.update(point_recent=recent_points,point_coverage=coverage_points,polyline=poly_points,adaptive=adaptive_points,bezier=bezier_points,spline=spline_points)
                for name,z in [('point_recent',recent_points),('point_coverage',coverage_points),('polyline',poly_points),('adaptive',adaptive_points),('bezier',bezier_points),('spline',spline_points)]:
                    Xp,np_=original.features(z,start)
                    fp,cp=fits[name]
                    arms[name+'_fixed']=z+fp*np_
                    arms[name+'_learned']=original.correct(z,Xp,np_,cp)
                _,tc,th=poses[1];target=h.local(road,tc,th)
                for reg in h.REGIONS:
                    mask=masks[reg]; ref=h.restrict(target,mask)
                    for mode,pp,hh in poses:
                        for name,z in dict(one_frame=last_cloud,**arms).items():
                            rows.append(dict(episode=rr.episode,layout=road_id,anchor=key[1],target=key[2],region=reg,target_kind='perimeter',arm=name,pose=mode,**h.continuous(h.restrict(h.local(z,pp,hh),mask),ref)))
                for distance in (.25,.5,1.):
                    for offset in (-15.,0.,15.):
                        angle=heading+np.radians(offset);truth=path_clearance(road,start,angle,distance)
                        check(np.isfinite(truth),'Empty reference perimeter')
                        f=path_clearance(arms['fixed'],start,angle,distance);l=path_clearance(arms['learned'],start,angle,distance)
                        for name,est,margin in [('fixed',f,.03),('learned',l,.025),('mean',(f+l)/2,.025)]:
                            nav.append(dict(episode=rr.episode,layout=road_id,anchor=key[1],target=key[2],distance_m=distance,offset_deg=offset,arm=name,truth_m=truth,estimate_m=est,hazard=truth<=args.radius_m,go=bool(np.isfinite(est) and est>args.radius_m+margin)))
            counts.append(dict(episode=rr.episode,layout=road_id,windows=count));print(road_id,rr.episode,count,flush=True)
    if not args.smoke:
        check(args.reference_v80b is not None,'Require --reference-v80b for window identity verification')
        old=pd.read_csv(args.reference_v80b/'packet_bytes.csv')
        keys=['episode','layout','anchor','target']
        new=pd.DataFrame(budgets)
        check(len(new)==len(old) and new[keys].sort_values(keys).reset_index(drop=True).equals(old[keys].sort_values(keys).reset_index(drop=True)),'V80b window drift')
        if BUDGET==1024:
            check(new[old.columns].sort_values(keys).reset_index(drop=True).equals(old.sort_values(keys).reset_index(drop=True)),'1024-byte packet replay drift')
    if not args.smoke:
        check(args.reference_v81b is not None,'Require completed same-budget V81b reference')
        refdir=args.reference_v81b
        rp=json.loads((refdir/'protocol.json').read_text())
        check(rp['status']=='complete' and not rp['smoke'] and rp['packet_limit_bytes']==BUDGET,'Invalid V81b reference')
        old=pd.read_csv(refdir/'packet_bytes.csv');new=pd.DataFrame(budgets)
        check(new[old.columns].sort_values(keys).reset_index(drop=True).equals(old.sort_values(keys).reset_index(drop=True)),'V81b packet replay drift')
        old=pd.read_csv(refdir/'prediction_windows.csv');new=pd.DataFrame(rows)
        kk=['episode','layout','anchor','target','region','target_kind','arm','pose']
        new=new[new.arm.isin(old.arm.unique())][old.columns].sort_values(kk).reset_index(drop=True)
        old=old.sort_values(kk).reset_index(drop=True)
        pd.testing.assert_frame_equal(new,old,check_dtype=False,rtol=1e-10,atol=1e-10)
        print('V81b control replay passed',flush=True)
    if not args.smoke:
        check(args.reference_v82a is not None,'Require completed same-budget V82a reference')
        refdir=args.reference_v82a
        rp=json.loads((refdir/'protocol.json').read_text())
        check(rp['status']=='complete' and not rp['smoke'] and rp['packet_limit_bytes']==BUDGET,'Invalid V82a reference')
        old=pd.read_csv(refdir/'packet_bytes.csv');new=pd.DataFrame(budgets)
        check(new[old.columns].sort_values(keys).reset_index(drop=True).equals(old.sort_values(keys).reset_index(drop=True)),'V82a packet replay drift')
        old=pd.read_csv(refdir/'prediction_windows.csv');new=pd.DataFrame(rows)
        kk=['episode','layout','anchor','target','region','target_kind','arm','pose']
        pd.testing.assert_frame_equal(new[new.arm.isin(old.arm.unique())][old.columns].sort_values(kk).reset_index(drop=True),old.sort_values(kk).reset_index(drop=True),check_dtype=False,rtol=1e-10,atol=1e-10)
        print('V82a control replay passed',flush=True)
    if not args.smoke:
        old=pd.read_csv(ref83/'packet_bytes.csv');new=pd.DataFrame(budgets)
        pd.testing.assert_frame_equal(new[old.columns].sort_values(keys).reset_index(drop=True),old.sort_values(keys).reset_index(drop=True),check_dtype=False)
        old=pd.read_csv(ref83/'prediction_windows.csv');new=pd.DataFrame(rows)
        pd.testing.assert_frame_equal(new[new.arm.isin(old.arm.unique())][old.columns].sort_values(kk).reset_index(drop=True),old.sort_values(kk).reset_index(drop=True),check_dtype=False,rtol=1e-10,atol=1e-10)
        print('V83a exact control replay passed',flush=True)
    pd.DataFrame(budgets).to_csv(out/'packet_bytes.csv',index=False)
    pd.DataFrame(counts).to_csv(out/'episode_coverage.csv',index=False)
    check(bool(rows),'No eligible windows')
    df=pd.DataFrame(rows);df.to_csv(out/'prediction_windows.csv',index=False)
    parts=[]
    for layout,g in df.groupby('layout'):
        fields=['episode','region','arm','pose','target_kind','nx','ny','d20_sum','e20_sum']+[prefix+str(t) for t in h.TOLS for prefix in ('px','ry')]
        part=h.aggregate(g[fields]);part['layout']=layout;parts.append(part)
    result=pd.concat(parts,ignore_index=True);result.to_csv(out/'prediction_episodes.csv',index=False)
    summary=result.groupby(['layout','pose','region','arm'])[list(replay.METRICS)].agg(['mean','count']);summary.to_csv(out/'prediction_summary.csv');print(summary.to_string())
    paired=[]; rng=np.random.default_rng(80)
    for keys,g in result.groupby(['layout','pose','region','target_kind']):
        for arm,ref in [('bezier_fixed','polyline_fixed'),('spline_fixed','polyline_fixed'),('bezier_fixed','spline_fixed'),('bezier','polyline'),('spline','polyline'),('bezier_learned','polyline_learned'),('spline_learned','polyline_learned'),('adaptive_fixed','polyline_fixed'),('adaptive_fixed','fourier_refit_fixed'),('adaptive_fixed','point_coverage_fixed'),('adaptive','polyline'),('fourier_refit_fixed','polyline_fixed'),('fourier_refit_learned','polyline_learned'),('point_coverage_fixed','polyline_fixed'),('coarse','polyline'),('fourier_refit_fixed','point_coverage_fixed'),('fourier_refit_learned','point_coverage_learned'),('fixed','point_coverage_fixed'),('learned','point_coverage_learned'),('fixed','point_recent_fixed'),('learned','point_recent_learned'),('detail','point_coverage'),('coarse','point_coverage')]:
            for metric in replay.METRICS:
                z=g.pivot(index='episode',columns='arm',values=metric)[[arm,ref]].dropna()
                d=(z[arm]-z[ref]).to_numpy()*(100 if metric.startswith('F') else -1)
                if not len(d):continue
                boot=d[rng.integers(len(d),size=(10000,len(d)))].mean(axis=1)
                paired.append(dict(zip(['layout','pose','region','target_kind'],keys),arm=arm,reference=ref,metric=metric,n=len(d),gain=d.mean(),wins=int((d>0).sum()),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975)))
    pd.DataFrame(paired).to_csv(out/'paired.csv',index=False)
    packet=pd.DataFrame(budgets)
    packet.groupby('layout')[['fourier_bytes','coverage_bytes','recent_bytes','polyline_bytes','adaptive_bytes','bezier_bytes','spline_bytes']].agg(['mean','min','max','median']).to_csv(out/'storage_summary.csv')
    packet.groupby(['layout','adaptive_tag']).size().rename('windows').to_csv(out/'adaptive_selection.csv')
    pd.DataFrame(nav).to_csv(out/'reverse_candidates.csv',index=False)
    check(all(sha(f)==digest for f,digest in hashes.items()),'Protected input changed')
    replay.write_json(out/'protocol.json',dict(status='complete',reference=reference,smoke=args.smoke,packet_limit_bytes=BUDGET,windows=len(seen),episodes=counts,protected_hashes=hashes,note='Exploratory external candidate comparison; independence not certified. Point and Fourier refit corrections fitted on original train only; original Fourier frozen arms also reported. Paired bootstrap conditional on each layout. Two point baselines with 1 cm fixed world grid and serialized count; causal multi-polyline baseline; independent cubic Bezier and uniform cubic B-spline spans; no standalone Fourier-only baseline. Packet budget excludes temporary computation and shared pose. No exact development replay. Adaptive whole-packet selection uses one tag byte and symmetric clipped observation distortion; no hybrid allocation or neural controller. Candidates rebuilt from shared decoded prior and current observation.'))
    print('Saved',out.resolve(),flush=True)

if __name__=='__main__':main()
