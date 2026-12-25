"""V59A: online local curve codecs over observed world-grid points.
Not original VISOMETRA contour IDs: ordered local chains inferred from occupied cells.
All state serialized; decoded curves may interpolate. Frozen V58B evaluator.
"""
import struct, inspect, textwrap
import numpy as np
import dwd_v58b as b
from scipy.spatial import cKDTree
H=struct.Struct('<dI'); R=struct.Struct('<BBBHhh') # kind, hits, samples, age, origin x/y
original_update=b.compact_update; original_expand=b.expand
POLICIES=('fourier','bezier','polyline')

def chains(cells):
    # Local 0.5m tiles; deterministic nearest-neighbor chains, no gap > sqrt(2) cells.
    tiles={}
    for k in cells: tiles.setdefault((k[0]//10,k[1]//10),set()).add(k)
    for tile in sorted(tiles):
        left=tiles[tile]
        while left:
            k=min(left); left.remove(k); seq=[k]
            while len(seq)<32:
                x,y=seq[-1]; near=[(x+i,y+j) for i in (-1,0,1) for j in (-1,0,1) if (i or j) and (x+i,y+j) in left]
                if not near: break
                k=min(near,key=lambda p:((p[0]-x)**2+(p[1]-y)**2,p));left.remove(k);seq.append(k)
            yield seq

def encode(seq,cells,t,policy):
    p=np.asarray(seq,float); n=len(p); origin=p[0].astype(int); q=p-origin
    hits=min(cells[k][0] for k in seq); age=min(65535,max(0,round((t-min(cells[k][1] for k in seq))*100)))
    s=np.linspace(0,1,n)
    if n<4: kind=0; coeff=q
    elif policy=='fourier':
        # Open curve: endpoint trend + sine residual, avoiding periodic endpoint jump.
        kind=1; A=np.sin(np.pi*s[:,None]*np.arange(1,3)); residual=q-s[:,None]*q[-1]; coeff=np.vstack([q[-1],np.linalg.lstsq(A,residual,rcond=None)[0]])
    elif policy=='bezier':
        kind=2; A=np.stack([3*(1-s)**2*s,3*(1-s)*s*s],1); coeff=np.vstack([q[-1],np.linalg.lstsq(A,q-s[:,None]**3*q[-1],rcond=None)[0]])
    else:
        kind=3; coeff=q[np.round(np.linspace(0,n-1,3)).astype(int)]
    z=np.rint(coeff*16)
    if np.any(abs(z)>32767): raise ValueError('Coefficient overflow')
    return R.pack(kind,hits,n,age,*origin)+z.astype('<i2').tobytes()

def decode(packet):
    t,n=H.unpack_from(packet); off=H.size; cells={}
    for _ in range(n):
        kind,hits,m,age,x,y=R.unpack_from(packet,off);off+=R.size
        count=m if kind==0 else 3
        q=np.frombuffer(packet,dtype='<i2',count=count*2,offset=off).reshape(-1,2)/16.;off+=count*4
        s=np.linspace(0,1,m)
        if kind==0:p=q
        elif kind==1:p=s[:,None]*q[0]+np.sin(np.pi*s[:,None]*np.arange(1,3))@q[1:]
        elif kind==2:p=s[:,None]**3*q[0]+np.stack([3*(1-s)**2*s,3*(1-s)*s*s],1)@q[1:]
        elif kind==3:p=np.stack([np.interp(s,[0,.5,1],q[:,i]) for i in range(2)],1)
        else:raise ValueError('Unknown codec')
        for k in map(tuple,np.rint(p+[x,y]).astype(int)):
            old=cells.get(k,(0,-np.inf));cells[k]=(max(hits,old[0]),max(t-age*.01,old[1]))
    if off!=len(packet):raise ValueError('Packet length')
    return t,cells

def update(packet,points,t,budget,policy):
    if policy not in POLICIES:return original_update(packet,points,t,budget,policy)
    # Tagged packet; empty initial packet is shared with V58B.
    clock,cells=decode(packet[8:] if packet.startswith(b'CURVE59!') else packet)
    if not np.isfinite(t) or t<=clock:raise ValueError('Nonmonotonic update')
    q=np.asarray(points,complex);xy=np.floor(np.stack([q.real,q.imag],1)*20)
    if not np.isfinite(xy).all() or np.any(abs(xy)>32767):raise ValueError('Invalid points')
    for k in map(tuple,np.unique(xy.astype(int),axis=0)):cells[k]=(min(6,cells.get(k,(0,0))[0]+1),t)
    groups=list(chains(cells));groups.sort(key=lambda g:(-max(cells[k][0] for k in g),-max(cells[k][1] for k in g),g[0]))
    # Coverage round robin over tiles, same selection for all curve codecs.
    tiles={}
    for g in groups:tiles.setdefault((g[0][0]//10,g[0][1]//10),[]).append(g)
    selected=[];used=8+H.size
    for i in range(max(map(len,tiles.values()),default=0)):
        for gs in tiles.values():
            if i>=len(gs):continue
            rec=encode(gs[i],cells,t,policy)
            if used+len(rec)<=budget:selected.append(rec);used+=len(rec)
    result=b'CURVE59!'+H.pack(t,len(selected))+b''.join(selected);assert len(result)<=budget
    return result

def expand(packet):
    if not packet.startswith(b'CURVE59!'):return original_expand(packet)
    t,cells=decode(packet[8:]);a=np.array([(x,y,*cells[x,y]) for x,y in cells],dtype=b.DT)
    return H.pack(t,len(a))+a.tobytes()

def self_test():
    for policy in POLICIES:
        for budget in (256,512,1024,4096):
            s=b.empty()
            for t in range(8):
                p=np.arange(100)*.05+.001+1j*(.1*t+.001)
                a=update(s,p,float(t),budget,policy);assert a==update(s,p,float(t),budget,policy);assert len(a)<=budget
                clock,cells=decode(a[8:]);assert clock==t and all(last<=t for _,last in cells.values());assert cells
                b.unpack(expand(a));s=a
            try:update(s,p,7.,budget,policy)
            except ValueError:pass
            else:raise AssertionError('Causality')
    print('V59A curve packet tests passed')

if __name__=='__main__':
    self_test()
    src=textwrap.dedent(inspect.getsource(b.main))
    old="for policy in ('recency','coverage') for n in (256,512,1024,4096)"
    assert src.count(old)==1
    src=src.replace(old,"for policy in ('recency','coverage','fourier','bezier','polyline') for n in (256,512,1024,4096)")
    src=src.replace("'v58b_'","'v59a_'").replace("eviction='recency and tile coverage'","eviction='recency, coverage, local inferred open curves: sine residual, cubic Bezier, polyline; shared conservative metadata'")
    old="if k.startswith('compact_') else ())";assert src.count(old)==1
    src=src.replace(old,"if k.startswith('compact_') else ()) + ((f'compact_coverage_{k.split(chr(95))[-1]}',) if k.startswith(('compact_fourier','compact_bezier','compact_polyline')) else ())")
    b.compact_update=update;b.expand=expand
    exec(compile(src,'v59a_evaluator','exec'),b.__dict__);b.main()
