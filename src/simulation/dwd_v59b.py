"""V59B -- adaptive open-curve Fourier memory, exact residuals, matched controls.
Requires existing dwd_v59a.py, dwd_v58b.py, dwd_v57a.py, dwd_v56a.py and
its existing dependencies. Development only; no training or held-out access.
All persistent state is in the returned bytes; local curves are inferred from
observed world-grid cells, NOT original VISOMETRA contour identities.
"""
import inspect
import struct
import textwrap
from functools import lru_cache
import numpy as np
import dwd_v58b as base
import dwd_v59a as fixed

MAGIC = b'CURVE59B'
H = struct.Struct('<dI')
R = struct.Struct('<BBBHhh')  # kind, n, shared hits, shared age, tile x/y
BUDGETS = (256, 512, 1024, 4096)
POLICIES = ('tile_raw', 'tile_exact', 'adaptive_fourier', 'fourier_residual')
MAX_ORDER = 6
SCALE = 8.0                 # coefficient precision: 1/8 grid cell (6.25 mm)
MAX_POINT_ERROR = 0.75      # continuous fit error, in cells, lossy arm only
RAW, EXACT_RAW = 0, 20

@lru_cache(maxsize=256)
def basis(n, k):
    s = np.linspace(0., 1., n)[:, None]
    a = np.sin(np.pi*s*np.arange(1, k+1))
    return s, a, np.linalg.pinv(a) if k else np.empty((0,n))

def pack_xy(p):
    p = np.asarray(p, dtype=int).reshape(-1,2)
    if np.any((p<0)|(p>9)):
        raise ValueError('Point outside 10x10 tile')
    return bytes((p[:,0]*16+p[:,1]).astype('u1'))

def unpack_xy(data):
    v=np.frombuffer(data,dtype='u1').astype(int)
    p=np.column_stack((v>>4,v&15))
    if np.any(p>9):raise ValueError('Invalid local coordinate')
    return p

def age_tick(t,last):
    return min(65535,max(0,round((t-last)*100)))

def fit_curve(p,k):
    n=len(p); s,a,pinv=basis(n,k)
    trend=p[0]+s*(p[-1]-p[0])
    z=np.rint((pinv@(p-trend))*SCALE)
    if np.any((z< -128)|(z>127)):
        return None
    z=z.astype('i1')
    continuous=trend+a@(z.astype(float)/SCALE)
    rounded=np.rint(continuous).astype(int)
    return z,continuous,rounded

def encode_group(seq,cells,t,policy):
    n=len(seq)
    if not 1<=n<=32:raise ValueError('Invalid chain length')
    tile=np.asarray(seq[0],dtype=int)//10
    p=np.asarray(seq,dtype=int)-10*tile
    raw=pack_xy(p)
    hits=min(cells[q][0] for q in seq)
    age=age_tick(t,min(cells[q][1] for q in seq))
    def rec(kind,payload):return R.pack(kind,n,hits,age,*tile)+payload
    best=rec(RAW,raw)
    if policy=='tile_raw':return best
    if policy=='tile_exact':
        # Exact geometry and individual metadata (up to timestamp quantization).
        # Sharing the header when all metadata match provides a fair strong control.
        meta=[(cells[q][0],age_tick(t,cells[q][1])) for q in seq]
        if all(m==meta[0] for m in meta):return best
        return rec(EXACT_RAW,raw+b''.join(struct.pack('<BH',*m) for m in meta))
    if policy not in POLICIES:raise ValueError(policy)
    if n<3:return best
    for k in range(min(MAX_ORDER,n-2)+1):
        # At least two endpoint bytes + two bytes/harmonic; no possible saving.
        if 2+2*k>=len(best)-R.size:break
        result=fit_curve(p,k)
        if result is None:continue
        z,continuous,rounded=result
        payload=pack_xy(p[[0,-1]])+z.tobytes()
        if policy=='adaptive_fourier':
            err=float(np.linalg.norm(continuous-p,axis=1).max())
            if err>MAX_POINT_ERROR+1e-9:continue
            if np.any((rounded<0)|(rounded>9)) or len(np.unique(rounded,axis=0))!=n:continue
            if np.any(np.max(np.abs(np.diff(rounded,axis=0)),axis=1)>1):continue
            candidate=rec(1+k,payload)
        else:
            bad=np.flatnonzero(np.any(rounded!=p,axis=1))
            # Correction positions are lattice coordinates, so decoding is exact.
            if len(bad):
                pairs=bytearray()
                for ix in bad:pairs.extend((int(ix),pack_xy(p[ix:ix+1])[0]))
                candidate=rec(8+k,payload+bytes([len(bad)])+bytes(pairs))
            else:candidate=rec(1+k,payload)
        if len(candidate)<len(best):best=candidate
    return best

def decode(packet,stats=False):
    if not packet.startswith(MAGIC):
        clock,cells=base.compact_unpack(packet)
        if cells:raise ValueError('Expected V59B packet')
        return (clock,cells,{}) if stats else (clock,cells)
    clock,count=H.unpack_from(packet,len(MAGIC));off=len(MAGIC)+H.size; cells={}
    counts=dict(records=count,raw_records=0,spectral_records=0,exact_meta_records=0,
                residual_records=0,harmonics=0,residual_points=0,decoded_cells=0)
    def take(n):
        nonlocal off
        if off+n>len(packet):raise ValueError('Truncated packet')
        out=packet[off:off+n];off+=n;return out
    for _ in range(count):
        kind,n,hits,age,tx,ty=R.unpack(take(R.size))
        if not 1<=n<=32 or not 1<=hits<=6:raise ValueError('Invalid record')
        meta=[(hits,age)]*n
        if kind in (RAW,EXACT_RAW):
            p=unpack_xy(take(n));counts['raw_records']+=1
            if kind==EXACT_RAW:
                counts['exact_meta_records']+=1
                meta=list(struct.iter_unpack('<BH',take(3*n)))
        elif 1<=kind<=14:
            k=kind-1 if kind<=7 else kind-8
            if k>min(MAX_ORDER,n-2) or n<3:raise ValueError('Invalid order')
            endpoints=unpack_xy(take(2));z=np.frombuffer(take(2*k),dtype='i1').reshape(k,2).astype(float)/SCALE
            s,a,_=basis(n,k);p=np.rint(endpoints[0]+s*(endpoints[1]-endpoints[0])+a@z).astype(int)
            counts['spectral_records']+=1;counts['harmonics']+=k
            if kind>=8:
                m=take(1)[0];pairs=np.frombuffer(take(2*m),dtype='u1').reshape(-1,2)
                if not 0<m<=n or len(set(pairs[:,0]))!=m or np.any(pairs[:,0]>=n):raise ValueError('Bad residual')
                p[pairs[:,0]]=unpack_xy(pairs[:,1].tobytes())
                counts['residual_records']+=1;counts['residual_points']+=m
        else:raise ValueError('Unknown record')
        if np.any((p<0)|(p>9)) or len(np.unique(p,axis=0))!=n:raise ValueError('Invalid decoded geometry')
        for q,(hit,ag) in zip(p+10*np.array([tx,ty]),meta):
            if not 1<=hit<=6:raise ValueError('Metadata hits')
            key=tuple(map(int,q));old=cells.get(key,(0,-np.inf))
            cells[key]=(max(int(hit),old[0]),max(clock-int(ag)*.01,old[1]))
    if off!=len(packet):raise ValueError('Trailing bytes')
    counts['decoded_cells']=len(cells)
    return (clock,cells,counts) if stats else (clock,cells)

def update(packet,points,t,budget,policy):
    if policy not in POLICIES:return fixed.update(packet,points,t,budget,policy)
    clock,cells=decode(packet)
    if not np.isfinite(t) or t<=clock:raise ValueError('Nonmonotonic update')
    if budget<len(MAGIC)+H.size:raise ValueError('Budget smaller than header')
    q=np.asarray(points,dtype=complex).reshape(-1)
    xy=np.floor(np.stack([q.real,q.imag],axis=1)*20)
    if not np.isfinite(xy).all() or np.any(abs(xy)>32767):raise ValueError('Invalid world-grid cells')
    for key in map(tuple,np.unique(xy.astype(int),axis=0)):
        cells[key]=(min(6,cells.get(key,(0,0))[0]+1),t)
    # Match V59A's deterministic chain ranking and tile round-robin allocation.
    groups=list(fixed.chains(cells))
    groups.sort(key=lambda g:(-max(cells[k][0] for k in g),-max(cells[k][1] for k in g),g[0]))
    tiles={}
    for g in groups:tiles.setdefault((g[0][0]//10,g[0][1]//10),[]).append(g)
    selected=[];used=len(MAGIC)+H.size
    for i in range(max(map(len,tiles.values()),default=0)):
        for gs in tiles.values():
            if i>=len(gs):continue
            rec=encode_group(gs[i],cells,t,policy)
            if used+len(rec)<=budget:selected.append(rec);used+=len(rec)
    out=MAGIC+H.pack(t,len(selected))+b''.join(selected)
    if len(out)!=used or used>budget:raise AssertionError('Byte-budget violation')
    return out

def expand(packet):
    if not packet.startswith(MAGIC):return fixed.expand(packet)
    t,cells=decode(packet)
    a=np.array([(x,y,*cells[x,y]) for x,y in cells],dtype=base.DT)
    return H.pack(t,len(a))+a.tobytes()

def packet_stats(packet):
    # Report actual Fourier usage; raw fallback must not be counted as spectral.
    if not packet.startswith(MAGIC):return {}
    _,_,s=decode(packet,True)
    return s

def self_test():
    # Straight, bent, reversing, negative-coordinate, and singleton chains.
    groups=[[(i,1) for i in range(10)],[(i,round(3*np.sin(i*np.pi/9))+2) for i in range(10)],
            [(0,0),(0,1),(1,1),(1,2),(2,2),(2,3),(3,3)],
            [(-10+i,-5) for i in range(10)],[(4,3)]]
    found_spectral=False
    for policy in POLICIES:
        for seq in groups:
            cells={q:(1+i%6,9.-i*.01) for i,q in enumerate(seq)}
            r=encode_group(seq,cells,10.,policy)
            p=MAGIC+H.pack(10.,1)+r
            t,d,s=decode(p,True)
            assert t==10. and all(last<=t for _,last in d.values())
            if policy!='adaptive_fourier':assert set(d)==set(seq)
            if policy=='tile_exact':
                for q in seq:assert d[q][0]==cells[q][0] and abs(d[q][1]-cells[q][1])<.00500001
            if policy in ('adaptive_fourier','fourier_residual') and s['spectral_records']:found_spectral=True
            assert len(base.unpack(expand(p))[1])==len(d)
        for budget in BUDGETS:
            state=base.empty()
            for t in range(6):
                q=np.arange(80)*.05+.001+1j*(.05*t+.001)
                nxt=update(state,q,float(t),budget,policy)
                assert nxt==update(state,q,float(t),budget,policy) and len(nxt)<=budget
                clock,cells=decode(nxt);assert clock==t and cells
                if policy!='adaptive_fourier':
                    _,old=decode(state);observed=set(map(tuple,np.floor(np.stack([q.real,q.imag],1)*20).astype(int)))
                    assert set(cells)<=set(old)|observed
                state=nxt
            try:update(state,q,5.,budget,policy)
            except ValueError:pass
            else:raise AssertionError('Noncausal update accepted')
            try:decode(state[:-1])
            except (ValueError,struct.error):pass
            else:raise AssertionError('Truncated packet accepted')
    assert found_spectral,'Spectral mode not exercised'
    # Exercise the residual decoder explicitly (straight trend + one exact correction).
    p=MAGIC+H.pack(1.,1)+R.pack(8,4,1,0,0,0)+bytes([0,48,1,1,17])
    _,d,s=decode(p,True);assert set(d)=={(0,0),(1,1),(2,0),(3,0)} and s['residual_points']==1
    print('V59B exact geometry, adaptive order, residual, metadata, causality and byte-budget tests passed')

def evaluator_source():
    # Reuse exactly the V58B frozen evaluator, changing only method list,
    # protocol annotation, comparisons, and packet diagnostics.
    src=textwrap.dedent(inspect.getsource(base.main))
    def replace(old,new):
        nonlocal src
        if src.count(old)!=1:raise RuntimeError('Unexpected V58B source; use original dwd_v58b.py: '+old)
        src=src.replace(old,new)
    replace("for policy in ('recency','coverage') for n in (256,512,1024,4096)",
            "for policy in ('coverage','fourier','tile_raw','tile_exact','adaptive_fourier','fourier_residual') for n in (256,512,1024,4096)")
    replace("'v58b_'","'v59b_'")
    replace("eviction='recency and tile coverage'", "eviction='V59A chain ranking and tile round robin; adaptive bounded Fourier or exact residual/raw; tile_exact preserves per-cell metadata',adaptive_max_order=6,coefficient_step_cells=.125,max_continuous_error_cells=.75")
    replace("update_ms=(time.perf_counter()-tic)*1000))", "update_ms=(time.perf_counter()-tic)*1000,**v59b_packet_stats(states[k])))")
    replace("if k.startswith('compact_') else ()):", "if k.startswith('compact_') else ()) + (tuple(f'compact_{p}_{k.split(chr(95))[-1]}' for p in ('coverage','fourier','tile_raw','tile_exact') if k!=f'compact_{p}_{k.split(chr(95))[-1]}') if k.startswith('compact_') else ()):")
    replace("pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False)", "pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False); v59b_report(pd.DataFrame(pairs),pd.DataFrame(updates),out)")
    return src

def report(pairs,updates,out):
    q=pairs[(pairs.horizon==2.)&(pairs.task=='perimeter')&(pairs.region=='historical_only')&(pairs.metric=='dice')]
    q=q[q.method.str.startswith(('compact_adaptive_fourier_','compact_fourier_residual_')) & q.reference.str.startswith(('compact_coverage_','compact_fourier_','compact_tile_raw_','compact_tile_exact_'))]
    q.to_csv(out/'adaptive_contrasts.csv',index=False)
    print('\nV59B predeclared primary: 2s historical-only Dice, 1024 B, exact Fourier residual vs tile_raw')
    print(q[(q.method=='compact_fourier_residual_1024B')&(q.reference=='compact_tile_raw_1024B')].round(4).to_string(index=False))
    print('\nOther 1024 B comparisons (exploratory):')
    print(q[q.method.str.endswith('_1024B')].round(4).to_string(index=False))
    s=updates[updates.method.str.startswith(tuple('compact_'+p+'_' for p in POLICIES))]
    cols=['records','raw_records','spectral_records','exact_meta_records','residual_records','harmonics','residual_points','decoded_cells']
    a=s.groupby('method')[cols].sum();a['spectral_record_pct']=100*a.spectral_records/a.records.clip(lower=1);a['mean_order']=a.harmonics/a.spectral_records.replace(0,np.nan)
    a.to_csv(out/'codec_utilization.csv');print('\nActual codec utilization (summed over updates):');print(a.round(3).to_string())
    print('All intervals are descriptive, X development layout only; packet bytes exclude model, pose and temporary workspace.')

def main():
    self_test()
    src=evaluator_source()
    # Fixed V59A delegates coverage to the original V58B functions captured
    # on import, so installing these callbacks cannot recurse.
    base.compact_update=update;base.expand=expand
    base.v59b_packet_stats=packet_stats;base.v59b_report=report
    exec(compile(src,'v59b_evaluator','exec'),base.__dict__)
    base.main()

if __name__=='__main__':main()
