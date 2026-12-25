"""V58C: causal multiresolution point consolidation, using unchanged V58B evaluator.
Coarse cells retain an observed representative, not fabricated dense geometry.
All persistent state is in the compact packet. Development only.
"""
import numpy as np
import dwd_v58b as base

original_update = base.compact_update
original_pack = base.compact_pack

def consolidate(cells, points, t, cap, policy):
    # Fine recent observations, medium and long-term spatial representatives.
    # Age thresholds are fixed before evaluation, not fitted to test data.
    levels = (1, 2, 4) if policy == 'multi' else (1, 4, 8)
    groups = {}
    for k, (hits, last) in cells.items():
        age = max(0., t-last)
        level = 0 if age <= .5 else 1 if age <= 2. else 2
        step = levels[level]
        g = (level, k[0]//step, k[1]//step)
        groups.setdefault(g, []).append(k)
    merged = {}
    for keys in groups.values():
        # Keep a real observed location and its own count/time; no invented hits.
        k = min(keys, key=lambda k: (-cells[k][0], -cells[k][1], k))
        merged[k] = cells[k]
    # Existing spatial coverage selector provides matched final budget.
    return merged

def update(packet, points, t, budget, policy):
    if policy not in ('multi','multi_coarse'):
        return original_update(packet, points, t, budget, policy)
    clock, cells = base.compact_unpack(packet)
    if not np.isfinite(t) or t <= clock: raise ValueError('Nonmonotonic update')
    q = np.asarray(points, dtype=complex)
    if not np.isfinite(q).all(): raise ValueError('Nonfinite points')
    xy = np.floor(np.stack([q.real,q.imag],axis=1)*20)
    if np.any(abs(xy)>32767): raise ValueError('Coordinate overflow')
    for x,y in np.unique(xy.astype(int),axis=0):
        k=(int(x),int(y)); cells[k]=(min(6,cells.get(k,(0,0))[0]+1),t)
    cap=(budget-base.HEADER.size)//base.CDT.itemsize
    if len(cells)>cap:
        cells=consolidate(cells,points,t,cap,policy)
    return original_pack(t,cells,budget,'coverage')

def self_test():
    for policy in ('multi','multi_coarse'):
        for budget in (256,512,1024,4096):
            s=base.empty()
            for t in range(20):
                p=np.arange(200)*.05+1j*t*.1
                a=update(s,p,float(t),budget,policy)
                assert a==update(s,p,float(t),budget,policy)
                assert len(a)<=budget
                clock,cells=base.compact_unpack(a)
                assert clock==t and all(last<=t for _,last in cells.values())
                s=a
            try: update(s,p,19.,budget,policy)
            except ValueError: pass
            else: raise AssertionError('Causality')
    print('V58C multiresolution packet tests passed')

if __name__=='__main__':
    import inspect, textwrap
    self_test()
    # Reuse exact V58B evaluator; fail closed if its interface changes.
    src=textwrap.dedent(inspect.getsource(base.main))
    old="for policy in ('recency','coverage') for n in (256,512,1024,4096)"
    assert src.count(old)==1, 'Unexpected V58B evaluator version'
    src=src.replace(old,"for policy in ('recency','coverage','multi','multi_coarse') for n in (256,512,1024,4096)")
    src=src.replace("'v58b_'","'v58c_'")
    src=src.replace("eviction='recency and tile coverage'","eviction='recency, coverage, age-dependent representative consolidation (0.5/2 s; 5/10/20 or 5/20/40 cm)' ")
    # Add matched coverage contrast to existing paired report.
    old="if k.startswith('compact_') else ())"
    assert src.count(old)==1
    src=src.replace(old,"if k.startswith('compact_') else ()) + ((f'compact_coverage_{k.split(chr(95))[-1]}',) if k.startswith('compact_multi') else ())")
    base.compact_update=update
    exec(compile(src, 'v58c_evaluator', 'exec'),base.__dict__)
    base.main()
