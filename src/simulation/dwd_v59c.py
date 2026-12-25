"""V59C: action-conditioned retention ablation, frozen V56A, development only.
Logged future commands are treated as an externally supplied plan, not future
observations. No future pose or target is used for retention. Simulator pose
at update time is privileged. Existing V59B codecs and evaluator are reused.
"""
import numpy as np
import dwd_v59b as old

base = old.base
NEW = {'curvature': ('fourier_residual', True, False),
       'action': ('fourier_residual', False, True),
       'combined': ('fourier_residual', True, True),
       'action_raw': ('tile_raw', False, True)}
context = None

def set_context(v, cmd, t, pos, yaw, cal, i):
    global context
    # The logged command schedule is privileged planned input, just as in V56.
    # Never read pos[j], yaw[j], or future depth.
    j = min(len(t)-1, int(np.searchsorted(t, t[i]+2., side='right')-1))
    origin = complex(pos[i]); heading = float(yaw[i]); path = [origin]
    for end in sorted(set([i, min(j,i+max(1,(j-i)//2)), j])):
        if end <= i: continue
        move, angle, _ = v.plan(cmd[i:end], np.diff(t[i:end+1]), cal, float(t[end]-t[i]))
        path.append(origin + move*np.exp(1j*heading))
    context = np.asarray(path, dtype=complex)
    if not np.isfinite(context).all(): raise ValueError('Nonfinite planned path')

def score(g, cells, curvature, action, path):
    p = np.asarray(g, dtype=float)
    evidence = max(cells[k][0] for k in g)/6.
    bend = 0.
    if len(p)>2:
        d=np.diff(p,axis=0); norm=np.linalg.norm(d,axis=1)
        cos=(d[:-1]*d[1:]).sum(1)/np.maximum(norm[:-1]*norm[1:],1e-9)
        bend=float(np.mean((1-np.clip(cos,-1,1))/2))
    relevance=0.
    if action:
        if path is None: raise RuntimeError('Missing causal plan context')
        z=(p[:,0]+.5+1j*(p[:,1]+.5))/20
        dist=np.abs(z[:,None]-path[None,:]).min()
        for a,b in zip(path[:-1],path[1:]):
            d=b-a
            if abs(d)>1e-9:
                f=np.clip(((z-a)*d.conjugate()).real/abs(d)**2,0,1)
                dist=min(dist,float(np.abs(z-a-f*d).min()))
        relevance=float(np.exp(-dist/1.5))
    return evidence + .5*bend*curvature + relevance*action

def update(packet, points, t, budget, policy):
    if policy not in NEW: return old.update(packet,points,t,budget,policy)
    codec,curvature,action=NEW[policy]
    clock,cells=old.decode(packet)
    if not np.isfinite(t) or t<=clock: raise ValueError('Nonmonotonic update')
    q=np.asarray(points,dtype=complex).reshape(-1)
    xy=np.floor(np.stack([q.real,q.imag],axis=1)*20)
    if not np.isfinite(xy).all() or np.any(abs(xy)>32767): raise ValueError('Invalid cells')
    for k in map(tuple,np.unique(xy.astype(int),axis=0)):
        cells[k]=(min(6,cells.get(k,(0,0))[0]+1),t)
    groups=list(old.fixed.chains(cells))
    groups.sort(key=lambda g:(-score(g,cells,curvature,action,context),-max(cells[k][1] for k in g),g[0]))
    tiles={}
    for g in groups: tiles.setdefault((g[0][0]//10,g[0][1]//10),[]).append(g)
    used=len(old.MAGIC)+old.H.size; selected=[]
    if budget<used: raise ValueError('Budget smaller than header')
    for i in range(max(map(len,tiles.values()),default=0)):
        for gs in tiles.values():
            if i>=len(gs): continue
            rec=old.encode_group(gs[i],cells,t,codec)
            if used+len(rec)<=budget: selected.append(rec); used+=len(rec)
    out=old.MAGIC+old.H.pack(t,len(selected))+b''.join(selected)
    assert len(out)==used<=budget
    return out

def self_test():
    global context
    old.self_test()
    context=np.array([0j,1+0j]); cells={(0,0):(1,0.),(100,0):(1,0.)}
    assert score([(0,0)],cells,False,True,context)>score([(100,0)],cells,False,True,context)
    for policy in NEW:
        for budget in (256,512,1024,4096):
            state=base.empty()
            for t in range(3):
                q=np.arange(80)*.05+.001+1j*(t*.05+.001)
                nxt=update(state,q,float(t),budget,policy)
                assert nxt==update(state,q,float(t),budget,policy) and len(nxt)<=budget
                _,before=old.decode(state); _,after=old.decode(nxt)
                observed=set(map(tuple,np.floor(np.stack([q.real,q.imag],1)*20).astype(int)))
                assert set(after)<=set(before)|observed
                state=nxt
    context=None
    print('V59C deterministic retention, exact cells and budget tests passed')

def report(pairs,updates,out):
    q=pairs[(pairs.horizon==2.)&(pairs.task=='perimeter')&(pairs.region=='historical_only')&(pairs.metric=='dice')]
    q=q[q.method.str.endswith('_1024B') & q.reference.str.endswith('_1024B')]
    q.to_csv(out/'v59c_contrasts.csv',index=False)
    print('\nV59C primary: action Fourier residual vs unchanged Fourier residual, 1 KiB')
    print(q[(q.method=='compact_action_1024B')&(q.reference=='compact_fourier_residual_1024B')].round(4).to_string(index=False))
    print('\nExploratory matched comparisons:')
    print(q[q.method.str.startswith(tuple('compact_'+p+'_' for p in NEW))].round(4).to_string(index=False))
    old.report(pairs,updates,out)

def main():
    self_test()
    src=old.evaluator_source()
    def replace(a,b):
        nonlocal src
        if src.count(a)!=1: raise RuntimeError('Unexpected evaluator source: '+a)
        src=src.replace(a,b)
    replace("for policy in ('coverage','fourier','tile_raw','tile_exact','adaptive_fourier','fourier_residual')", "for policy in ('coverage','fourier','tile_raw','tile_exact','adaptive_fourier','fourier_residual','curvature','action','combined','action_raw')")
    replace("'v59b_'","'v59c_'")
    replace('while cursor<a:\n','while cursor<a:\n                    v59c_context(v,cmd,t,pos,yaw,cal,cursor)\n')
    replace("for p in ('coverage','fourier','tile_raw','tile_exact')", "for p in ('coverage','fourier','tile_raw','tile_exact','fourier_residual','action_raw')")
    replace('privileged_pose=True','privileged_pose=True, privileged_logged_plan=True, retention_horizon_s=2.0, retention_weights=[1.0,0.5,1.0]')
    base.compact_update=update; base.expand=old.expand
    base.v59b_packet_stats=old.packet_stats; base.v59b_report=report
    base.v59c_context=set_context
    exec(compile(src,'v59c_evaluator','exec'),base.__dict__)
    base.main()

if __name__=='__main__': main()
