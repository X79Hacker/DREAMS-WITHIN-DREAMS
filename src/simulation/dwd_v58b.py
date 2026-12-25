"""V58B: retention audit and compact causal persistent world-grid memory, frozen V56A evaluation.
Serialized state includes clock and all cell coordinates, counts, timestamps.
Simulator past poses/semantic depth and logged future commands are privileged.
Offline reference replay is separate from online state updates.
"""
import argparse, struct, time, json
from pathlib import Path
from datetime import datetime
import numpy as np
from scipy.ndimage import distance_transform_edt as edt

HEADER=struct.Struct('<dI')
DT=np.dtype([('x','<i4'),('y','<i4'),('hits','u1'),('last','<f8')])

def unpack(packet):
    clock,n=HEADER.unpack_from(packet)
    if len(packet)!=HEADER.size+n*DT.itemsize: raise ValueError('Bad packet')
    return clock,np.frombuffer(packet,dtype=DT,offset=HEADER.size,count=n)

def empty(): return HEADER.pack(float('-inf'),0)

def update(packet,points,t,budget=None,ttl=None):
    clock,old=unpack(packet)
    if not np.isfinite(t) or t<=clock: raise ValueError('Nonmonotonic update')
    cells={(int(r['x']),int(r['y'])):(int(r['hits']),float(r['last'])) for r in old if ttl is None or t-r['last']<=ttl}
    q=np.asarray(points,dtype=complex)
    if not np.isfinite(q).all(): raise ValueError('Nonfinite points')
    xy=np.floor(np.stack([q.real,q.imag],axis=1)*20)
    if np.any(abs(xy)>2147483646): raise ValueError('Coordinate overflow')
    for x,y in np.unique(xy.astype('i4'),axis=0):
        k=(int(x),int(y)); cells[k]=(min(6,cells.get(k,(0,0))[0]+1),t)
    if budget is not None:
        cap=(budget-HEADER.size)//DT.itemsize
        # deterministic recency eviction, then evidence and coordinate tie-break
        keep=sorted(cells,key=lambda k:(-cells[k][1],-cells[k][0],k))[:cap]
    else: keep=sorted(cells)
    arr=np.array([(x,y,*cells[x,y]) for x,y in keep],dtype=DT)
    result=HEADER.pack(t,len(arr))+arr.tobytes()
    if budget is not None and len(result)>budget: raise AssertionError('Budget exceeded')
    return result

def grid_indices(points,center,heading):
    p=(points-center)*np.exp(-1j*heading)
    r=np.floor(60-p.real*20).astype(int); c=np.floor(60-p.imag*20).astype(int)
    ok=(r>=0)&(r<120)&(c>=0)&(c<120)
    return r[ok],c[ok],ok

def retrieve(packet,current_points,t,center,heading):
    clock,a=unpack(packet)
    if clock>=t: raise ValueError('State must precede current observation')
    current=np.zeros((120,120),bool); hits=np.zeros((120,120),np.int32); age=np.zeros((120,120),np.float32)
    r,c,_=grid_indices(current_points,center,heading);current[r,c]=True
    p=(a['x'].astype(float)+.5+1j*(a['y'].astype(float)+.5))/20
    r,c,ok=grid_indices(p,center,heading)
    np.add.at(hits,(r,c),a['hits'][ok]);np.maximum.at(age,(r,c),np.exp(-(t-a['last'][ok])/2))
    hits+=current;age[current]=1;mem=hits>0
    dist=edt(~mem) if mem.any() else np.full(mem.shape,170.)
    return np.stack([current,mem,np.minimum(hits/6,1),age,np.exp(-dist/3)]).astype('f')

# Compact packet: int16 world cells, uint8 hits, uint16 age in 10 ms ticks.
# Clock remains float64; age saturation is explicit. No hidden persistent state.
CDT=np.dtype([('x','<i2'),('y','<i2'),('hits','u1'),('age','<u2')])
def compact_unpack(packet):
    clock,n=HEADER.unpack_from(packet)
    if len(packet)!=HEADER.size+n*CDT.itemsize: raise ValueError('Bad compact packet')
    a=np.frombuffer(packet,dtype=CDT,offset=HEADER.size,count=n)
    return clock,{(int(r['x']),int(r['y'])):(int(r['hits']),clock-int(r['age'])*.01) for r in a}

def compact_pack(clock,cells,budget,policy):
    cap=(budget-HEADER.size)//CDT.itemsize
    if policy=='recency':
        keys=sorted(cells,key=lambda k:(-cells[k][1],-cells[k][0],k))[:cap]
    elif policy=='coverage':
        # Round-robin across fixed 0.5 m world tiles; within tile retain evidence.
        tiles={}
        for k in sorted(cells,key=lambda k:(-cells[k][0],-cells[k][1],k)):
            tiles.setdefault((k[0]//10,k[1]//10),[]).append(k)
        groups=sorted(tiles.values(),key=lambda g:(-cells[g[0]][0],-cells[g[0]][1],g[0]))
        keys=[]
        for i in range(max(map(len,groups),default=0)):
            for g in groups:
                if i<len(g):keys.append(g[i])
                if len(keys)>=cap:break
            if len(keys)>=cap:break
    else:raise ValueError(policy)
    if any(not(-32768<=v<=32767) for k in keys for v in k):raise ValueError('Compact coordinate overflow')
    a=np.array([(x,y,cells[x,y][0],min(65535,max(0,round((clock-cells[x,y][1])*100)))) for x,y in keys],dtype=CDT)
    result=HEADER.pack(clock,len(a))+a.tobytes();assert len(result)<=budget
    return result

def compact_update(packet,points,t,budget,policy):
    clock,cells=compact_unpack(packet)
    if not np.isfinite(t) or t<=clock:raise ValueError('Nonmonotonic update')
    q=np.asarray(points,dtype=complex)
    if not np.isfinite(q).all():raise ValueError('Nonfinite points')
    xy=np.floor(np.stack([q.real,q.imag],axis=1)*20)
    if np.any(abs(xy)>32767):raise ValueError('Compact coordinate overflow')
    for x,y in np.unique(xy.astype(int),axis=0):
        k=(int(x),int(y));cells[k]=(min(6,cells.get(k,(0,0))[0]+1),t)
    return compact_pack(t,cells,budget,policy)

def expand(packet):
    clock,cells=compact_unpack(packet)
    a=np.array([(x,y,*cells[x,y]) for x,y in cells],dtype=DT)
    return HEADER.pack(clock,len(a))+a.tobytes()

def self_test():
    p=np.array([.01+.01j,.02+.02j,1+.1j]); s=empty(); s=update(s,p,0,256)
    _,a=unpack(s);assert len(a)==2 and max(a['hits'])==1
    q=retrieve(s,np.array([],complex),1,0,0);assert q[1].sum()==2
    assert np.allclose(q[3][q[1]>0],np.exp(-.5))
    s2=update(s,p,1,256);assert max(unpack(s2)[1]['hits'])==2
    assert s==update(empty(),p,0,256)
    for budget in (256,512,1024,4096):
        s=empty()
        for t in range(20):s=update(s,np.arange(200)*.1+1j*t, t,budget);assert len(s)<=budget
    assert len(unpack(update(s,np.array([],complex),100,ttl=1))[1])==0
    for budget in (256,512,1024,4096):
        for policy in ('recency','coverage'):
            s=empty()
            for t in range(20):
                s=compact_update(s,np.arange(200)*.1+1j*t,t,budget,policy)
                assert len(s)<=budget
            assert len(unpack(expand(s))[1])==(budget-HEADER.size)//CDT.itemsize
    print('Original and compact packet tests passed')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path);ap.add_argument('--smoke',action='store_true');ap.add_argument('--self-test',action='store_true');ap.add_argument('--cpu',action='store_true');ap.add_argument('--batch-size',type=int,default=8);args=ap.parse_args()
    self_test()
    if args.self_test:return
    if args.run is None or args.batch_size<1:ap.error('--run and positive batch size required')
    import pandas as pd
    import torch
    import dwd_v56a as b
    import dwd_v57a as codec
    v=b.a.v; w=b.w
    run=args.run.resolve();cfg=json.loads((run/'args.json').read_text())
    if cfg.get('arch')!='v52' or cfg.get('smoke'):raise ValueError('Complete V56A v52 required')
    df=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False);parent=pd.read_csv(run.parent/'split.csv',dtype=str,keep_default_na=False)
    cols=['sha256','role','group','family','path','status']
    if set(df.role)!={'train','val'} or set(df.status)!={'native_candidate'} or df.sha256.duplicated().any() or df.groupby('group').role.nunique().max()>1 or not df[cols].sort_values('sha256').reset_index(drop=True).equals(parent[cols].sort_values('sha256').reset_index(drop=True)):raise ValueError('Split mismatch')
    val=df[df.role=='val'];assert set(val.family)=={'x'}
    seeds=cfg['seeds'];assert set(seeds)=={56,57,58}
    if args.smoke:seeds=seeds[:1];val=val.iloc[:1]
    paths=[run/f'seed_{s}'/'matched.pt' for s in seeds]; motion=run.parent.parent/'motion.npy'
    protected=paths+[motion,run/'split.csv',run.parent/'split.csv',run/'args.json']+[run/f'seed_{s}'/'windows.csv' for s in seeds]
    hashes={str(p):codec.sha(p) for p in protected};cal=np.load(motion,allow_pickle=False)
    expected=[]
    for s in seeds:
        ref=pd.read_csv(run/f'seed_{s}'/'windows.csv');ref=ref[(ref.task=='perimeter')&(ref.region=='full')&(ref.method=='history')];expected.append(set(ref[['episode','anchor','target','horizon']].itertuples(index=False,name=None)))
    assert all(e==expected[0] for e in expected)
    device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda';torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    nets={}
    for s,p in zip(seeds,paths):
        nets[s]=b.models(s,'v52',device);state=torch.load(p,map_location='cpu',weights_only=True)
        for k,m in nets[s].items():m.load_state_dict(state[k],strict=True);m.eval()
    out=run/('v58b_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    (out/'protocol.json').write_text(json.dumps(dict(source_sha256=hashes,seeds=seeds,cell_m=.05,record_bytes=DT.itemsize,header_bytes=HEADER.size,ttl_s=6,eviction='recency and tile coverage',compact_record_bytes=CDT.itemsize,compact_age_tick_s=.01,privileged_pose=True),indent=2))
    val.to_csv(out/'development_split.csv',index=False)
    variants={'persistent':(None,None),'persistent_ttl6':(None,6),**{f'persistent_{n}B':(n,None) for n in (256,512,1024,4096)}}
    variants.update({f'compact_{policy}_{n}B':(n,policy) for policy in ('recency','coverage') for n in (256,512,1024,4096)})
    rows=[];usage=[];seen=set();updates=[]
    for r in val.itertuples(index=False):
        print('Development',r.episode,flush=True)
        data=b.cache_current(b.a.read(r,cal));b.audit_current(data[:2],device)
        if args.smoke:data=data[:10]
        data.sort(key=lambda item:item[4][1]);ep=Path(r.path);d,t,pos,yaw,cmd=v.telemetry(r)
        records={v.key(z['image']):z for z in v.load(ep/'world_model/index.json')['records']};clouds=w.depth(ep,d,t,records)
        states={k:empty() for k in variants};cursor=0
        for start in range(0,len(data),args.batch_size):
            batch=data[start:start+args.batch_size];x,xc,u,y,h,hc=b.batch_inputs(batch,device);valid=np.stack([z[2][2]>0 for z in batch]);masks=b.region_masks(x,valid)
            inputs={'full':x,'current':xc};cache={k:[] for k in variants};cache['snapshot_1024B']=[]
            for item in batch:
                sig,a,j,horizon=item[4];key=item[4]
                if key in seen or key not in expected[0]:raise ValueError('Unexpected key')
                seen.add(key)
                while cursor<a:
                    for k,(budget,ttl) in variants.items():
                        tic=time.perf_counter();states[k]=(compact_update(states[k],clouds[cursor],float(t[cursor]),budget,ttl) if k.startswith('compact_') else update(states[k],clouds[cursor],float(t[cursor]),budget,ttl));updates.append(dict(episode=sig,frame=cursor,method=k,bytes=len(states[k]),update_ms=(time.perf_counter()-tic)*1000))
                    cursor+=1
                if cursor!=a:raise ValueError('Anchor order')
                move,angle,_=v.plan(cmd[a:j],np.diff(t[a:j+1]),cal,horizon);center=pos[a]+move*np.exp(1j*yaw[a]);heading=yaw[a]+angle
                for k in variants:
                    tic=time.perf_counter();q=retrieve(expand(states[k]) if k.startswith('compact_') else states[k],clouds[a],float(t[a]),center,heading);elapsed=(time.perf_counter()-tic)*1000
                    if not np.array_equal(q[0],item[0][0]):raise ValueError('Current projection mismatch')
                    cache[k].append(q);usage.append(dict(history_cells=int((q[1]>0).sum()), historical_support_recall=float(((q[1]>0)&(item[0][1]>0)&~(item[0][0]>0)).sum()/max(1,((item[0][1]>0)&~(item[0][0]>0)).sum())),episode=sig,anchor=a,target=j,horizon=horizon,method=k,bytes=len(states[k]),retrieve_ms=elapsed))
                q,st=codec.reconstruct(item[0],'sparse',1024);cache['snapshot_1024B'].append(q)
            inputs.update({k:torch.from_numpy(np.stack(q)).to(device) for k,q in cache.items()})
            with torch.inference_mode():
                for name,inp in inputs.items():
                    for s in seeds:
                        z=nets[s]['current' if name=='current' else 'history'](inp,u).cpu().numpy();assert np.isfinite(z).all()
                        for i,item in enumerate(batch):
                            sig,a,j,horizon=item[4];meta=dict(seed=s,episode=sig,anchor=a,target=j,horizon=horizon,method=name);truth,road=item[2][:2]>0
                            for region,m in masks.items():rows.append(dict(**meta,task='perimeter',region=region,**b.counts(z[i,0]>=0,truth,m[i])))
                            rows.append(dict(**meta,task='road',region='full',**b.counts(z[i,1]>=0,road,valid[i])))
        del data,clouds
    if not args.smoke and seen!=expected[0]:raise ValueError('Incomplete windows')
    windows=pd.DataFrame(rows);windows.to_csv(out/'windows.csv',index=False);ep=b.summarize(windows);ep.to_csv(out/'seed_episodes.csv',index=False)
    avg=ep.groupby(['episode','horizon','task','region','method'])[b.METRICS].mean().reset_index();avg.to_csv(out/'episodes.csv',index=False)
    summary=avg.groupby(['horizon','task','region','method'])[b.METRICS].mean();summary.to_csv(out/'summary.csv')
    primary=summary.xs((2.,'perimeter','historical_only'),level=('horizon','task','region')).copy();primary['retention_pct']=100*(primary.dice-primary.loc['current','dice'])/(primary.loc['full','dice']-primary.loc['current','dice']);primary.to_csv(out/'primary_2s.csv');print(primary.round(4).to_string())
    rng=np.random.default_rng(58);pairs=[]
    for (h,task,region),g in avg.groupby(['horizon','task','region']):
        for metric in b.METRICS:
            p=g.pivot(index='episode',columns='method',values=metric)
            for k in variants:
                for ref in ('full','current','snapshot_1024B')+((f'persistent_{k.split(chr(95))[-1]}',) if k.startswith('compact_') else ()):
                    delta=(p[k]-p[ref]).dropna().to_numpy()*100;n=len(delta)
                    if n:
                        lo,hi=np.percentile(delta[rng.integers(0,n,(5000,n))].mean(1),[2.5,97.5]);pairs.append(dict(horizon=h,task=task,region=region,metric=metric,method=k,reference=ref,gain_pp=delta.mean(),low_pp=lo,high_pp=hi,wins=int((delta>0).sum()),episodes=n))
    pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False)
    pd.DataFrame(usage).to_csv(out/'retrieval.csv',index=False);up=pd.DataFrame(updates);up.to_csv(out/'updates.csv',index=False);print(up.groupby('method')[['bytes','update_ms']].agg(['mean','max']).round(3).to_string())
    if any(codec.sha(p)!=h for p,h in hashes.items()):raise ValueError('Protected source changed')
    print('Integrity passed. Development only. Persistent serialized bytes exclude transient workspace, model and external pose. Saved',out)
if __name__=='__main__':main()
