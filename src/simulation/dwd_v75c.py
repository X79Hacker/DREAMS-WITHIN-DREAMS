"""V75C: fixed physical tile adaptive Fourier codec comparison. Frozen decoder; no training."""
import argparse,json
from pathlib import Path
from datetime import datetime
import numpy as np

ARMS={'world_5cm_1024B':1,'scaled_fine':4,'physical_exact':4,'physical_adaptive':4}
ARM_BUDGETS={k:1024 for k in ARMS}
REFERENCE='world_5cm_1024B'

import struct
from functools import lru_cache
MAGIC=b'V75Cfine'
HEADER=struct.Struct('<dI')
REC=struct.Struct('<BBBHhh')
TILE=40
BUDGET=1024

def packxy(q):
    q=np.asarray(q,dtype=int).reshape(-1,2)
    assert np.all((q>=0)&(q<TILE))
    return (q[:,0]*TILE+q[:,1]).astype('<u2').tobytes()

def unpackxy(data):
    z=np.frombuffer(data,dtype='<u2').astype(int)
    assert np.all(z<TILE*TILE)
    return np.column_stack((z//TILE,z%TILE))

@lru_cache(maxsize=256)
def basis75(n,k):
    t=np.linspace(0,1,n)[:,None]
    a=np.sin(np.pi*t*np.arange(1,k+1))
    return t,a,np.linalg.pinv(a) if k else np.empty((0,n))

def encode75(seq,cells,t,lossy):
    q=np.asarray(seq,dtype=int); tile=q[0]//TILE; q=q-tile*TILE
    n=len(q); assert 1<=n<=255
    hits=min(cells[z][0] for z in seq)
    age=min(65535,max(0,round((t-min(cells[z][1] for z in seq))*100)))
    def rec(kind,payload):return REC.pack(kind,n,hits,age,*tile)+payload
    best=rec(0,packxy(q))
    for k in range(min(6,n-2)+1):
        if 4+4*k>=len(best)-REC.size:break
        u,A,P=basis75(n,k); trend=q[0]+u*(q[-1]-q[0])
        coef=np.rint(8*(P@(q-trend)))
        if np.any(abs(coef)>32767):continue
        coef=coef.astype('<i2')
        pred=np.rint(trend+A@(coef.astype(float)/8)).astype(int)
        payload=packxy(q[[0,-1]])+coef.tobytes()
        bad=np.flatnonzero(np.any(pred!=q,axis=1))
        if not len(bad):candidate=rec(k+1,payload)
        elif lossy and np.max(np.linalg.norm(pred-q,axis=1))<=1.0 and np.all((pred>=0)&(pred<TILE)) and len(np.unique(pred,axis=0))==n:
            candidate=rec(k+1,payload)
        else:
            payload+=bytes([len(bad)])+b''.join(bytes([int(i)])+packxy(q[i:i+1]) for i in bad)
            candidate=rec(k+8,payload)
        if len(candidate)<len(best):best=candidate
    return best

def decode75(packet):
    clock,count=HEADER.unpack_from(packet,len(MAGIC)); off=len(MAGIC)+HEADER.size; cells={}; spectral=0
    def take(n):
        nonlocal off
        if off+n>len(packet):raise ValueError('Truncated V75C packet')
        z=packet[off:off+n];off+=n;return z
    for _ in range(count):
        kind,n,hits,age,tx,ty=REC.unpack(take(REC.size))
        if kind==0:q=unpackxy(take(2*n))
        else:
            spectral+=1;k=kind-1 if kind<=7 else kind-8
            e=unpackxy(take(4));z=np.frombuffer(take(4*k),dtype='<i2').reshape(k,2)/8
            u,A,_=basis75(n,k);q=np.rint(e[0]+u*(e[1]-e[0])+A@z).astype(int)
            if kind>=8:
                for _ in range(take(1)[0]):
                    ix=take(1)[0];q[ix]=unpackxy(take(2))[0]
        assert np.all((q>=0)&(q<TILE)) and len(np.unique(q,axis=0))==n
        for xy in q+TILE*np.array([tx,ty]):
            key=tuple(map(int,xy));old=cells.get(key,(0,-np.inf))
            cells[key]=(max(hits,old[0]),max(clock-age*.01,old[1]))
    assert off==len(packet)
    return clock,cells,spectral

def groups75(cells):
    # Fixed 0.5 m tiles; coarse connectivity is inherited from V59A.
    import dwd_v59b as codec
    coarse={}
    for q in cells:coarse.setdefault((q[0]//4,q[1]//4),[]).append(q)
    for chain in codec.fixed.chains({k:(max(cells[q][0] for q in v),max(cells[q][1] for q in v)) for k,v in coarse.items()}):
        seq=[]
        for i,k in enumerate(chain):
            direction=np.asarray(chain[min(i+1,len(chain)-1)])-np.asarray(chain[max(i-1,0)])
            if not np.any(direction):direction=np.array([1,0])
            seq.extend(sorted(coarse[k],key=lambda q:(np.dot(q,direction),q)))
        # Coarse chain tiles are 10 cells = 40 fine cells.
        block=[]
        for q in seq:
            if block and (len(block)>=128 or tuple(np.asarray(q)//TILE)!=tuple(np.asarray(block[0])//TILE)):
                yield block;block=[]
            block.append(q)
        if block:yield block

def update75(c,p,packet,q,t,arm):
    if arm==REFERENCE:return c.update(packet,q,t,BUDGET,'fourier_residual')
    if arm=='scaled_fine':return c.update(packet,q*4,t,BUDGET,'fourier_residual')
    if packet.startswith(MAGIC):clock,cells,_=decode75(packet)
    else:clock,cells=c.decode(packet);assert not cells
    if not np.isfinite(t) or t<=clock:raise ValueError('Noncausal update')
    xy=np.floor(np.column_stack((q.real,q.imag))*80)
    if not np.isfinite(xy).all() or np.any(abs(xy)>32767):raise ValueError('Fine coordinates out of range')
    for k in map(tuple,np.unique(xy.astype(int),axis=0)):
        cells[k]=(min(6,cells.get(k,(0,0))[0]+1),t)
    groups=list(groups75(cells))
    groups.sort(key=lambda g:(-max(cells[k][0] for k in g),-max(cells[k][1] for k in g),g[0]))
    tiles={}
    for g in groups:tiles.setdefault(tuple(np.asarray(g[0])//TILE),[]).append(g)
    selected=[];used=len(MAGIC)+HEADER.size
    for i in range(max(map(len,tiles.values()),default=0)):
        for gs in tiles.values():
            if i>=len(gs):continue
            g=gs[i];rec=encode75(g,cells,t,arm=='physical_adaptive')
            if used+len(rec)<=BUDGET:selected.append(rec);used+=len(rec)
    out=MAGIC+HEADER.pack(t,len(selected))+b''.join(selected)
    assert len(out)<=BUDGET
    return out

def expand75(c,packet):
    if not packet.startswith(MAGIC):return c.expand(packet)
    t,cells,_=decode75(packet)
    a=np.array([(x,y,*cells[x,y]) for x,y in cells],dtype=c.base.DT)
    return HEADER.pack(t,len(a))+a.tobytes()

def test75():
    for seq in [[(i,2) for i in range(40)],[(i,round(5*np.sin(i/8))+10) for i in range(40)],[(-40+i,-2) for i in range(40)],[(1,2)]]:
        cells={q:(2,0.) for q in seq}
        for lossy in (False,True):
            r=encode75(seq,cells,1.,lossy)
            _,d,_=decode75(MAGIC+HEADER.pack(1.,1)+r)
            if not lossy:assert set(d)==set(seq)
            assert len(d)==len(seq)
    print('V75C synthetic record tests passed')

def retrieve(p,packet,current,t,center,heading,scale):
    if scale==1:return p.retrieve(packet,current,t,center,heading)
    from scipy.ndimage import distance_transform_edt as edt
    clock,a=p.unpack(packet)
    if clock>=t:raise ValueError('Noncausal packet')
    cur=np.zeros((120,120),bool);hits=np.zeros((120,120),np.int32);age=np.zeros((120,120),np.float32)
    r,c,_=p.grid_indices(current,center,heading);cur[r,c]=True
    q=(a['x'].astype(float)+.5+1j*(a['y'].astype(float)+.5))/(20*scale)
    r,c,ok=p.grid_indices(q,center,heading)
    np.add.at(hits,(r,c),a['hits'][ok]);np.maximum.at(age,(r,c),np.exp(-(t-a['last'][ok])/2))
    hits+=cur;age[cur]=1;mem=hits>0
    dist=edt(~mem) if mem.any() else np.full(mem.shape,170.)
    return np.stack([cur,mem,np.minimum(hits/6,1),age,np.exp(-dist/3)]).astype('f')

def tests(p,c):
    for k,scale in ARMS.items():
        q=np.array([.011+.012j,.061+.012j,.111+.012j]);packet=update75(c,p,p.empty(),q,0.,k)
        assert len(packet)<=ARM_BUDGETS[k]
        expanded=expand75(c,packet);out=retrieve(p,expanded,q,1.,0.,0.,scale)
        assert out.shape==(5,120,120) and np.isfinite(out).all() and out[1].sum()>0
        if scale==1:assert np.array_equal(out,p.retrieve(expanded,q,1.,0.,0.))
    print('V75B codec and retrieval smoke checks passed')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path);ap.add_argument('--smoke',action='store_true');ap.add_argument('--cpu',action='store_true');ap.add_argument('--self-test',action='store_true');args=ap.parse_args()
    import torch,pandas as pd
    import dwd_v60a as a,dwd_v67a as g
    b,v,w,p,c=a.b,a.v,a.w,a.persistent,a.codec
    test75();tests(p,c)
    if args.self_test:return
    run=(args.run or g.DEFAULT).resolve();device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    train,val,seeds,_,refs,expected,hashes,cal=a.load_run(run.parent,False,device)
    split=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    assert set(split.role)=={'train','val'} and set(split[split.role=='val'].sha256)=={k[0] for k in expected}
    assert set(split[split.role=='train'].sha256)==set(train.sha256)
    assert not any('bev model1' in str(x).lower() for x in split.path)
    files=[run/f for f in ('split.csv','motion_residual.npz','motion_train_windows.csv','windows.csv')]
    with np.load(files[1],allow_pickle=False) as z:motion={float(h):(z['means'][i],z['stds'][i],z['coefficients'][i]) for i,h in enumerate(z['horizons'])}
    nets={}
    for seed in seeds:
        path=run/f'seed_{seed}'/'matched.pt';files.append(path)
        net=b.models(seed,'v52',device)['history'];net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['learned_fourier_1024B']);net.eval();nets[seed]=net
    hashes.update({str(f):a.sha(f) for f in files})
    out=run/('v75c_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    (out/'protocol.json').write_text(json.dumps(dict(arms=ARMS,budget=ARM_BUDGETS,selection='fixed 0.5m tiles and coarse chains; exact or bounded one-fine-cell Fourier fit; exploratory development comparison',primary='learned pose, frozen decoder, historical_only, 2s',oracle='diagnostic only',smoke=args.smoke,hashes=hashes,windows='all eligible 2s development windows; smoke one'),indent=2))
    rows=[];seen=set();usage=[]
    for r in (val.iloc[:1] if args.smoke else val).itertuples(index=False):
        d,t,pos,yaw,cmd=v.telemetry(r);records={v.key(z['image']):z for z in v.load(Path(r.path)/'world_model/index.json')['records']};clouds=w.depth(Path(r.path),d,t,records)
        data=sorted([z for z in b.a.read(r,cal) if abs(float(z[4][3])-2)<1e-6],key=lambda z:z[4][1]);assert data,r.episode
        ids=np.unique(np.linspace(0,len(data)-1,min(len(data),1 if args.smoke else len(data)),dtype=int));packets={k:p.empty() for k in ARMS};cursor=0
        for idx in ids:
            x,u,y,_,key=data[idx];sig,i,j,h=key;assert key in expected and key not in seen;seen.add(key)
            while cursor<i:
                q=np.asarray(clouds[cursor],complex)
                for k,scale in ARMS.items():
                    packets[k]=update75(c,p,packets[k],q,float(t[cursor]),k);assert len(packets[k])<=ARM_BUDGETS[k]
                    usage.append(dict(episode=sig,frame=cursor,arm=k,bytes=len(packets[k]),decoded_cells=len(p.unpack(expand75(c,packets[k]))[1]),spectral_records=decode75(packets[k])[2] if packets[k].startswith(MAGIC) else c.packet_stats(packets[k]).get('spectral_records',0)))
                cursor+=1
            q=np.asarray(clouds[i],complex);f,m,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,h,cal);assert np.array_equal(u,plan)
            res=a.predict(motion[h],f);center=pos[i]+(m+complex(*res[:2]))*np.exp(1j*yaw[i]);heading=yaw[i]+angle+res[2]
            truth=y[0]>0;masks=b.region_masks(torch.from_numpy(x[None]),(y[2]>0)[None])
            for reg,mask in masks.items():
                old=refs[seeds[0]].loc[(*key,reg)];assert int(old.truth)==int((truth&mask[0]).sum()) and int(old.valid_cells)==int(mask.sum())
            for k,scale in ARMS.items():
                current=q;packet=expand75(c,packets[k])
                for pose,pc,ph in [('learned',center,heading),('oracle_pose',pos[j],yaw[j])]:
                    inp=retrieve(p,packet,current,float(t[i]),pc,ph,scale)
                    for seed,net in nets.items():
                        with torch.inference_mode():logits=net(torch.from_numpy(inp[None]).to(device),torch.from_numpy(plan[None]).to(device)).cpu().numpy()[0,0]
                        assert np.isfinite(logits).all()
                        for reg,mask in masks.items():
                            for stage,pred in [('retrieval',inp[1]>0),('decoder',logits>=0)]:
                                rows.append(dict(seed=seed,episode=sig,anchor=i,target=j,horizon=h,task='perimeter',region=reg,method=k,pose=pose,stage=stage,**b.counts(pred,truth,mask[0])))
            print('Audited',r.episode,i,j,flush=True)
    assert seen and (args.smoke or seen=={k for k in expected if abs(float(k[3])-2)<1e-6})
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False)
    parts=[]
    for (pose,stage),group in df.groupby(['pose','stage']):
        ep=b.summarize(group);ep['pose']=pose;ep['stage']=stage;parts.append(ep)
    ep=pd.concat(parts,ignore_index=True);ep.to_csv(out/'seed_episodes.csv',index=False)
    avg=ep.groupby(['episode','horizon','region','method','pose','stage'])[b.METRICS].mean().reset_index();avg.to_csv(out/'episodes.csv',index=False)
    summary=avg.groupby(['pose','stage','region','method'])[b.METRICS].mean();summary.to_csv(out/'summary.csv');print(summary.xs('historical_only',level='region').round(4))
    rng=np.random.default_rng(73);pairs=[]
    for (pose,stage,reg),group in avg.groupby(['pose','stage','region']):
        for metric in b.METRICS:
            wide=group.pivot(index='episode',columns='method',values=metric)
            for k in ARMS:
                if k==REFERENCE:continue
                delta=100*(wide[k]-wide[REFERENCE]).dropna().to_numpy();n=len(delta)
                if n:
                    lo,hi=np.quantile(rng.choice(delta,(10000,n),replace=True).mean(1),[.025,.975]);pairs.append(dict(pose=pose,stage=stage,region=reg,metric=metric,arm=k,n=n,gain_pp=delta.mean(),wins=int((delta>0).sum()),lo=lo,hi=hi))
    pp=pd.DataFrame(pairs);pp.to_csv(out/'paired.csv',index=False);print(pp[(pp.region=='historical_only')&(pp.metric=='dice')].to_string(index=False))
    usage_df=pd.DataFrame(usage)
    usage_df['budget']=usage_df.arm.map(ARM_BUDGETS)
    usage_df['utilization']=usage_df.bytes/usage_df.budget
    assert (usage_df.bytes<=usage_df.budget).all()
    usage_df.to_csv(out/'packet_updates.csv',index=False)
    report=usage_df.groupby('arm').agg(mean_bytes=('bytes','mean'),max_bytes=('bytes','max'),mean_decoded_cells=('decoded_cells','mean'),mean_utilization=('utilization','mean'),mean_spectral_records=('spectral_records','mean'))
    report.to_csv(out/'packet_summary.csv')
    print(report.round(4).to_string())
    assert all(a.sha(f)==h for f,h in hashes.items()),'Protected file changed';print('Protected hashes passed. Saved',out)
if __name__=='__main__':main()
