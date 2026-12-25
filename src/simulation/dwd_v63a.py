"""V63A. Oracle target reconstruction only. No forecast, learned model or test data.
Run with --run pointing at V61A (or V56A). Requires local dwd_v56a and dependencies.
Curve packets encode a 120x120 binary boundary, not persistent model memory.
Header: magic, codec, record count. Each path has a mode and a length.
Coordinates are (row,column). Open paths use endpoint-detrended Fourier sine
series, piecewise cubic Bezier with fixed endpoints, or sampled polylines.
Tiny paths use a common literal fallback. Sparse baseline uses uint16 cell ids.
No mask or target is required to decode. Budget is a hard cap including headers.
"""
import argparse, json, struct, hashlib
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

SIDE=120
METHODS=('sparse','polyline','fourier','bezier')
BUDGETS=(64,128,256,512,1024)
HEADER=struct.Struct('<2sBH')
TITLE='ORACLE target reconstruction only - not forecast accuracy'

def paths(mask):
    """Partition foreground cells into deterministic 8-neighbour walks.
    Prefer endpoints and straight continuations. Never cross an empty gap.
    Closed loops are cut at one point, no artificial end-to-start edge.
    """
    remaining=set(map(tuple,np.argwhere(mask).tolist()))
    graph={p:sorted(q for q in ((p[0]+i,p[1]+j) for i in (-1,0,1)
           for j in (-1,0,1) if i or j) if q in remaining) for p in remaining}
    chains=[]
    while remaining:
        p=min(remaining,key=lambda a:(sum(q in remaining for q in graph[a]),a))
        line=[p]; remaining.remove(p)
        while True:
            options=[q for q in graph[p] if q in remaining]
            if not options:break
            def score(q):
                a,b=q[0]-p[0],q[1]-p[1]
                if len(line)<2:return (a*a+b*b,q)
                u,v=p[0]-line[-2][0],p[1]-line[-2][1]
                return (-(a*u+b*v)/(a*a+b*b)**.5,a*a+b*b,q)
            p=min(options,key=score);line.append(p);remaining.remove(p)
        chains.append(np.asarray(line,dtype=float))
    return sorted(chains,key=lambda a:(-len(a),*a[0]))

def resample(p,n):
    if len(p)==1:return np.repeat(p,n,axis=0)
    d=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    return np.column_stack([np.interp(np.linspace(0,d[-1],n),d,c) for c in p.T])

def cubic(t):
    t=t[:,None];s=1-t
    return np.hstack((s**3,3*s*s*t,3*s*t*t,t**3))

def make_record(p,kind,k):
    # k = polyline vertices, Bezier segments, or sine harmonics.
    if kind=='literal':
        return bytes([0,len(p)])+p.astype('u1').tobytes()
    if kind=='polyline':
        return bytes([1,k])+np.rint(resample(p,k)).astype('u1').tobytes()
    if kind=='fourier':
        n=max(len(p),2*k+3);q=resample(p,n);t=np.linspace(0,1,n)[:,None]
        trend=p[0]+t*(p[-1]-p[0])
        basis=np.sin(np.pi*t*np.arange(1,k+1))
        coef=2*basis.T@(q-trend)/(n-1)
        return bytes([2,k])+p[[0,-1]].astype('u1').tobytes()+coef.astype('<f2').tobytes()
    if kind!='bezier':raise ValueError(kind)
    m=max(5,int(np.ceil(len(p)/k)));q=resample(p,m*k+1)
    B=cubic(np.linspace(0,1,m+1))
    control=[q[0]]
    for i in range(k):
        a=q[i*m:i*m+m+1]
        inner=np.linalg.lstsq(B[:,1:3],a-B[:,[0,3]]@a[[0,-1]],rcond=None)[0]
        control.extend([*inner,a[-1]])
    # Signed quarter-cell coordinates allow controls outside the BEV.
    return bytes([3,k])+np.rint(np.array(control)*4).astype('<i2').tobytes()

def read_record(blob,pos):
    mode,n=struct.unpack_from('BB',blob,pos);pos+=2
    if not n or mode>3:raise ValueError('Invalid curve record')
    if mode in (0,1):
        q=np.frombuffer(blob,'u1',2*n,pos).reshape(-1,2).astype(float)
        return q,pos+2*n,mode
    if mode==2:
        a,b=np.frombuffer(blob,'u1',4,pos).reshape(2,2).astype(float);pos+=4
        coef=np.frombuffer(blob,'<f2',2*n,pos).reshape(n,2).astype(float)
        t=np.linspace(0,1,max(65,8*n+1))[:,None]
        q=a+t*(b-a)+np.sin(np.pi*t*np.arange(1,n+1))@coef
        return q,pos+4*n,mode
    count=3*n+1
    c=np.frombuffer(blob,'<i2',2*count,pos).reshape(count,2).astype(float)/4
    B=cubic(np.linspace(0,1,33))
    return np.concatenate([B@c[3*i:3*i+4] for i in range(n)]),pos+4*count,mode

def raster(q,literal=False):
    if not literal and len(q)>1:
        lengths=np.linalg.norm(np.diff(q,axis=0),axis=1)
        if lengths.max()>.5:
            q=resample(q,max(2,int(np.ceil(lengths.sum()*4))+1))
    a=np.rint(q).astype(int)
    a=a[((a>=0)&(a<SIDE)).all(1)]
    return np.unique(a[:,0]*SIDE+a[:,1])

def decode(blob):
    magic,kind,count=HEADER.unpack_from(blob)
    if magic!=b'63' or kind>=len(METHODS):raise ValueError('Bad header')
    out=np.zeros(SIDE*SIDE,bool);pos=HEADER.size
    if kind==0:
        ids=np.frombuffer(blob,'<u2',count,pos);pos+=2*count
        out[ids]=True
    else:
        for _ in range(count):
            q,pos,mode=read_record(blob,pos)
            if mode not in (0,kind):raise ValueError('Codec mismatch')
            out[raster(q,mode==0)]=True
    if pos!=len(blob):raise ValueError('Packet length mismatch')
    return out.reshape(SIDE,SIDE)

def candidates(p,kind):
    if len(p)<=4:
        records=[make_record(p,'literal',0)]
    else:
        options={'polyline':(2,3,4,6,8,12,16,24,32,48,64,96,128),
                 'fourier':(1,2,3,4,6,8,12,16,24,32,48,64),
                 'bezier':(1,2,3,4,6,8,12,16,24)}
        limit={'polyline':len(p),'fourier':len(p)-2,'bezier':max(1,len(p)//3)}[kind]
        records=[make_record(p,kind,k) for k in options[kind] if k<=limit]
    ids=(p[:,0]*SIDE+p[:,1]).astype(int)
    result=[(b'',0)]
    for rec in records:
        q,end,mode=read_record(rec,0)
        if end!=len(rec):raise ValueError('Bad record')
        guess=raster(q,mode==0)
        hits=len(np.intersect1d(guess,ids,assume_unique=True))
        # Target-aware allocation, explicitly an oracle reconstruction study.
        utility=2*hits-len(guess)
        if utility>result[-1][1]:result.append((rec,utility))
    return result

def encode_all(mask,budgets):
    """Cache candidate fits across budgets. Optimize sum of per-path utilities
    by multiple-choice knapsack. Overlap between paths is scored after decoding.
    """
    chains=paths(mask)
    ids=np.array([int(a*SIDE+b) for p in chains for a,b in p],dtype='<u2')
    for cap in budgets:
        n=min(len(ids),(cap-HEADER.size)//2)
        chosen=ids[np.linspace(0,len(ids)-1,n,dtype=int)] if n else ids[:0]
        yield 'sparse',cap,HEADER.pack(b'63',0,n)+chosen.tobytes(),0,0
    for index,kind in enumerate(METHODS[1:],1):
        groups=[candidates(p,kind) for p in chains]
        limit=max(budgets)-HEADER.size
        value=np.zeros(limit+1,dtype=np.int32);back=[]
        for choices in groups:
            prev=value;value=prev.copy();which=np.zeros(limit+1,np.uint8)
            for k,(rec,score) in enumerate(choices[1:],1):
                cost=len(rec)
                if cost>limit:continue
                opt=prev[:-cost]+score
                better=opt>value[cost:]
                value[cost:][better]=opt[better];which[cost:][better]=k
            back.append(which)
        for cap in budgets:
            left=cap-HEADER.size;selected=[]
            for choices,which in zip(reversed(groups),reversed(back)):
                rec=choices[int(which[left])][0]
                if rec:selected.append(rec);left-=len(rec)
            literal=sum(len(q) for q in selected if q[0]==0)
            curve_count=sum(q[0]!=0 for q in selected)
            yield kind,cap,HEADER.pack(b'63',index,len(selected))+b''.join(selected),literal,curve_count

def tests():
    masks=[np.zeros((SIDE,SIDE),bool) for _ in range(5)]
    masks[1][4,8]=True;masks[2][10,2:98]=True
    masks[3][np.arange(90),np.rint(50+12*np.sin(np.arange(90)/12)).astype(int)]=True
    masks[4][10:85,60]=True;masks[4][40,10:100]=True;masks[4][0,0]=True
    for i,m in enumerate(masks):
        seen=set()
        for name,cap,packet,_,_ in encode_all(m,BUDGETS):
            assert len(packet)<=cap and (name,cap) not in seen
            seen.add((name,cap));p=decode(packet)
            assert p.shape==m.shape
            if (name=='sparse' and cap>=5+2*m.sum()) or i in (0,1,2) and name!='sparse':
                assert np.array_equal(m,p),(i,name,cap)
        assert len(seen)==len(METHODS)*len(BUDGETS)
    print('Synthetic packet, budget, straight-line and sparse round-trip tests passed.')

def locate(run):
    for p in (run,*run.parents):
        if (p/'args.json').is_file() and (p/'seed_56'/'windows.csv').is_file():
            cfg=json.loads((p/'args.json').read_text())
            if cfg.get('arch')=='v52' and not cfg.get('smoke') and set(cfg.get('seeds',[]))=={56,57,58}:return p
    raise ValueError('Pass the completed V61A directory or its V56A parent.')

def gallery(truth,valid,packets,file):
    from PIL import ImageDraw
    canvas=Image.new('RGB',(4*244,274),'white');draw=ImageDraw.Draw(canvas)
    for i,(name,packet) in enumerate(packets.items()):
        p=decode(packet);pic=np.full((SIDE,SIDE,3),252,np.uint8)
        pic[p&truth]=(0,130,90);pic[p&~truth]=(225,75,30);pic[truth&~p]=(35,100,235)
        pic[~valid]=(205,211,218)
        canvas.paste(Image.fromarray(pic).resize((240,240),Image.Resampling.NEAREST),(i*244,28))
        draw.text((i*244+4,7),f'{name}  {len(packet)} B',fill='black')
    canvas.save(file)

def report(rows,b,out):
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False)
    ep=b.summarize(df)
    keys=['episode','horizon','region','method']
    meta=df.groupby(keys)[['packet_bytes','literal_bytes','curve_records']].mean().reset_index()
    ep=ep.merge(meta,on=keys,validate='one_to_one')
    ep['budget']=ep.method.str.rsplit('_',n=1).str[-1].astype(int)
    ep['codec']=ep.method.str.rsplit('_',n=1).str[0]
    ep.to_csv(out/'episodes.csv',index=False)
    metrics=['dice','f1_10cm','precision','recall','packet_bytes','literal_bytes','curve_records']
    s=ep.groupby(['horizon','region','budget','codec'])[metrics].mean()
    s['max_bytes']=df.groupby(['horizon','region','budget','codec']).packet_bytes.max()
    s.to_csv(out/'summary.csv')
    print(TITLE)
    for region in ('full','historical_only'):
        print('2s',region,'equal episode means')
        print(s.xs((2.,region)).round(4).to_string())
    pairs=[]
    for (h,r,cap),g in ep.groupby(['horizon','region','budget']):
        p=g.pivot(index='episode',columns='codec',values='dice')
        for k,ref in [('fourier','bezier'),('fourier','polyline'),('fourier','sparse'),('bezier','sparse')]:
            d=(p[k]-p[ref]).dropna()*100
            pairs.append(dict(horizon=h,region=r,budget=cap,codec=k,reference=ref,
                              episodes=len(d),wins=int((d>0).sum()),gain_pp=d.mean()))
    pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path);ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args();tests()
    if args.self_test:return
    if not args.run:ap.error('Use --run with the V61A or V56A directory')
    import dwd_v56a as b
    import torch
    torch.set_num_threads(2)
    run=locate(args.run.resolve());split=run/'split.csv'
    manifest=pd.read_csv(split,dtype=str,keep_default_na=False)
    if set(manifest.role)!={'train','val'} or manifest.sha256.duplicated().any() or manifest.groupby('group').role.nunique().max()>1:
        raise ValueError('Unexpected V56A split')
    val=manifest[manifest.role=='val']
    if len(val)!=5 or set(val.family.str.lower())!={'x'} or set(val.status)!={'native_candidate'}:
        raise ValueError('Expected five native X development episodes')
    if args.smoke:val=val.iloc[:1]
    refpath=run/'seed_56'/'windows.csv';motion=run.parent.parent/'motion.npy'
    def fingerprint():
        return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (split,refpath,motion)}
    hashes=fingerprint()
    df=pd.read_csv(refpath)
    df=df[(df.method=='history')&(df.task=='perimeter')&df.episode.isin(val.sha256)]
    ref=df.set_index(['episode','anchor','target','horizon','region'])
    if not ref.index.is_unique:raise ValueError('Duplicate reference key')
    expected=set(df[df.region=='full'][['episode','anchor','target','horizon']].itertuples(index=False,name=None))
    if set(i[0] for i in expected)!=set(val.sha256):raise ValueError('Missing episode reference')
    cal=np.load(motion,allow_pickle=False)
    out=run/('v63a_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir();print(TITLE,'\nOutput',out,flush=True)
    info=dict(status='running',scope=TITLE,smoke=args.smoke,budget_bytes=BUDGETS,
              methods=METHODS,grid_cm=5,source_sha256=hashes,
              note='Target-aware fits, target-aware path allocation. Packet bytes exclude decoder and workspace. Historical-only is a support proxy.')
    (out/'protocol.json').write_text(json.dumps(info,indent=2))
    val.to_csv(out/'development.csv',index=False)
    rows=[];seen=set()
    for j,r in enumerate(val.itertuples(index=False)):
        print('Development',j+1,'/',len(val),r.episode,flush=True)
        items=sorted(b.a.read(r,cal),key=lambda item:item[4][1])
        if args.smoke:items=[q for q in items if q[4][3]==2.][:3]
        if not items:raise ValueError('No target windows')
        pictured=False
        for x,_,y,_,key in items:
            sig,anchor,target,h=key
            if sig!=r.sha256 or key not in expected or key in seen:raise ValueError('Window mismatch')
            seen.add(key)
            valid=y[2]>0;truth=(y[0]>0)&valid
            masks=b.region_masks(torch.from_numpy(x[None,:2]),valid[None])
            for reg,m in masks.items():
                old=ref.loc[(*key,reg)]
                if int(old.truth)!=int((truth&m[0]).sum()) or int(old.valid_cells)!=int(m[0].sum()):
                    raise ValueError('Reference target or mask mismatch')
            panel={}
            for name,cap,blob,literal,ncurves in encode_all(truth,BUDGETS):
                if len(blob)>cap:raise ValueError('Packet over budget')
                pred=decode(blob)
                if name=='sparse' and 5+2*int(truth.sum())<=cap and not np.array_equal(truth,pred):
                    raise ValueError('Lossless sparse verification failed')
                if h==2 and not pictured and cap==128:
                    panel[name]=blob
                    (out/f'ep{j}_{name}.bin').write_bytes(blob)
                for reg in ('full','historical_only'):
                    c=b.counts(pred,truth,masks[reg][0])
                    rows.append(dict(seed=56,episode=sig,anchor=anchor,target=target,horizon=h,
                        task='perimeter',region=reg,method=f'{name}_{cap}',codec=name,budget=cap,
                        packet_bytes=len(blob),literal_bytes=literal,curve_records=ncurves,**c))
            if panel:
                gallery(truth,valid,panel,out/f'ep{j}_128B.png');pictured=True
        print('Windows completed',len(seen),flush=True)
    if not args.smoke and seen!=expected:raise ValueError('Incomplete development coverage')
    if fingerprint()!=hashes:raise ValueError('Reference files changed')
    report(rows,b,out)
    info.update(status='complete',windows=len(seen))
    (out/'protocol.json').write_text(json.dumps(info,indent=2))
    print('Green = hit, orange = extra, blue = missed, gray = invalid.')
    print('Reference counts and byte caps passed. Development only. Saved',out)
if __name__=='__main__':main()
