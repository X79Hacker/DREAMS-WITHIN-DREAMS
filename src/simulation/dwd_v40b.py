"""V40B phase correlation validation. Frozen forecasts, BEV-only pose jitter. Drop1 hides the
last second in the recent BEV branch only. Budget covers archive payload only."""
import hashlib
import struct
import time
from scipy.fft import dct,idct
from scipy.interpolate import make_interp_spline
import os,copy
from pathlib import Path
import argparse,json
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
def lift(p,c,limit):
    w,h,fx,fy,cx,cy,f,l,m,plane=c
    x,y=p[p[:,1]>cy].T
    z=fy*(m-plane)/(y-cy)
    ok=(z>.05)&(z<=limit)
    return complex(f,l)+z[ok]*(1-1j*(x[ok]-cx)/fx)

class Map:
    def __init__(self,cell):
        self.cell=cell
        self.cells={}

    def add(self,world,t):
        # One centroid vote per occupied cell per observation.
        if not len(world): return np.empty(0,complex)
        keys,index=np.unique(np.floor(np.c_[world.real,world.imag]/self.cell).astype(np.int64),
                             axis=0,return_inverse=True)
        index=index.ravel()
        centers=(np.bincount(index,world.real)+1j*np.bincount(index,world.imag))/np.bincount(index)
        for key,z in zip(map(tuple,keys),centers):
            _,n,_=self.cells.get(key,(0,0,0))
            self.cells[key]=(z,n+1,t)
        return centers

    def read(self,pos,yaw,t,radius):
        if not self.cells: return np.array([],complex),np.array([],int),np.array([],float)
        z,n,last=map(np.asarray,zip(*self.cells.values()))
        rel=(z-pos)*np.exp(-1j*yaw)
        ok=np.abs(rel)<=radius
        return rel[ok],n[ok],t-last[ok]

def score(mask,ref,tree):
    pts=(np.argwhere(mask)[:,::-1]+.5)*6
    a=tree.query(pts)[0] if len(pts) else np.array([np.hypot(1920,1080)])
    b=cKDTree(pts).query(ref)[0] if len(pts) else a
    r=dict(empty=int(not len(pts)),cells=len(pts),chamfer=(a.mean()+b.mean())/2,gap95=np.quantile(b,.95))
    for t in (12,24):
        pr=(a<=t).mean()
        rec=(b<=t).mean()
        r.update({f'f1_{t}':2*pr*rec/max(pr+rec,1e-12),f'coverage_{t}':rec,f'precision_{t}':pr})
    return r

MODES=('control','current','persistent')

def project_bev(rel,count,age,pose,c):
    w,h,fx,fy,cx,cy,f,l,m,plane=c
    dx,dy,ang=pose
    v=(rel-complex(dx,dy))*np.exp(-1j*ang)-complex(f,l)
    z=np.maximum(v.real,.05)
    x=(cx-fx*v.imag/z)*320/w
    y=(cy+fy*(m-plane)/z)*180/h
    ok=(v.real>.05)&(x>=0)&(x<320)&(y>=0)&(y<180)
    idx=y[ok].astype(int)*320+x[ok].astype(int)
    # current, accumulated occupancy, observation support, recency
    features=np.zeros((4,180*320),np.uint8)
    features[1,idx]=255
    features[0,idx[age[ok]<=1e-7]]=255
    np.maximum.at(features[2],idx,np.rint(255*np.minimum(count[ok]/8.,1)).astype(np.uint8))
    np.maximum.at(features[3],idx,np.rint(255*np.exp(-age[ok]/2.)).astype(np.uint8))
    ids=np.flatnonzero(features[1]).astype(np.uint16)
    return ids,features[:,ids]

def paths3d(paths,c,limit):
    # Preserve order in the VISOMETRA open paths. Never join separate runs.
    w,h,fx,fy,cx,cy,f,l,m,plane=c
    for path in paths:
        x,y=path.real,path.imag
        z=fy*(m-plane)/np.maximum(y-cy,1.e-8)
        good=(x>=0)&(x<w)&(y>cy)&(y<h)&(z>.05)&(z<=limit)
        ids=np.flatnonzero(good)
        for ix in np.split(ids,np.flatnonzero(np.diff(ids)>1)+1):
            if len(ix)<2: continue
            a=complex(f,l)+z[ix]*(1-1j*(x[ix]-cx)/fx)
            s=np.r_[0.,np.cumsum(np.abs(np.diff(a)))]
            if s[-1]<.005: continue
            n=int(np.clip(np.ceil(s[-1]/.005)+1,2,4096))
            yield np.interp(np.linspace(0,s[-1],n),s,a)

def encode(a,method,k):
    n=len(a)
    b=2*k+3
    if method=='raw' or n<=b:
        return n,'raw',a.astype('complex64')
    if method=='fourier':
        # Subtract endpoint trend so the residual is periodic at the seam.
        r=a-np.linspace(a[0],a[-1],n)
        f=np.fft.fft(r[:-1],norm='forward')
        data=np.r_[a[0],a[-1],f[:k+1],f[-k:]]
    elif method=='dct':
        data=dct(a,norm='ortho')[:b]
    elif method in ('spline','linear'):
        data=np.interp(np.linspace(0,n-1,b),np.arange(n),a)
    else: raise ValueError(method)
    return n,method,data.astype('complex64')

def decode(record):
    n,name,q=record
    if name=='raw': return q.astype(complex)
    if name=='fourier':
        k=(len(q)-3)//2
        f=np.zeros(n-1,complex)
        f[:k+1]=q[2:k+3]
        f[-k:]=q[-k:]
        a=np.fft.ifft(f,norm='forward')
        return np.linspace(complex(q[0]),complex(q[1]),n)+np.r_[a,a[0]]
    if name=='dct': return idct(q.astype(complex),n=n,norm='ortho')
    x=np.linspace(0,1,len(q))
    t=np.linspace(0,1,n)
    if name=='linear': return np.interp(t,x,q)
    return make_interp_spline(x,q,k=3)(t)

import torch
import torch.nn as nn
import torch.nn.functional as F
class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.Conv2d(25,8,3,padding=1),nn.SiLU())
        self.block=nn.Sequential(nn.Conv2d(18,16,3,padding=1),nn.SiLU(),
            nn.Conv2d(16,16,3,padding=2,dilation=2),nn.SiLU(),
            nn.Conv2d(16,12,3,padding=4,dilation=4),nn.SiLU(),nn.Conv2d(12,1,1))
        nn.init.zeros_(self.block[-1].weight)
        nn.init.zeros_(self.block[-1].bias)

    def forward(self,z,ctx,maps,mode):
        if mode=='control': maps=torch.zeros_like(maps)
        elif mode=='current':
            now=maps[:,:1]
            maps=torch.cat((now,now,now*(32/255),now),1)
        prob=z.sigmoid()
        time=torch.arange(len(z),device=z.device).remainder(2).float().view(-1,1,1,1).expand_as(z)
        moved=F.interpolate(self.context(ctx),size=(180,320),mode='bilinear',align_corners=False)
        cues=torch.cat((z.clamp(-10,10)/10,prob,F.avg_pool2d(prob,7,1,3),time,
                        maps,F.max_pool2d(maps[:,:2],5,1,2),moved),1)
        return z+2.5*self.block(cues).tanh()



CODECS={'adaptiveS':('spline',None)}
SCENES={'intact':0.,'drop1':1.}
LEVELS=[0,2,5]
LOG=[]
TYPES=('raw','fourier','dct','linear','spline')
EPS=3.
AUDIT=[]

def xy(a):
    return np.column_stack((a.real,a.imag))

def adaptive(line,method,tree):
    for k in (2,4,8,16,32,64):
        rec=encode(line,method,k)
        if rec[1]=='raw': break
        q=decode(rec)
        err=500*(tree.query(xy(q))[0].mean()+cKDTree(xy(q)).query(xy(line))[0].mean())
        if err<=EPS:
            return rec,k,err
    rec=encode(line,'raw',0)
    err=np.abs(line-decode(rec)).mean()*1000
    return rec,0,err

def make_packets(lines,t):
    result={key:[struct.pack('<d',t)] for key in CODECS}
    for line in lines:
        tree=cKDTree(xy(line))
        for key,(method,k) in CODECS.items():
            if k is None:
                (n,kind,q),used,err=adaptive(line,method,tree)
                AUDIT.append(dict(codec=key,k=used,points=n,bytes=8+q.nbytes,error_mm=err))
            else:
                n,kind,q=encode(line,method,k)
            result[key].extend([struct.pack('<IHH',n,TYPES.index(kind),len(q)),q.astype('<c8').tobytes()])
    return {key:b''.join(parts) for key,parts in result.items()}

def unpack(packet):
    stamp=struct.unpack_from('<d',packet)[0]
    i=8
    lines=[]
    while i<len(packet):
        n,kind,count=struct.unpack_from('<IHH',packet,i)
        i+=8
        q=np.frombuffer(packet,dtype='<c8',count=count,offset=i)
        i+=8*count
        lines.append(decode((n,TYPES[kind],q)))
    return stamp,np.concatenate(lines) if lines else np.empty(0,complex)

def select(frames,key,cap):
    chosen=[]
    used=0
    for _,packets in reversed(frames):
        packet=packets[key]
        if len(packet)==8 or len(packet)>cap: continue
        if used+len(packet)>cap: break
        chosen.append(packet)
        used+=len(packet)
    return chosen[::-1],used

def perturb(d,sig,level,draw):
    # Integrate independent per-interval errors in forward speed and yaw rate.
    # Same underlying random draws across levels. Preserve lateral motion.
    if not level: return d
    dt=np.diff(d.sim_time_s.to_numpy(float))
    if (dt<0).any(): raise ValueError('Nonmonotone timestamps')
    z=d.gt_x_m.to_numpy(float)+1j*d.gt_y_m.to_numpy(float)
    angle=np.unwrap(np.deg2rad(d.gt_yaw_deg.to_numpy(float)))
    key=hashlib.sha256(f'{sig}/{draw}'.encode()).digest()
    rng=np.random.default_rng(int.from_bytes(key[:8],'little'))
    error=rng.normal(size=(len(dt),2))*[.02,np.deg2rad(1)]*level*dt[:,None]
    theta=angle+np.r_[0.,np.cumsum(error[:,1])]
    body=np.diff(z)*np.exp(-.5j*(angle[1:]+angle[:-1]))
    path=z[0]+np.r_[0j,np.cumsum((body+error[:,0])*np.exp(.5j*(theta[1:]+theta[:-1])))]
    result=d.copy()
    result['gt_x_m']=path.real
    result['gt_y_m']=path.imag
    result['gt_yaw_deg']=np.rad2deg(theta)
    return result

def register(src,dst):
    # Phase-only correlation in the anchor frame. Search locally around odometry.
    from scipy.fft import rfft2,irfft2
    if min(len(src),len(dst))<40: return 1+0j,0j,False
    tree=cKDTree(xy(dst))
    def grid(z):
        g=np.zeros((512,512),np.float32)
        ix=np.rint(xy(z)/.025).astype(int)+256
        ix=ix[(ix.min(1)>=0)&(ix.max(1)<512)]
        g[ix[:,0],ix[:,1]]=1
        return rfft2(g)
    a=grid(dst)
    sample=src[::max(1,len(src)//1600)]
    def cost(z):
        d=tree.query(xy(z))[0]
        return np.minimum(d,.10).mean(),(d<.08).mean()
    old,_=cost(sample)
    best=old
    ans=(1+0j,0j,False)
    if old<.0005: return ans
    x,y=np.mgrid[-4:5,-4:5]
    for angle in (0,-1,1,-2,2,-4,4):
        r=np.exp(1j*np.deg2rad(angle))
        cross=a*grid(src*r).conj()
        corr=irfft2(cross/(np.abs(cross)+1e-6))
        local=corr[x,y]
        for i in np.argsort(local.ravel())[-3:]:
            u=.025*complex(x.flat[i],y.flat[i])
            if abs(u)>.10001 or local.flat[i]<=0: continue
            err,overlap=cost(sample*r+u)
            value=err+.005*abs(u)+.0001*abs(angle)
            if overlap>=.2 and value<best and value+.0005<old*.96:
                best=value
                ans=(r,u,True)
    return ans

def filter_points(z,n,age,recent):
    # Keep novel areas outside local overlap. Discard weak, older conflicts.
    if not len(recent) or not len(z): return np.ones(len(z),bool)
    dist=cKDTree(xy(recent)).query(xy(z))[0]
    return (dist<=.035)|(dist>.18)|(n>=2)|(age<=3.)

def build_maps(data,read,anchors,poses,cam,cap,sig='synthetic',draw=1):
    result=[]
    for level in sorted(set(LEVELS+[0])):
        print('BEV pose noise',level,flush=True)
        part=level_maps(perturb(data,sig,level,draw),read,anchors,poses,cam,cap,level,sig)
        if not result: result=part
        else:
            for x,y in zip(result,part): x.update(y)
    return result

def level_maps(data,read,anchors,poses,cam,cap,level,sig):
    t=data.sim_time_s.to_numpy(float)
    body=data.gt_x_m.to_numpy(float)+1j*data.gt_y_m.to_numpy(float)
    yaw=np.deg2rad(data.gt_yaw_deg.to_numpy(float))
    if np.any(np.diff(t)<0) or not all(np.isfinite(x).all() for x in (t,body,yaw)):
        raise ValueError('Check timestamps or poses')
    names=data.image.astype(str).tolist()
    curves=audit.curves_for(read,set(names[:max(anchors)+1]))
    memory=Map(.005)
    result=[None]*len(anchors)
    n=0
    next_t=t[0]
    frames=[]
    recent=[]

    w,h,fx,fy,cx,cy,*_=cam
    for j in np.argsort(anchors):
        a=int(anchors[j])
        while n<=a:
            paths=curves.get(names[n],[])
            if paths:
                pts=audit.points(np.asarray(audit.draw(paths,1920))>0)
                def world(p):
                    return body[n]+np.exp(1j*yaw[n])*lift(p,cam,6.)
                all_pts=world(pts)
                memory.add(all_pts,t[n])
                # Blank the central 50 percent of image width before lifting.
                side=world(pts[np.abs(pts[:,0]-w/2)>=w/4])
                recent.append((t[n],all_pts,side))
            if t[n]>=next_t-1e-6:
                lines=[body[n]+np.exp(1j*yaw[n])*q for q in paths3d(paths,cam,6.)]
                frames.append((t[n],make_packets(lines,t[n])))
                next_t=t[n]+.5
            n+=1
        recent=[r for r in recent if t[a]-r[0]<2.]
        frames=[r for r in frames if t[a]-r[0]<=10.]
        active=[r for r in frames if t[a]-r[0]>=2.]
        def project(mem):
            cloud=mem.read(body[a],yaw[a],t[a],6.)
            return [project_bev(*cloud,p,cam) for p in poses[j,1:]]
        item={'v31b':(project(memory),0,0,0.)} if level==0 else {}
        packets,size=select(active,'adaptiveS',cap)
        assert size<=cap
        archive=Map(.005)
        oldest=0.
        for packet in packets:
            stamp,cloud=unpack(packet)
            assert 2<=t[a]-stamp<=10
            oldest=max(oldest,t[a]-stamp)
            archive.add(cloud,stamp)
        src,count,age=archive.read(body[a],yaw[a],t[a],6.)
        for scene,gap in SCENES.items():
            prefix=f'n{level}_{scene}_'
            mem=Map(.005)
            for stamp,cloud,_ in recent:
                if t[a]-stamp>=gap: mem.add(cloud,stamp)
            item[prefix+'none']=(project(mem),0,0,0.)
            dst=mem.read(body[a],yaw[a],t[a],6.)[0]
            r,u,accepted=register(src,dst)
            for kind in ('plain','phase','select','both'):
                z=src*r+u if kind in ('phase','both') else src
                keep=filter_points(z,count,age,dst) if kind in ('select','both') else np.ones(len(z),bool)
                mapped=[project_bev(z[keep],count[keep],age[keep],p,cam) for p in poses[j,1:]]
                item[prefix+kind]=(mapped,size,len(packets),oldest)
                LOG.append(dict(episode=sig,anchor=a,level=level,scene=scene,method=kind,
                    fit_accepted=accepted,fit_deg=np.angle(r,deg=True),fit_cm=100*abs(u),
                    before=len(src),kept=keep.sum(),recent=len(dst)))
        result[j]=item
    return result

def dense_maps(ds,batch,source='v31b'):
    maps=np.zeros((len(batch[0]),2,4,180*320),np.uint8)
    for b,(e,i) in enumerate(zip(batch[0].tolist(),batch[1].tolist())):
        d=ds.episodes[e]
        for k,(ids,values) in enumerate(d['bev'][d['lookup'][i]][source][0]):
            maps[b,k][:,ids]=values
    return maps.reshape(-1,4,180,320)


def variants():
    modes={'v31b':('v31b',None)}
    for level in LEVELS:
        for scene in SCENES:
            p=f'n{level}_{scene}_'
            modes[p+'none']=(p+'none',None)
            for kind in ('plain','phase','select','both'): modes[p+kind]=(p+'none',p+kind)
    return modes

@torch.no_grad()
def run_heads(ds,batch,inputs,reference,modes):
    z,ctx,full=inputs
    maps={'v31b':full}
    for key in list(modes)[1:]:
        maps[key]=torch.from_numpy(dense_maps(ds,batch,key)).to(z.device).float()/255
    masks={}
    for name,(scene,key) in modes.items():
        x=maps[scene] if key is None else torch.maximum(maps[scene],maps[key])
        result=reference(z,ctx,x,'persistent')
        if not torch.isfinite(result).all(): raise ValueError('Invalid forecast')
        masks[name]=(result.reshape(-1,2,180,320)>0).cpu().numpy()
    return masks

def main():
    global audit,warp,LEVELS,EPS,SCENES
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=Path('v28_memory_20261215_164919_345468'))
    ap.add_argument('--batch-size',type=int,default=2)
    ap.add_argument('--head',choices=['dual','ordered','recent'],default='dual')
    ap.add_argument('--experiment',type=Path,default=Path('v31b_20261215_213229_032430'))
    ap.add_argument('--seed',type=int,default=42)

    ap.add_argument('--budget-kib',type=int,default=8)
    ap.add_argument('--noise',type=int,nargs='+',default=LEVELS)
    ap.add_argument('--draw',type=int,default=1)
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    LEVELS=sorted(set(args.noise+[0]))
    cap=args.budget_kib*1024
    if cap<1024 or min(LEVELS)<0: ap.error('Invalid budget or level')
    if args.self_test: return self_test()
    import dwd_v19a as audit
    import dwd_v17_future_warp as warp
    from dwd_v28_memory import History,Dual,motion,v19,v21,v22d,DataLoader
    modes=variants()
    ck=torch.load(args.experiment/'last.pt',map_location='cpu',weights_only=True)
    if ck['head']!=args.head or Path(ck['run']).resolve()!=args.run.resolve():
        raise ValueError('Specify the same --run and --head as V31B')
    torch.manual_seed(args.seed)
    if args.batch_size<1: ap.error('Positive batch size required')
    print('V40B phase correlation | frozen V31B and archived geometry',flush=True)
    state=torch.load(args.run/'last.pt',map_location='cpu',weights_only=True)
    v24_path=Path(state['v24_run'])/'best.pt'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    v24_state = torch.load(v24_path, map_location='cpu', weights_only=True)
    v21_run, motion_run = Path(v24_state['v21_run']), Path(v24_state['motion_run'])
    cfg21 = motion.config(v21_run)
    v19run = Path(cfg21['v19c_run'])
    cfg19 = motion.config(v19run)
    v17run = Path(cfg19['source_run'])
    cfg17 = motion.config(v17run)
    cfg16 = motion.config(Path(cfg17['v16_run']))
    raw_meta = (Path(cfg16['v14']) / 'run_metadata.json').read_bytes()
    meta = __import__('json').loads(raw_meta)
    control = (Path(cfg16['v15_run']) / 'control.pt').read_bytes()
    if warp.digest(control) != cfg16['control_sha256']:
        raise ValueError('V15 control checkpoint changed')

    split = pd.read_csv(v17run / 'episode_split.csv')
    held_out = set(split.telemetry_sha256.astype(str))
    v19_state = torch.load(v19run / 'last.pt', map_location='cpu', weights_only=True)
    v21_state = torch.load(v21_run / 'last.pt', map_location='cpu', weights_only=True)
    original_motion = torch.load(motion_run / 'last.pt', map_location='cpu', weights_only=True)
    if Path(original_motion['source_run']).resolve() != v19run.resolve():
        raise ValueError('V22C and V24 use different V19C decoder runs')

    baseline = v19.Decoder().to(device).eval()
    baseline.load_state_dict(v19_state['models']['direct320'])
    baseline.requires_grad_(False)
    new_net = motion.Motion(v24_state['odometry']['cal'].cpu().numpy()).to(device).eval()
    new_net.load_state_dict(v24_state['odometry'])

    if set(split.split)!={'train','validation'}: raise ValueError('Unexpected split')
    if split.empty or split.telemetry_sha256.duplicated().any():
        raise ValueError('Invalid development split')
    new_net.requires_grad_(False)

    source=Path(cfg16['cache'])/warp.digest(control+raw_meta+b'v16a')[:16]
    features=Path(cfg17['cache'])/cfg17['feature_key']
    cache=Path('dataset_cache/v19c_01')/cfg17['feature_key']
    readers=dict(audit.V.discover([Path(x) for x in meta['training_roots']]))
    out=Path('v40b_phase_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Output',out.resolve(),device,flush=True)
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    sets={key:History() for key in ('train','validation')}
    manifest=[]; labels={}
    split=split[split.split=='validation']
    for n,row in enumerate(split.itertuples(index=False),1):
        print('Preparing',n,'/',len(split),row.split,flush=True)
        ds=sets[row.split]
        read=readers[row.episode]
        old_cache=source/row.telemetry_sha256
        feature_cache=features/row.telemetry_sha256
        start=len(ds.rows)
        ds.add(row, old_cache, feature_cache, cache, read, meta, False)
        with np.load(old_cache/'data.npz', allow_pickle=False) as saved:
            enabled = bool(saved['enabled'])
        d = ds.episodes[-1]
        data = audit.session(row.episode, read, row.telemetry_sha256)
        cam = warp.camera(read) if enabled else None
        trajectory = warp.v16.v11.estimated_trajectory(
            data, meta['calibration_forward'], meta['calibration_turn'])
        past, future = d['past'], d['future']
        if np.any(np.diff(past,axis=1)<0):
            raise ValueError('History out of order')
        examples, intervals = motion.examples(data, past[:, -1], future)
        p, commands, idx, _ = motion.batch(examples, device)
        with torch.no_grad():
            poses = new_net(p, commands, idx, 'odometry').cpu().numpy().astype(float)
        if not np.isfinite(poses).all(): raise ValueError('Bad forecast')


        del ds.rows[start:]
        times=data.sim_time_s.to_numpy(float)
        keep=[]
        older=[]
        for i,tail in enumerate(past):
            anchor=tail[-1]
            wanted=times[anchor]-np.array([3.8,2.8,1.8,1.2])
            if wanted[0]<times[0]-1e-6: continue
            ids=np.array([audit.V.nearest_index(times,q) for q in wanted])
            if np.max(np.abs(times[ids]-wanted))>.15 or np.any(np.diff(times[np.r_[ids,tail]])<=0): continue
            keep.append(i)
            older.append([*ids,anchor])
        manifest.append(dict(episode=row.episode,split=row.split,geometry=enabled,total=len(past),eligible=len(keep)))
        if not keep: continue
        yaw=np.deg2rad(data.gt_yaw_deg.to_numpy(float))
        d['turn_deg']=np.abs(np.angle(np.exp(1j*(yaw[future]-yaw[past[:,-1,None]])),deg=True))
        if not enabled: raise ValueError('Geometry unavailable: '+row.episode)
        d['bev']=build_maps(data,read,past[keep,-1],poses[keep],cam,cap,str(row.episode),args.draw)
        grid,valid=v22d.grids(poses[keep],cam)
        recent=v22d.project(d['direct320'],past[keep],cam,trajectory,poses[keep])
        early=v22d.project(d['direct320'],np.asarray(older),cam,trajectory,poses[keep])
        if not np.array_equal(early[:,-1],recent[:,-1]): raise ValueError('Anchor mismatch')
        d.update(packed=np.concatenate([early[:,:4],recent],axis=1),
                 forecast_grid=grid,forecast_valid=valid,lookup={i:j for j,i in enumerate(keep)})
        ds.rows.extend((len(ds.episodes)-1,i) for i in keep)
    pd.DataFrame(manifest).to_csv(out/'manifest.csv',index=False)
    pd.DataFrame(LOG).to_csv(out/'registration.csv',index=False)
    if AUDIT:
        audit_table=pd.DataFrame(AUDIT)
        audit_table.to_csv(out/'segments.csv',index=False)
        audit_table.groupby(['codec','k']).agg(segments=('points','size'),mean_bytes=('bytes','mean'),mean_error_mm=('error_mm','mean')).to_csv(out/'allocation.csv')
        AUDIT.clear()
    val=sets['validation']
    print(len(val),'eligible windows',flush=True)
    if not len(val): raise ValueError('No eligible validation windows')
    import torch.nn as nn
    import torch.nn.functional as F
    train=sets['train']
    head=Dual().to(device)
    head.variant=args.head
    head.load_state_dict(state['heads'][args.head])
    head.eval().requires_grad_(False)

    @torch.no_grad()
    def frozen(ds,batch):
        rgb,ctx=v19.shared(batch,device)
        hist,prior,_=batch[-1]['direct320']
        prior=prior.to(device).float()
        seq=batch[-1]['aligned'].to(device).float()
        base=baseline(rgb,ctx,hist.to(device).float(),prior)
        z=head(base,seq,prior,ctx)[:,1:].flatten(0,1)
        moved=ctx.reshape(len(rgb),3,50,45,80)[:,1:,24:49].flatten(0,1)
        maps=torch.from_numpy(dense_maps(ds,batch)).to(device).float()/255
        return z,moved,maps


    reference=Fusion().to(device)
    reference.load_state_dict(ck['models']['persistent'])
    reference.eval().requires_grad_(False)
    old=pd.read_csv(args.experiment/'windows.csv')
    old=old[old.model=='persistent'].copy()
    old['horizon_s']=old.horizon_s.round(2)
    old=old[old.horizon_s.isin([.5,1.])].set_index(['episode','window','horizon_s'])
    if not old.index.is_unique: raise ValueError('Duplicate V31B windows')
    loader=DataLoader(val,batch_size=args.batch_size,shuffle=False,num_workers=0)
    rows=[]; seen=set()
    with torch.no_grad():
        for step,batch in enumerate(loader,1):
            inputs=frozen(val,batch)
            masks=run_heads(val,batch,inputs,reference,modes)
            for b,(e,i) in enumerate(zip(batch[0].tolist(),batch[1].tolist())):
                d=val.episodes[e]
                for k,h in enumerate((.5,1.)):
                    j=d['future'][i,k+1]
                    ref=d[f'ref{j}']
                    if not len(ref): continue
                    key=(d['name'],i,h)
                    prev=old.loc[key]
                    if int(prev.frame)!=j or key in seen: raise ValueError('V31B window mismatch')
                    seen.add(key)
                    turn='sharp' if d['turn_deg'][i,k+1]>=15 else 'other'
                    tree=cKDTree(ref)
                    for name,mask in masks.items():
                        stats=score(mask[b,k],ref,tree)
                        drift=max(abs(stats[f'f1_{t}']-prev[f'f1_{t}']) for t in (12,24)) if name=='v31b' else np.nan

                        source_key=modes[name][1] or modes[name][0]
                        _,size,count,age=d['bev'][d['lookup'][i]][source_key]
                        rows.append(dict(episode=d['name'],window=i,frame=int(j),turn=turn,horizon_s=h,
                            model=name,archive_bytes=size,keyframes=count,oldest_s=age,
                            archive_available=float(count>0),drift=drift,**stats))
            if step%20==0 or step==len(loader): print('Validation',step,'/',len(loader),flush=True)
    if seen!=set(old.index): raise ValueError('Incomplete V31B window match')
    report(rows,out)

def report(rows,out):
    df=pd.DataFrame(rows)
    df.to_csv(out/'windows.csv',index=False)
    drift=df.drift.max()
    print('V31B maximum window absolute drift',drift)
    if not np.isfinite(drift) or drift>.0001: raise ValueError('Inspect baseline drift in windows.csv')
    data=pd.concat([df,df.assign(turn='all')],ignore_index=True)
    ep=data.drop(columns=['window','frame','drift']).groupby(['turn','horizon_s','model','episode']).mean(numeric_only=True)
    ep.to_csv(out/'episodes.csv')
    means=ep.groupby(level=['turn','horizon_s','model']).mean()
    means.to_csv(out/'means.csv')

    print('1 s | validation only | BEV-only perturbations')
    print(means.loc[('all',1.)][['f1_24','f1_12','coverage_24','chamfer','gap95','archive_bytes']].round(6))
    rng=np.random.default_rng(40)
    pairs=[]
    for (turn,h),g in ep.groupby(level=['turn','horizon_s']):
        tests=[]
        for level in LEVELS:
            for scene in SCENES:
                p=f'n{level}_{scene}_'
                tests.extend((p+x,p+y) for x,y in [('plain','none'),('both','plain'),('phase','plain'),('select','plain'),('both','phase'),('both','select')])
        for model,ref in tests:
            delta=g.xs(model,level='model')-g.xs(ref,level='model')
            if delta.isna().any().any(): raise ValueError('Incomplete pairs')
            x=delta.f1_24.to_numpy()
            lo,hi=np.quantile(rng.choice(x,(3000,len(x))).mean(1),[.025,.975]) if len(x)>1 else (np.nan,np.nan)
            pairs.append(dict(turn=turn,horizon_s=h,model=model,reference=ref,episodes=len(x),
                wins=int((x>0).sum()),f1_gain=x.mean(),low=lo,high=hi,strict_gain=delta.f1_12.mean(),
                precision_gain=delta.precision_24.mean(),coverage_gain=delta.coverage_24.mean(),
                chamfer_reduction=-delta.chamfer.mean(),gap95_reduction=-delta.gap95.mean()))
    paired=pd.DataFrame(pairs)
    paired.to_csv(out/'paired.csv',index=False)
    print('Positive favors model | descriptive episode bootstrap')

    focus=paired[(paired.turn=='all') & (paired.horizon_s==1) & paired.reference.str.endswith('_plain')]
    print('Default primary: n2_drop1_phase vs n2_drop1_plain')
    print(focus.round(6).to_string(index=False))
    focus.to_csv(out/'headline.csv',index=False)
    print('Saved',out.resolve())
def self_test():
    global audit
    from types import SimpleNamespace as NS
    from tempfile import TemporaryDirectory
    torch.set_num_threads(2)
    torch.manual_seed(38)
    t=np.arange(62)/10
    data=pd.DataFrame(dict(sim_time_s=t,gt_x_m=t*.02,gt_y_m=t*0,gt_yaw_deg=t*0,image=t.astype(str)))
    path=np.linspace(120,1700,256)+1j*(800+45*np.sin(np.linspace(0,5,256)))
    audit=NS(curves_for=lambda r,n:{j:[path] for j in n if float(j)<4.8},
             draw=lambda p,w:np.ones(1),points=lambda m:np.c_[path.real,path.imag])

    cap=32768
    bev=build_maps(data,None,np.array([50]),np.zeros((1,3,3)),(1920,1080,900,900,960,540,0,0,.2,0),cap)
    ds=NS(episodes=[dict(bev=bev,lookup={0:0})])
    batch=(torch.tensor([0]),torch.tensor([0]))
    full=torch.from_numpy(dense_maps(ds,batch)).float()/255
    assert full.any() and dense_maps(ds,batch,'n0_drop1_plain').any()
    assert all(x[1]<=cap for x in bev[0].values())
    z=np.linspace(0,1,400)+0j
    r,u,ok=register(z+.025j,z)
    assert ok and abs(u+.025j)<.001
    assert not register(z,z)[2] and not register(z,z[:0])[2]
    assert filter_points(np.array([.07j,.3j]),np.ones(2),np.full(2,4.),z).tolist()==[False,True]
    modes=variants()
    masks=run_heads(ds,batch,(torch.zeros(2,1,180,320),torch.zeros(2,25,45,80),full),Fusion().eval(),modes)
    assert len(masks)==1+len(SCENES)*len(LEVELS)*5
    rows=[]
    ref=audit.points(None)
    for name,mask in masks.items():
        _,size,count,age=bev[0][modes[name][1] or modes[name][0]]
        for k,h in enumerate((.5,1.)):
            for i in range(2):
                rows.append(dict(episode=str(i),window=0,frame=k,turn='sharp',horizon_s=h,
                    model=name,archive_bytes=size,keyframes=count,oldest_s=age,archive_available=float(count>0),
                    drift=0.,**score(mask[0,k],ref,cKDTree(ref))))
    with TemporaryDirectory() as td: report(rows,Path(td))
    print('Synthetic checks passed')

if __name__=='__main__': main()
