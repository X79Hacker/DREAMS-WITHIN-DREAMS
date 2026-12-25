"""V51 paired development experiment. Run beside v51_prepare_*/episodes.csv.
Logged motor actions through the forecast are assumed to be known plans.
Past simulator poses used for alignment. No future pose input.
Approximate planar projection only. The auxiliary target is future ego boundary.
"""
import csv,json,argparse,hashlib,math,time
from pathlib import Path
from datetime import datetime
from PIL import Image,ImageDraw
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import torch
from torch import nn
import torch.nn.functional as F
H=(.5,1.,2.,3.,5.)
def lift(p,c,limit):
    w,h,fx,fy,cx,cy,f,l,m,plane=c
    x,y=p[p[:,1]>cy].T
    z=fy*(m-plane)/(y-cy)
    ok=(z>.05)&(z<=limit)
    return complex(f,l)+z[ok]*(1-1j*(x[ok]-cx)/fx)

def render(local,c,move,angle):
    w,h,fx,fy,cx,cy,f,l,m,plane=c
    v=(local-move)*np.exp(-1j*angle)-complex(f,l)
    v=v[v.real>.05]
    u=(cx-fx*v.imag/v.real)*320/w
    y=(cy+fy*(m-plane)/v.real)*180/h
    ok=(u>=0)&(y>=0)&(u<320)&(y<180)
    mask=np.zeros((180,320),bool)
    mask[y[ok].astype(int),u[ok].astype(int)]=1
    return mask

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


def raster(points):
    m=np.zeros((180,320),bool)
    x,y=np.floor(points/6).astype(int).T
    m[y.clip(0,179),x.clip(0,319)]=1
    return m

def block(i,o,s=1):
    return nn.Sequential(nn.Conv2d(i,o,3,s,1),nn.GroupNorm(4,o),nn.SiLU(),
                         nn.Conv2d(o,o,3,1,1),nn.GroupNorm(4,o),nn.SiLU())

class Outline(nn.Module):

    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(block(9, 24, 2), block(24, 48, 2), block(48, 64, 2))
        self.cond = nn.Sequential(nn.Linear(20, 64), nn.SiLU(), nn.Linear(64, 128))
        self.dec = nn.Sequential(block(64, 64), nn.Conv2d(64, 64, 1), nn.PixelShuffle(4), nn.Conv2d(4, 4, 3, 1, 1), nn.PixelShuffle(2))
        self.register_buffer('coords', torch.stack(torch.meshgrid(torch.linspace(-1, 1, 180), torch.linspace(-1, 1, 320), indexing='ij'))[None])
        self.pos = nn.Parameter(torch.randn(1, 360, 64) * 0.02)
        self.tokens = nn.Linear(1, 64)
        self.mix = nn.Sequential(*[nn.TransformerEncoderLayer(64, 4, 128, 0.0, batch_first=True, norm_first=True) for _ in range(2)])
        self.local = nn.Conv2d(24, 8, 1)
        self.region = nn.Conv2d(48, 8, 1)
        self.context = nn.Conv2d(64, 8, 1)
        self.refine = nn.Sequential(block(25, 16), nn.Conv2d(16, 4, 1), nn.PixelShuffle(2))
        nn.init.zeros_(self.refine[-2].weight)
        nn.init.zeros_(self.refine[-2].bias)
        self.temporal = nn.TransformerEncoderLayer(64, 4, 128, 0.0, batch_first=True, norm_first=True)
        self.time_weight = nn.Linear(64, 1)
        nn.init.zeros_(self.time_weight.weight)
        nn.init.zeros_(self.time_weight.bias)
        self.plan = nn.Linear(3, 64)
        self.order = nn.Parameter(torch.randn(1, 5, 64) * 0.02)
        self.cross = nn.MultiheadAttention(64, 4, batch_first=True)
        nn.init.zeros_(self.cross.out_proj.weight)
        nn.init.zeros_(self.cross.out_proj.bias)
        self.native = nn.Sequential(nn.Conv2d(64, 32, 1), nn.SiLU(), nn.AdaptiveAvgPool2d((6, 10)), nn.Flatten(), nn.Linear(1920, 256), nn.SiLU(), nn.Linear(256, 16 * 15 * 15), nn.Unflatten(1, (16, 15, 15)), nn.ConvTranspose2d(16, 16, 4, 2, 1), nn.SiLU(), nn.ConvTranspose2d(16, 8, 4, 2, 1), nn.SiLU(), nn.ConvTranspose2d(8, 1, 4, 2, 1))

    def forward(self, x, u, use_bev=False):
        n = x.shape[0]
        fine = self.enc[0](torch.cat([x, self.coords.expand(n, -1, -1, -1)], 1))
        mid = self.enc[1](fine)
        z = self.enc[2](mid)
        a, b = self.cond(u[:, :20]).chunk(2, 1)
        z = z * (1 + a[:, :, None, None]) + b[:, :, None, None]
        patches = F.adaptive_avg_pool2d(x[:, :6], (6, 10)).flatten(1)
        q = self.tokens(patches.unsqueeze(-1) * 20) + self.pos
        q = q + F.adaptive_avg_pool2d(z, (6, 10)).flatten(2).transpose(1, 2).repeat(1, 6, 1)
        q = self.mix(q)
        plan = self.plan(u[:, :15].reshape(n, 5, 3)) + self.order
        q = q + self.cross(q, plan, plan, need_weights=False)[0]
        q = q.reshape(n, 6, 60, 64)
        seq = q.transpose(1, 2).reshape(n * 60, 6, 64)
        weights = self.time_weight(self.temporal(seq)).softmax(1)
        pooled = (seq * weights).sum(1).reshape(n, 60, 64)
        r = pooled.transpose(1, 2).reshape(n, 64, 6, 10)

        def resize(t, shape):
            return F.interpolate(t, shape, mode='bilinear', align_corners=False)
        z = z + resize(r, z.shape[-2:])
        b = self.native(z)[:, 0] if use_bev else None
        logits = self.dec(z)[:, :, :180]
        size = fine.shape[-2:]
        fused = torch.cat([self.local(fine), resize(self.region(mid), size), resize(self.context(z), size), F.avg_pool2d(logits, 2)], 1)
        logits = logits + self.refine(fused)
        return (logits[:, 0], b)

def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def key(s):
    return str(s).replace('\\','/').split('/')[-1].lower()

def split(df):
    if df.sha256.duplicated().any(): raise ValueError('Duplicate telemetry')
    df=df.copy()
    roles={'bypass':'train','doubles':'train','tree':'train','x':'val','offsetneck':'test','asymy':'test'}
    def role(r):
        if r.status=='legacy_candidate': return 'train'
        if r.status!='native_candidate': return 'review'
        return roles.get(str(r.family).strip().lower(),'review')
    df['role']=df.apply(role,axis=1)
    if df.groupby('group').role.nunique().max()>1: raise ValueError('Layout group overlap')
    if set(df.role)!={'train','val','test'}: raise ValueError('Check family names and review rows')
    return df

def telemetry(row):
    ep=Path(row.path)
    if hashlib.sha256((ep/'data.csv').read_bytes()).hexdigest()!=row.sha256:
        raise ValueError('Telemetry changed after audit')
    d=pd.read_csv(ep/'data.csv',low_memory=False)
    d=d[d.image.fillna('').str.len()>0].reset_index(drop=True)
    def col(a,b):
        return d[a if a in d else b].to_numpy(float)
    t=col('sim_time_s','image_capture_sim_s')
    pos=col('gt_x_m','x_m')+1j*col('gt_y_m','y_m')
    yaw=np.unwrap(np.deg2rad(col('gt_yaw_deg','yaw_deg')))
    def motor(side):
        a=col('pwm_'+side,'pwm_'+side)/255
        if 'dir_'+side in d:
            dr=d['dir_'+side].astype(str).str.upper()
            a=np.where(dr.str.startswith(('REV','BACK','BWD')), -np.abs(a),a)
            a=np.where(dr.isin(['STOP','BRAKE','COAST']),0,a)
        return a
    l,r=motor('left'),motor('right')
    cmd=np.stack([(l+r)/2,r-l],1)
    if not np.isfinite(np.c_[t,pos,yaw,cmd]).all() or np.any(np.diff(t)<=0):
        raise ValueError('Invalid time, pose or PWM')
    return d,t,pos,yaw,cmd

def basis(c):
    a,b=c.T
    return np.c_[a,b,a*abs(a),b*abs(b),a*abs(b),b*abs(a)]

def calibrate(train):
    xx=np.eye(6)*.05
    xy=np.zeros((6,2))
    for row in train:
        _,t,pos,yaw,c=telemetry(row)
        dt=np.diff(t)
        speed=(np.diff(pos)*np.exp(-.5j*(yaw[1:]+yaw[:-1]))).real/dt
        v=np.c_[speed,np.diff(yaw)/dt]
        ok=(dt>.01)&(dt<.35)&(abs(speed)<5)&(abs(v[:,1])<12)
        x=basis(c[:-1])[ok]
        xx+=x.T@x
        xy+=x.T@v[ok]
    return np.linalg.solve(xx,xy)

def plan(commands,dt,cal,h):
    rates=basis(commands)@cal
    ds,da=(rates*dt[:,None]).T
    angle=da.sum()
    move=(ds*np.exp(1j*(np.cumsum(da)-da/2))).sum()
    chunks=np.array_split(np.c_[commands,dt],5)
    u=np.r_[np.concatenate([x.mean(0) if len(x) else np.zeros(3) for x in chunks]),
            move.real,move.imag,np.sin(angle),np.cos(angle),h]
    return move,angle,u.astype('f')

def outlines(ep):
    paths={}
    with (ep/'depth/image-outlines.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if r['layer']!='original': continue
            k=key(r.get('image_name') or r['image'])
            g=(r.get('region_id'),r.get('path_id'),r.get('source'))
            pts=paths.setdefault(k,{}).setdefault(g,[])
            x,y=float(r['u']),float(r['v'])
            good=r['camera_edge_closure']=='0' and 0<=x<=1 and 0<=y<=1
            pts.append((int(r['vertex']), (min(1919,round(1920*x)),min(1079,round(1080*y))) if good else None))
    result={}
    for k,groups in paths.items():
        im=Image.new('1',(1920,1080))
        pen=ImageDraw.Draw(im)
        for pts in groups.values():
            last=None
            for idx,pt in sorted(pts,key=lambda a:a[0]):
                if pt and last and idx==last[0]+1: pen.line([last[1],pt],fill=1)
                last=(idx,pt) if pt else None
        y,x=np.nonzero(np.asarray(im))
        if len(x): result[k]=np.stack([x,y],1).astype(np.int16)
    return result

def bev_label(ep,b,d,j,t):
    if (b.get('status')!='complete' or b.get('rgb_pixel_aligned') is not True
        or b['frame_id']!=d.frame_id.iloc[j] or abs(float(b['capture_sim_s'])-t[j])>1e-5):
        raise ValueError('Unaligned BEV record')
    folder=(ep/b['ego_prefix']).resolve()
    if ep.resolve() not in folder.parents: raise ValueError('Unsafe path')
    def pgm(layer):
        with Image.open(folder/(layer+'.pgm')) as im:
            if im.size!=(120,120): raise ValueError('Unexpected BEV shape')
            return np.asarray(im)>0
    target,valid=pgm('boundary'),pgm('valid')
    if not valid.any(): return None
    return np.packbits(np.stack([target & valid,valid]),axis=-1)

def prepare(row,cal):
    ep=Path(row.path)
    d,t,pos,yaw,cmd=telemetry(row)
    cam=load(ep/'metadata.json')['camera']
    if (cam['width'],cam['height'])!=(1920,1080): raise ValueError('Expected HD')
    if np.max(np.abs(cam.get('mount_yaw_pitch_roll_deg',[0,0,0])))>.01:
        raise ValueError('Rotated camera needs full projection')
    c=(1920,1080,*[cam[k] for k in ('fx','fy','cx','cy')],*cam['mount_body_xyz_m'],0.)
    if c[-2]<=0: raise ValueError('Camera height')
    names=list(map(key,d.image))
    points=outlines(ep)
    refs=[points.get(n,np.empty((0,2),np.int16)) for n in names]
    if not any(map(len,refs)): raise ValueError('No compatible outlines')
    clouds=[lift(p,c,12) for p in refs]
    native=row.status=='native_candidate'
    records={}
    if native:
        idx=load(ep/'world_model/index.json')
        if abs(idx['ego_grid']['resolution_m']-.05)>1e-6: raise ValueError('BEV resolution')
        records={key(b['image']):b for b in idx['records']}
    labels={}
    data=[]
    mem=Map(.025)
    last=-100
    for a,now in enumerate(t):
        mem.add(pos[a]+clouds[a]*np.exp(1j*yaw[a]),now)
        if now<t[0]+3.8-1e-6 or now<last+.5-1e-6 or not len(refs[a]): continue
        wanted=now-np.array([3.8,1.8,.8,.3,0])
        ids=np.abs(t[:a+1,None]-wanted).argmin(0)
        if np.max(abs(t[ids]-wanted))>.15 or np.any(np.diff(ids)<=0): continue
        last=now
        hist=[(pos[i]-pos[a]+clouds[i]*np.exp(1j*yaw[i]))*np.exp(-1j*yaw[a]) for i in ids]
        hist.append(mem.read(pos[a],yaw[a],now,12)[0])
        for h in H:
            j=int(abs(t-now-h).argmin())
            if j<=a or abs(t[j]-now-h)>.11 or not len(refs[j]): continue
            move,ang,u=plan(cmd[a:j],np.diff(t[a:j+1]),cal,h)
            x=np.stack([render(p,c,move,ang) for p in hist]+[raster(refs[a])])
            y=raster(refs[j])
            if native and j not in labels:
                b=records.get(names[j])
                labels[j]=bev_label(ep,b,d,j,t) if b else None
            data.append((np.packbits(x,axis=-1),u,np.packbits(y,axis=-1),labels.get(j),
                         (row.sha256,a,j,h),refs[j] if row.role=='val' else None))
    return data

def batch(items,device):
    def tensor(a): return torch.as_tensor(a,dtype=torch.float32,device=device)
    def bits(a): return tensor(np.unpackbits(np.stack(a),axis=-1))
    x,u,y,b,_,_=zip(*items)
    ids=[i for i,v in enumerate(b) if v is not None]
    return bits(x),tensor(np.stack(u)),bits(y),ids,bits([b[i] for i in ids]) if ids else None

def loss(z,y,mask=None):
    mask=torch.ones_like(y) if mask is None else mask
    p=z.sigmoid()*mask
    dice=1-(2*(p*y).sum((1,2))+1)/(p.sum((1,2))+(y*mask).sum((1,2))+1)
    ce=F.binary_cross_entropy_with_logits(z,y,pos_weight=z.new_tensor(12.),reduction='none')
    return (dice+(ce*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)).mean()

def train(data,out,args,device):
    if not any(r[3] is not None for r in data): raise ValueError('No training BEV targets')
    torch.manual_seed(args.seed)
    import copy
    a=Outline().to(device)
    models={'v51a':a,'v51b':copy.deepcopy(a)}
    opts={k:torch.optim.AdamW(m.parameters(),lr=.0005) for k,m in models.items()}
    rng=np.random.default_rng(args.seed)
    for e in range(args.epochs):
        order=rng.permutation(len(data))
        for start in range(0,len(order),args.batch_size):
            items=[data[i] for i in order[start:start+args.batch_size]]
            x,u,y,ids,b=batch(items,device)
            for k,m in models.items():
                opt=opts[k]
                opt.zero_grad(set_to_none=True)
                use=k=='v51b' and bool(ids)
                z,p=m(x,u,use)
                err=loss(z,y)
                if use: err=err+args.weight*loss(p[ids],b[:,0],b[:,1])
                err.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
                opt.step()
            if start%(args.batch_size*200)==0:
                print('Epoch',e+1,'batch start',start,'/',len(order),flush=True)
        tmp=out/'pending.pt'
        torch.save({k:m.state_dict() for k,m in models.items()},tmp)
        tmp.replace(out/'models.pt')
    return models

@torch.no_grad()
def evaluate(models,data,out,args,device):
    rows=[]
    for k,m in models.items():
        m.eval()
        for i in range(0,len(data),args.batch_size):
            items=data[i:i+args.batch_size]
            x,u,_,ids,b=batch(items,device)
            z,p=m(x,u,k=='v51b')
            masks=(z>=0).cpu().numpy()
            for n,r in enumerate(items):
                ep,a,j,h=r[4]
                s=score(masks[n],r[5],cKDTree(r[5]))
                if k=='v51b' and n in ids:
                    t,v=b[ids.index(n)]
                    pred=(p[n]>=0)*v
                    s['bev_dice']=float((2*(pred*t).sum()+1)/(pred.sum()+t.sum()+1))
                rows.append(dict(episode=ep,anchor=a,target=j,horizon=h,model=k,**s))
    df=pd.DataFrame(rows)
    df.to_csv(out/'windows.csv',index=False)
    ep=df.drop(columns=['anchor','target']).groupby(['episode','horizon','model']).mean()
    ep.to_csv(out/'episodes.csv')
    print(ep.groupby(['horizon','model']).mean().round(5).to_string())
    rng=np.random.default_rng(args.seed)
    for h,g in ep.groupby(level='horizon'):
        diff=g.f1_24.unstack('model')
        d=(diff.v51b-diff.v51a).to_numpy()
        ci=np.quantile(rng.choice(d,(5000,len(d))).mean(1),[.025,.975])
        print(f'{h:g}s B-A F1@24 {100*d.mean():+.3f} pp, wins {(d>0).sum()}/{len(d)}, descriptive episode interval {100*ci}')
    print('Primary 2 s. X layout development only. Test episodes excluded.')

def preflight(df,out):
    issues=[]
    keep=[]
    for i,r in df.iterrows():
        if r.role=='test':
            keep.append(i)
            continue
        ep=Path(r.path)
        try:
            p=ep/'depth/image-outlines.csv'
            if not p.is_file():
                raise FileNotFoundError(str(p))
            with p.open(encoding='utf-8-sig',newline='') as f:
                reader=csv.DictReader(f)
                fields=set(reader.fieldnames or [])
                if not {'layer','u','v','vertex','camera_edge_closure'}<=fields or not fields.intersection({'image','image_name'}):
                    raise ValueError('Unsupported outline columns')
                if not any(a.get('layer')=='original' and a.get('camera_edge_closure')=='0' for a in reader):
                    raise ValueError('No original outline vertices')
            cam=load(ep/'metadata.json')['camera']
            if (cam['width'],cam['height'])!=(1920,1080) or np.max(np.abs(cam.get('mount_yaw_pitch_roll_deg',[0,0,0])))>.01:
                raise ValueError('Unsupported camera geometry')
            if len(cam['mount_body_xyz_m'])!=3 or cam['mount_body_xyz_m'][2]<=0:
                raise ValueError('Invalid camera mount')
            for keyname in ('fx','fy','cx','cy'):
                float(cam[keyname])
            telemetry(r)
            if r.status=='native_candidate' and not (ep/'world_model/index.json').is_file():
                raise FileNotFoundError('Missing native BEV index')
        except (FileNotFoundError,ValueError,KeyError,TypeError,csv.Error) as exc:
            issues.append(dict(episode=r.episode,path=r.path,role=r.role,status=r.status,
                               reason=f'{type(exc).__name__}: {exc}',legacy_fourier=r.get('legacy_fourier','')))
            print('Excluded',r.episode,issues[-1]['reason'],flush=True)
        else:
            keep.append(i)
    pd.DataFrame(issues,columns=['episode','path','role','status','reason','legacy_fourier']).to_csv(out/'excluded.csv',index=False)
    result=df.loc[keep].copy()
    result.to_csv(out/'split.csv',index=False)
    print('Preflight exclusions',len(issues),flush=True)
    print(result.groupby(['role','status']).size(),flush=True)
    if any(a['status']!='legacy_candidate' or 'Telemetry changed' in a['reason'] for a in issues):
        raise ValueError('Native cohort or telemetry changed. See excluded.csv. No training started.')
    if not ((result.role=='train') & (result.status=='native_candidate')).any() or not (result.role=='val').any():
        raise ValueError('Missing native train or validation set')
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',type=Path)
    ap.add_argument('--epochs',type=int,default=4)
    ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--seed',type=int,default=51)
    ap.add_argument('--weight',type=float,default=.25)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--preflight-only',action='store_true')
    args=ap.parse_args()
    if min(args.epochs,args.batch_size)<1: ap.error('Positive epochs and batch size required')
    files=sorted(Path.cwd().glob('v51_prepare_*/episodes.csv'))
    if args.manifest is None and not files: ap.error('Pass --manifest path/to/episodes.csv')
    path=args.manifest or files[-1]
    print('Manifest',path)
    df=split(pd.read_csv(path,dtype=str,keep_default_na=False))
    print(df.groupby(['role','status']).size())
    out=Path('v51fix_'+('smoke_' if args.smoke else 'paired_')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Output',out.resolve(),flush=True)
    df.to_csv(out/'requested_split.csv',index=False)
    df=preflight(df,out)
    if args.preflight_only: return
    if args.smoke:
        args.epochs=1
        df=df.groupby(['role','status']).head(2)
    (out/'args.json').write_text(json.dumps(vars(args),default=str,indent=2))
    tr=list(df[df.role=='train'].itertuples(index=False))
    cal=calibrate(tr)
    np.save(out/'motion.npy',cal)
    data={'train':[],'val':[]}
    counts=[]
    for r in df[df.role.isin(data)].itertuples(index=False):
        print('Preparing',r.role,r.episode,flush=True)
        try: samples=prepare(r,cal)
        except Exception as exc: raise RuntimeError(f'{r.path}: {exc}') from exc
        counts.append(dict(episode=r.episode,role=r.role,windows=len(samples),bev=sum(s[3] is not None for s in samples)))
        if args.smoke: samples=samples[:12]
        data[r.role].extend(samples)
    counts=pd.DataFrame(counts)
    counts.to_csv(out/'support.csv',index=False)
    print(counts.groupby('role')[['windows','bev']].sum())
    for role,items in data.items():
        print(role,len(items),'actual samples',sum(i[3] is not None for i in items),'BEV')
        if not items or (not args.smoke and set(i[4][-1] for i in items)!=set(H)):
            raise ValueError('Missing windows or horizons in '+role)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print('Device',device,flush=True)
    models=train(data['train'],out,args,device)
    evaluate(models,data['val'],out,args,device)
    print('Saved',out.resolve())
if __name__=='__main__': main()
