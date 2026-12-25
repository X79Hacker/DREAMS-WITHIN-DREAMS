"""V52. Standalone BEV experiment using V51 split, motion and frozen V51B.
Use only logged planned controls and observations up to the anchor. Simulator
camera poses and labeled depth are privileged past observations. No test access.
"""
import argparse, json, webbrowser
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt as edt
import torch
from torch import nn
import torch.nn.functional as F
import dwd_v51_fix as v

def grid(points):
    m=np.zeros((120,120),bool)
    r=np.floor(60-points.real*20).astype(int)
    c=np.floor(60-points.imag*20).astype(int)
    ok=(r>=0)&(r<120)&(c>=0)&(c<120)
    m[r[ok],c[ok]]=1
    return m

def depth(ep,d,t,records):
    fields=['image','u','v','z_depth_m','rgb_pixel_aligned','image_capture_sim_s','surface','region_label']
    f=pd.read_csv(ep/'depth/image-samples.csv',usecols=fields,low_memory=False)
    f=f[f.rgb_pixel_aligned.astype(str).str.lower().isin(['1','true','1.0'])]
    f=f[(f.z_depth_m>.03)&(f.z_depth_m<12)&f.u.between(0,1)&f.v.between(0,1)]
    masks=(f.surface.fillna('').astype(str)+' '+f.region_label.fillna('').astype(str)).str.contains('boundary|curb|edge|perimeter',case=False)
    f=f[masks]
    groups=f.groupby(f.image.map(v.key)).indices
    clouds=[]
    for i,name in enumerate(d.image):
        k=v.key(name)
        if k not in groups:
            clouds.append(np.array([],complex))
            continue
        a=f.iloc[groups[k]]
        b=records[k]
        if (b['frame_id']!=d.frame_id.iloc[i] or b.get('rgb_pixel_aligned') is not True
            or abs(float(b['capture_sim_s'])-t[i])>1e-5
            or not np.allclose(a.image_capture_sim_s,t[i],atol=1e-5,rtol=0)):
            raise ValueError('Depth time or frame mismatch '+k)
        P=np.asarray(b['camera_projection_matrix']).reshape(4,4).T
        M=np.asarray(b['camera_world_matrix']).reshape(4,4).T
        z=a.z_depth_m.to_numpy()
        x=(2*a.u.to_numpy()-1+P[0,2])*z/P[0,0]
        y=(1-2*a.v.to_numpy()+P[1,2])*z/P[1,1]
        xyz=M[:3,:3]@np.stack([x,y,-z])+M[:3,3:4]
        clouds.append(xyz[0]-1j*xyz[2])
    if not any(map(len,clouds)): raise ValueError('No recognized boundary depth samples in '+str(ep))
    return clouds

def dist(m):
    return edt(~m) if m.any() else np.full(m.shape,170.)

def features(clouds,t,a,center,heading):
    # Unique observed cells per frame. No label-derived validity mask in the input.
    hits=np.zeros((120,120),np.float32)
    age=np.zeros_like(hits)
    rot=np.exp(-1j*heading)
    for i in range(a+1):
        current=grid((clouds[i]-center)*rot)
        hits+=current
        age[current]=np.exp(-(t[a]-t[i])/2)
    mem=hits>0
    return np.stack([current,mem,np.minimum(hits/6,1),age,np.exp(-dist(mem)/3)]).astype('f')

def read_episode(r,cal):
    ep=Path(r.path)
    d,t,pos,yaw,cmd=v.telemetry(r)
    idx=v.load(ep/'world_model/index.json')
    records={v.key(b['image']):b for b in idx['records']}
    clouds=depth(ep,d,t,records)
    out=[]
    for item in v.prepare(r,cal):
        sig,a,j,h=item[4]
        if item[3] is None: continue
        move,angle,u=v.plan(cmd[a:j],np.diff(t[a:j+1]),cal,h)
        center=pos[a]+move*np.exp(1j*yaw[a])
        x=features(clouds,t,a,center,yaw[a]+angle)
        boundary,valid=np.unpackbits(item[3],axis=-1).astype(bool)
        path=ep/records[v.key(d.image.iloc[j])]['ego_prefix']/'road.pgm'
        with Image.open(path) as im: road=np.asarray(im)>0
        if road.shape!=valid.shape: raise ValueError('Bad road shape')
        y=np.stack([boundary,road,valid,np.clip(dist(boundary)/6,0,1)]).astype('f')
        out.append((x,u,y,item if r.role=='val' else None))
    return out

class Spatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=v.block(5,12)
        self.b=v.block(12,24,2)
        self.c=v.block(24,48,2)
        self.d=v.block(48,64,2)
        self.plan=nn.Sequential(nn.Linear(20,64),nn.SiLU(),nn.Linear(64,64))
        self.up3=v.block(112,48)
        self.up2=v.block(72,24)
        self.up1=v.block(36,12)
        self.head=nn.Conv2d(12,3,1)
    def forward(self,x,u):
        a=self.a(x)
        b=self.b(a)
        c=self.c(b)
        d=self.d(c)+self.plan(u)[:,:,None,None]
        def join(z,skip):
            return torch.cat([F.interpolate(z,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],1)
        z=self.up3(join(d,c))
        z=self.up2(join(z,b))
        return self.head(self.up1(join(z,a)))

def pack(items,device):
    return [torch.from_numpy(np.stack([r[i] for r in items])).to(device) for i in range(3)]

def fit(data,args,device,out):
    if not data: raise ValueError('No native training windows')
    torch.manual_seed(args.seed)
    model=Spatial().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0007)
    rng=np.random.default_rng(args.seed)
    for epoch in range(args.epochs):
        order=rng.permutation(len(data))
        total=0
        for start in range(0,len(data),args.batch_size):
            x,u,y=pack([data[i] for i in order[start:start+args.batch_size]],device)
            b,road,mask,distance=y.unbind(1)
            opt.zero_grad(set_to_none=True)
            z,s,dt=model(x,u).unbind(1)
            def avg(a): return (a*mask).sum()/mask.sum().clamp_min(1)
            loss=v.loss(z,b,mask)+.3*avg(F.binary_cross_entropy_with_logits(s,road,reduction='none'))
            loss=loss+.25*avg(abs(dt.sigmoid()-distance))+.25*avg(distance*z.sigmoid())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
            opt.step()
            total+=loss.item()*len(x)
        print('Epoch',epoch+1,'loss',round(total/len(data),5),flush=True)
        torch.save(model.state_dict(),out/'spatial.pt')
    return model.eval()

def metrics(p,t,m,support):
    p=p&m
    t=t&m
    hit=(p&t).sum()
    pr=(p&(dist(t)<=2)).sum()/max(1,p.sum())
    rec=(t&(dist(p)<=2)).sum()/max(1,t.sum())
    return dict(dice=(2*hit+1)/(p.sum()+t.sum()+1),precision=hit/max(1,p.sum()),
                recall=hit/max(1,t.sum()),f1_10cm=2*pr*rec/max(1.e-9,pr+rec),
                pred=p.sum(),truth=t.sum(),far_pred=(p&~support).sum(),far_truth=(t&~support).sum(),
                far_hit=(p&t&~support).sum(),near_truth=(t&support).sum(),near_hit=(p&t&support).sum())

def picture(out,n,meta,panels,t,m):
    canvas=Image.new('RGB',(1280,330),'white')
    draw=ImageDraw.Draw(canvas)
    draw.text((16,8),meta,fill='black')
    for i,(title,p) in enumerate(panels):
        colors=np.array([[248,249,251],[213,76,42],[36,104,208],[12,132,91]],'uint8')
        rgb=colors[p.astype(int)+2*t.astype(int)]
        rgb[~m]=[190,200,210]
        draw.text((12+256*i,32),title,fill='black')
        canvas.paste(Image.fromarray(rgb).resize((240,240),0),(8+256*i,54))
    draw.text((12,305),'Green = match     Orange = extra     Blue = missed     Gray = invalid     Forward up, 5 cm/cell',fill='black')
    file=f'frame_{n:04d}.png'
    canvas.save(out/file,compress_level=1)
    return file

@torch.inference_mode()
def evaluate(data,model,run,args,device,out):
    old=v.Outline().to(device)
    old.load_state_dict(torch.load(run/'models.pt',map_location='cpu',weights_only=True)['v51b'])
    old.eval()
    ref=pd.read_csv(run/'windows.csv')
    ref=ref[(ref.model=='v51b')&ref.bev_dice.notna()].set_index(['episode','anchor','target','horizon'])
    if not ref.index.is_unique: raise ValueError('Duplicate reference keys')
    rows=[]; images=[]; seen=set(); drift=0.
    for start in range(0,len(data),args.batch_size):
        items=data[start:start+args.batch_size]
        x,u,y=pack(items,device)
        xx,uu,_,_,_=v.batch([r[3] for r in items],device)
        oldmask=(old(xx,uu,True)[1]>=0).cpu().numpy()
        pred=(model(x,u)[:,0]>=0).cpu().numpy()
        for i,(f,_,labels,item) in enumerate(items):
            sig,a,j,h=item[4]
            k=(sig,a,j,h)
            if k in seen or k not in ref.index: raise ValueError('Window mismatch '+str(k))
            seen.add(k)
            t,_,m=labels[:3].astype(bool)
            support=dist(f[1]>0)<=2
            panels=[('Current projected',f[0]>0),('Memory projected',f[1]>0),('Frozen V51B',oldmask[i]),('V52 spatial',pred[i])]
            for name,p in panels:
                score=metrics(p,t,m,support)
                if name=='Frozen V51B': drift=max(drift,abs(score['dice']-float(ref.at[k,'bev_dice'])))
                rows.append(dict(episode=sig,anchor=a,target=j,horizon=h,model=name,**score))
            meta=f'{sig[:10]}   frame {a} to {j}    +{h:g}s'
            images.append((h,picture(out,len(images),meta,panels+[('Actual future',t)],t,m)))
    if not seen or (not args.smoke and seen!=set(ref.index)): raise ValueError('Incomplete validation coverage')
    df=pd.DataFrame(rows)
    df.to_csv(out/'windows.csv',index=False)
    ep=df.drop(columns=['anchor','target']).groupby(['episode','horizon','model']).mean()
    for key in ['near','far']:
        ep[key+'_recall']=ep[key+'_hit']/ep[key+'_truth'].replace(0,np.nan)
    ep.to_csv(out/'episodes.csv')
    summary=ep.groupby(['horizon','model']).mean()[['dice','f1_10cm','precision','recall','pred','truth','near_recall','far_recall']]
    summary.to_csv(out/'summary.csv')
    print(summary.round(4).to_string())
    msg=f'{len(seen)} windows. Frozen V51B max Dice drift {drift:.8f}'
    if drift>1e-5: msg='WARNING: check drift before comparing. '+msg
    print(msg)
    for h,g in ep.groupby(level='horizon'):
        z=g.dice.unstack('model')
        diff=z['V52 spatial']-z['Frozen V51B']
        print(f'{h:g}s Dice change {100*diff.mean():+.3f} pp, wins {(diff>0).sum()}/{len(diff)}')
    gallery=['<meta charset=utf-8><title>V52 BEV</title><style>body{font:16px system-ui;margin:2% auto;width:96%;max-width:1280px}img{width:100%}nav{position:sticky;top:0;background:white;padding:12px}h2{scroll-margin-top:60px}</style><h1>V52 / Future boundaries</h1>',msg,
          '<nav>'+''.join(f'<a href="#s{h}">{h:g}s</a> &nbsp; ' for h in sorted(set(h for h,_ in images)))+'</nav>']
    for h in sorted(set(h for h,_ in images)):
        gallery.append(f'<h2 id="s{h}">{h:g} seconds</h2>')
        gallery.extend(f'<img loading="lazy" src="{f}" alt="forecast comparison">' for horizon,f in images if h==horizon)
    page=out/'index.html'
    page.write_text('\n'.join(gallery),encoding='utf-8')
    if not args.no_open: webbrowser.open(page.resolve().as_uri())

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--epochs',type=int,default=8)
    ap.add_argument('--seed',type=int,default=52)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--no-open',action='store_true')
    args=ap.parse_args()
    if min(args.epochs,args.batch_size)<1: ap.error('Positive epochs and batch size required')
    run=args.run
    df=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    if df.sha256.duplicated().any() or df.groupby('group').role.nunique().max()>1: raise ValueError('Split overlap')
    df=df[(df.status=='native_candidate')&df.role.isin(['train','val'])]
    if set(df.role)!={'train','val'}: raise ValueError('Need native training and validation')
    print(df.groupby(['role','family']).size())
    if args.smoke:
        args.epochs=1
        df=df.groupby('role').head(1)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    out=run/('v52_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Device',device,'Output',out.resolve(),flush=True)
    df.to_csv(out/'split.csv',index=False)
    (out/'args.json').write_text(json.dumps(vars(args),default=str,indent=2))
    cal=np.load(run/'motion.npy',allow_pickle=False)
    sets={'train':[],'val':[]}
    for r in df.itertuples(index=False):
        print(r.role,r.episode,flush=True)
        items=read_episode(r,cal)
        sets[r.role].extend(items[:16] if args.smoke else items)
    print('Windows', {k:len(x) for k,x in sets.items()},flush=True)
    model=fit(sets['train'],args,device,out)
    evaluate(sets['val'],model,run,args,device,out)
    print('Saved',out.resolve())
if __name__=='__main__': main()
