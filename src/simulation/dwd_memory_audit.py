"""Flat road oracle using recorded poses. Requires numpy, scipy, pandas."""
from pathlib import Path
import argparse, zipfile, json, hashlib, traceback
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

def points(x):
    return np.column_stack((x.real,x.imag))

def score(pred,target,tree):
    if not len(pred):
        return np.hypot(1920,1080)
    xy=points(pred)
    a=tree.query(xy)[0]
    b=cKDTree(xy).query(points(target))[0]
    return np.sqrt((np.mean(a*a)+np.mean(b*b))/2)

def analyze(read,label,seen):
    def csv(name,cols):
        with read(name) as stream:
            return pd.read_csv(stream,usecols=cols)
    data=csv('data.csv',['image','sim_time_s','gt_x_m','gt_y_m','gt_yaw_deg','gt_pitch_deg','gt_roll_deg','gt_v_mps'])
    data=data.dropna(subset=['image']).reset_index(drop=True)
    if len(data)<11 or data.image.duplicated().any() or not (data.sim_time_s.diff().iloc[1:]>0).all():
        raise ValueError('Need 11+ unique images in increasing time order')
    if data.isna().any().any() or data[['gt_pitch_deg','gt_roll_deg']].abs().max().max()>0.001:
        raise ValueError('Missing data or nonlevel camera platform')
    key=hashlib.sha256(data.to_csv(index=False).encode()).hexdigest()
    if key in seen:
        raise ValueError('Duplicate telemetry of '+seen[key])
    with read('depth/frames/'+Path(data.image.iloc[0]).name+'.json') as stream:
        cam=json.load(stream)['camera']
    if (cam['width'],cam['height'])!=(1920,1080) or any(cam['D']) or any(cam['mount_yaw_pitch_roll_deg']):
        raise ValueError('Requires level undistorted 1920x1080 camera')
    fx,fy,cx,cy=[cam[k] for k in ('fx','fy','cx','cy')]
    forward,left,height=cam['mount_body_xyz_m']
    depth=csv('depth/image-samples.csv',['image','world_y_m','world_x_m','world_z_m','image_x_continuous_px','image_y_continuous_px'])
    if depth.empty or not np.isfinite(depth.iloc[:,depth.columns!='image'].to_numpy(dtype=float)).all() or depth.world_y_m.std(ddof=0)>.0001 or np.ptp(depth.world_y_m.to_numpy())>.001:
        raise ValueError('Depth must describe one horizontal plane')
    h=height-depth.world_y_m.median()
    if h<=0: raise ValueError('Invalid plane height')
    yaw=np.unwrap(np.deg2rad(data.gt_yaw_deg.to_numpy()))
    rot=np.exp(1j*yaw)
    pos=data.gt_x_m.to_numpy()+1j*data.gt_y_m.to_numpy()+(forward+1j*left)*rot
    def project(local):
        return cx-fx*local.imag/local.real+1j*(cy+fy*h/local.real)
    ids=pd.Index(data.image).get_indexer(depth.image)
    if min(ids)<0: raise ValueError('Unmatched depth frame')
    local=(depth.world_x_m.to_numpy()-1j*depth.world_z_m.to_numpy()-pos[ids])/rot[ids]
    err=np.abs(project(local)-(depth.image_x_continuous_px.to_numpy()+1j*depth.image_y_continuous_px.to_numpy()))
    if not np.isfinite(err).all() or np.percentile(err,95)>1:
        raise ValueError('Camera reprojection p95 exceeds 1 pixel')
    fourier=csv('visometra/fourier.csv',['image','region_id','path_id','frequency','real','imaginary'])
    curves={}
    for (image,region,path),g in fourier.groupby(['image','region_id','path_id'],dropna=False):
        k=g.frequency.to_numpy()
        if not np.array_equal(np.sort(k),np.arange(-100,101)):
            raise ValueError('Expected Fourier orders -100 through 100')
        spec=np.zeros(256,complex)
        spec[k.astype(int)]=g.real.to_numpy()+1j*g.imaginary.to_numpy()
        curves.setdefault(image,[]).append(np.fft.ifft(spec)*256)
    p=[np.concatenate(curves[x]) if x in curves else np.empty(0,complex) for x in data.image]
    world=[]
    for i,u in enumerate(p):
        u=u[u.imag>cy+1e-6]
        world.append(pos[i]+rot[i]*(fy*h/(u.imag-cy))*(1-1j*(u.real-cx)/fx))
    trees=[cKDTree(points(x)) if len(x) else None for x in p]
    records=[]
    for i in range(len(p)-10):
        if not len(world[i]): continue
        history=np.concatenate(world[max(0,i-10):i+1])
        for step in range(1,11):
            j=i+step
            if trees[j] is None: continue
            change=np.degrees(yaw[j]-yaw[i])
            rec=dict(episode=label,start=i,step=step,seconds=data.sim_time_s[j]-data.sim_time_s[i],
                     yaw_change_deg=change,turn=abs(change)>=5,reverse=data.gt_v_mps.iloc[i:j].mean()<-.01,
                     persistence=score(p[i],p[j],trees[j]))
            for name,cloud in [('projection',world[i]),('memory',history)]:
                loc=(cloud-pos[j])/rot[j]
                uv=project(loc[loc.real>1e-6])
                uv=uv[(uv.real>=0)&(uv.real<1920)&(uv.imag>=0)&(uv.imag<1080)]
                rec[name]=score(uv,p[j],trees[j])
                rec[name+'_empty']=len(uv)==0
            rec['gain_px']=rec['projection']-rec['memory']
            records.append(rec)
    if not records: raise ValueError('No scoreable forecasts')
    seen[key]=label
    return records

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path,nargs='?',default=Path(r'C:\world model1'))
    args=parser.parse_args()
    if not args.root.is_dir(): parser.error('Folder missing: '+str(args.root))
    out=Path.cwd()/('memory_results_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Output:',out.resolve(),flush=True)
    seen={}
    records=[]
    skipped=[]
    def process(label,read):
        print('Reading',label,flush=True)
        try:
            rows=analyze(read,label,seen)
            records.extend(rows)
            print('Scored',len(rows),'forecasts',flush=True)
        except Exception as exc:
            skipped.append(dict(episode=label,reason=str(exc)))
            print('Skipped:',exc)
    for path in sorted(args.root.rglob('data.csv')):
        process(str(path.parent.relative_to(args.root)),lambda name:(path.parent/name).open('rb'))
    for path in sorted(args.root.rglob('*.zip')):
        try:
            with zipfile.ZipFile(path) as archive:
                roots=[x[:-8] for x in archive.namelist() if x=='data.csv' or x.endswith('/data.csv')]
                if not roots: skipped.append(dict(episode=str(path),reason='No data.csv in archive'))
                for prefix in roots:
                    process(str(path.relative_to(args.root))+'/'+prefix,lambda name:archive.open(prefix+name))
        except Exception as exc:
            skipped.append(dict(episode=str(path),reason=str(exc)))
    pd.DataFrame(skipped,columns=['episode','reason']).to_csv(out/'skipped.csv',index=False)
    if not records:
        print('No usable episodes. Check skipped.csv and folder layout.')
        return
    df=pd.DataFrame(records)
    df.to_csv(out/'frames.csv',index=False)
    cols=['persistence','projection','memory','gain_px']
    for key in ['episode','step',['turn','reverse']]:
        table=df.groupby(key)[cols].mean()
        table['forecasts']=df.groupby(key).size()
        table.to_csv(out/((key if isinstance(key,str) else 'motion')+'.csv'))
    episodes=df.groupby('episode')[cols].mean()
    print('Recorded future pose diagnostic. Positive gain means memory helped.')
    print('Episode means in pixels:',episodes.mean().round(3).to_dict())
    print('Episodes improved:',int((episodes.gain_px>0).sum()),'of',len(episodes),'Skipped:',len(skipped))
    print('Empty predictions (diagonal penalty):',df[['projection_empty','memory_empty']].sum().to_dict())
    print('Output:',out.resolve())

if __name__=='__main__': main()
