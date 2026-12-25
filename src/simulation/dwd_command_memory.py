"""Held-out motor-command odometry and flat-road memory projection audit.

Learns only two differential-drive calibration scales from training episodes.
For each held-out forecast, initializes pose from its observed start frame,
integrates logged motor commands, and projects current geometry plus ten-frame
spatial memory. Past map points use poses observed before forecast start.
"""
from pathlib import Path
import argparse, zipfile, json
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

SAMPLE_STRIDE = 4
FORECAST_STRIDE = 4

def csv_read(read,name):
    with read(name) as f:
        return pd.read_csv(f,encoding='utf-8-sig')

def episode_data(read,label):
    d=csv_read(read,'data.csv')
    c=csv_read(read,'commands.csv')
    if not {'sim_time_s','pwm_left','pwm_right'}<=set(c): raise ValueError('command fields missing')
    c=c.sort_values('sim_time_s').drop_duplicates('sim_time_s')
    d=d.dropna(subset=['image']).sort_values('sim_time_s').reset_index(drop=True)
    c=c.rename(columns={'sim_time_s':'command_time_s','pwm_left':'cmd_left','pwm_right':'cmd_right'})
    d=pd.merge_asof(d,c[['command_time_s','cmd_left','cmd_right']],left_on='sim_time_s',right_on='command_time_s',direction='backward')
    cols=['sim_time_s','gt_x_m','gt_y_m','gt_yaw_deg','cmd_left','cmd_right']
    d=d.dropna(subset=cols).reset_index(drop=True)
    if len(d)<20: raise ValueError('too few aligned frames')
    # Normalize signed PWM commands. Reverse commands must retain their sign.
    d['u_left']=d.cmd_left.astype(float)/255
    d['u_right']=d.cmd_right.astype(float)/255
    d['dt']=d.sim_time_s.diff().fillna(0)
    d['episode']=label
    return d

def fit_calibration(train):
    # Fit forward speed from wheel-command average and yaw rate from difference.
    x=[]; yv=[]; yw=[]
    for d in train:
        t=d.sim_time_s.to_numpy(); n=int(.7*len(d))
        dt=np.diff(t[:n])
        yaw=np.unwrap(np.deg2rad(d.gt_yaw_deg.to_numpy()[:n]))
        v=np.hypot(np.diff(d.gt_x_m.to_numpy()[:n]),np.diff(d.gt_y_m.to_numpy()[:n]))/np.maximum(dt,1e-6)
        # Signed travel from heading and displacement.
        dx=np.diff(d.gt_x_m.to_numpy()[:n]); dy=np.diff(d.gt_y_m.to_numpy()[:n])
        mid=(yaw[:-1]+yaw[1:])/2
        signed=(dx*np.cos(mid)+dy*np.sin(mid))/np.maximum(dt,1e-6)
        l=d.u_left.to_numpy()[:n-1]; r=d.u_right.to_numpy()[:n-1]
        x.extend(np.column_stack([(l+r)/2,np.ones(len(l))]))
        yv.extend(signed)
        yw.extend(np.column_stack([r-l,np.ones(len(l))]))
    x=np.asarray(x); yv=np.asarray(yv); yw=np.asarray(yw)
    forward=np.linalg.lstsq(x,np.asarray(yv),rcond=None)[0]
    # Yaw rate is fitted independently from angular displacement.
    omega=[]
    for d in train:
        n=int(.7*len(d)); dt=np.diff(d.sim_time_s.to_numpy()[:n])
        yaw=np.unwrap(np.deg2rad(d.gt_yaw_deg.to_numpy()[:n]))
        omega.extend(np.diff(yaw)/np.maximum(dt,1e-6))
    turn=np.linalg.lstsq(yw,np.asarray(omega),rcond=None)[0]
    return forward,turn

def predict_pose(d,start,end,forward,turn):
    t=d.sim_time_s.to_numpy(); x=float(d.gt_x_m.iloc[start]); y=float(d.gt_y_m.iloc[start])
    yaw=float(np.deg2rad(d.gt_yaw_deg.iloc[start]))
    for k in range(start+1,end+1):
        dt=t[k]-t[k-1]
        u=.5*(d.u_left.iloc[k-1]+d.u_right.iloc[k-1])
        du=d.u_right.iloc[k-1]-d.u_left.iloc[k-1]
        v=forward[0]*u+forward[1]; w=turn[0]*du+turn[1]
        mid=yaw+w*dt/2
        x+=v*np.cos(mid)*dt; y+=v*np.sin(mid)*dt; yaw+=w*dt
    return x,y,yaw

def score(a,b,target_tree=None):
    if not len(a): return np.hypot(1920,1080)
    xy=np.c_[a.real,a.imag]; uv=np.c_[b.real,b.imag]
    tree=target_tree if target_tree is not None else cKDTree(uv)
    return float(np.sqrt((np.mean(tree.query(xy)[0]**2)+np.mean(cKDTree(xy).query(uv)[0]**2))/2))

def load_geometry(read,d):
    cam=json.loads(read('depth/frames/'+Path(d.image.iloc[0]).name+'.json').read())['camera']
    if cam['width']!=1920 or cam['height']!=1080 or any(cam['D']) or any(cam['mount_yaw_pitch_roll_deg']):
        raise ValueError('Requires level, undistorted 1920x1080 camera')
    fx,fy,cx,cy=[cam[k] for k in ('fx','fy','cx','cy')]
    fwd,left,height=cam['mount_body_xyz_m']
    depth=csv_read(read,'depth/image-samples.csv')
    plane=float(depth.world_y_m.median())
    if np.ptp(depth.world_y_m.to_numpy())>.001: raise ValueError('Nonplanar depth')
    h=height-plane
    yaw=np.unwrap(np.deg2rad(d.gt_yaw_deg.to_numpy()))
    rot=np.exp(1j*yaw)
    pos=d.gt_x_m.to_numpy()+1j*d.gt_y_m.to_numpy()+(fwd+1j*left)*rot
    ids=pd.Index(d.image).get_indexer(depth.image)
    if min(ids)<0: raise ValueError('Depth frame mismatch')
    local=(depth.world_x_m.to_numpy()-1j*depth.world_z_m.to_numpy()-pos[ids])/rot[ids]
    uv=cx-fx*local.imag/local.real+1j*(cy+fy*h/local.real)
    err=np.abs(uv-(depth.image_x_continuous_px.to_numpy()+1j*depth.image_y_continuous_px.to_numpy()))
    if np.percentile(err,95)>1: raise ValueError('Camera/depth reprojection check failed')
    ft=csv_read(read,'visometra/fourier.csv')
    curves={}
    for (image,region,path),g in ft.groupby(['image','region_id','path_id'],dropna=False):
        spec=np.zeros(256,complex); k=g.frequency.to_numpy().astype(int)
        spec[k]=g.real.to_numpy()+1j*g.imaginary.to_numpy()
        curves.setdefault(image,[]).append(np.fft.ifft(spec)*256)
    p=[np.concatenate(curves[x])[::SAMPLE_STRIDE] if x in curves else np.empty(0,complex) for x in d.image]
    world=[]
    for i,u in enumerate(p):
        u=u[u.imag>cy+1e-6]
        z=fy*h/(u.imag-cy)
        world.append(pos[i]+rot[i]*z*(1-1j*(u.real-cx)/fx))
    def project(cloud,x,y,yaw0):
        camera=x+1j*y+(fwd+1j*left)*np.exp(1j*yaw0)
        local=(cloud-camera)/np.exp(1j*yaw0)
        uv=cx-fx*local.imag/local.real+1j*(cy+fy*h/local.real)
        uv=uv[(local.real>1e-6)&(uv.real>=0)&(uv.real<1920)&(uv.imag>=0)&(uv.imag<1080)]
        return uv
    return p,world,project

def evaluate(label,d,p,world,project,forward,turn,split):
    out=[]
    trees=[cKDTree(np.c_[x.real,x.imag]) if len(x) else None for x in p]
    starts=range(0,len(d)-10,FORECAST_STRIDE)
    for i in starts:
        if split[i]!='test' or not len(world[i]): continue
        history=np.concatenate(world[max(0,i-10):i+1])
        for step in range(1,11):
            j=i+step
            if not len(p[j]): continue
            predpose=predict_pose(d,i,j,forward,turn)
            gtpose=(float(d.gt_x_m.iloc[j]),float(d.gt_y_m.iloc[j]),float(np.deg2rad(d.gt_yaw_deg.iloc[j])))
            out.append(dict(episode=label,start=i,step=step,pose_xy_error_m=np.hypot(predpose[0]-gtpose[0],predpose[1]-gtpose[1]),
                yaw_error_deg=np.rad2deg(np.arctan2(np.sin(predpose[2]-gtpose[2]),np.cos(predpose[2]-gtpose[2]))),
                persistence=score(p[i],p[j],trees[j]),
                oracle_projection=score(project(world[i],*gtpose),p[j],trees[j]),
                command_projection=score(project(world[i],*predpose),p[j],trees[j]),
                oracle_memory=score(project(history,*gtpose),p[j],trees[j]),
                command_memory=score(project(history,*predpose),p[j],trees[j])))
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path,nargs='?',default=Path(r'C:\world model1'))
    a=ap.parse_args()
    episodes=[]
    for path in sorted(a.root.rglob('data.csv')):
        episodes.append((str(path.parent.relative_to(a.root)),lambda name,p=path.parent:(p/name).open('rb')))
    for path in sorted(a.root.rglob('*.zip')):
        try:
            z=zipfile.ZipFile(path)
            for item in z.namelist():
                if item.endswith('data.csv'):
                    prefix=item[:-8]
                    episodes.append((str(path.relative_to(a.root))+'/'+prefix,lambda name,z=z,prefix=prefix:z.open(prefix+name)))
        except Exception: pass
    loaded=[]
    seen=set()
    for name,read in episodes:
        try:
            data=episode_data(read,name)
            signature=tuple(data[['image','sim_time_s','gt_x_m','gt_y_m','gt_yaw_deg']].astype(str).to_numpy().ravel())
            if signature in seen:
                print('Skip duplicate',name)
                continue
            seen.add(signature)
            loaded.append((name,read,data))
        except Exception as e: print('Skip',name,e)
    if len(loaded)<3: raise SystemExit('Need at least three usable episodes')
    # Hold out episodes deterministically, training only on different episodes.
    hold={i for i in range(len(loaded)) if i%4==0}
    train=[d for i,(_,_,d) in enumerate(loaded) if i not in hold]
    forward,turn=fit_calibration(train)
    print('Train episodes',len(train),'held-out',len(hold),'speed calibration',forward,'turn calibration',turn)
    print(f'Using every {FORECAST_STRIDE}th start and every {SAMPLE_STRIDE}th Fourier point.',flush=True)
    rows=[]
    for i,(name,read,d) in enumerate(loaded):
        if i not in hold: continue
        try:
            p,w,project=load_geometry(read,d)
            rows.extend(evaluate(name,d,p,w,project,forward,turn,np.full(len(d),'test',dtype=object)))
        except Exception as e: print('Skip geometry',name,e)
    if not rows: raise SystemExit('No held-out forecasts')
    out=Path.cwd()/('command_memory_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir()
    frame=pd.DataFrame(rows); frame.to_csv(out/'frames.csv',index=False)
    frame.groupby('step').mean(numeric_only=True).to_csv(out/'step.csv')
    ep=frame.groupby('episode').mean(numeric_only=True);ep.to_csv(out/'episode.csv')
    print('Held-out means\n',frame.mean(numeric_only=True).round(3).to_dict())
    print('Episodes with command projection below persistence',int((ep.command_projection<ep.persistence).sum()),'of',len(ep))
    print('Output',out.resolve())

if __name__=='__main__': main()
