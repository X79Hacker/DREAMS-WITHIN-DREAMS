"""Flat-road evaluation with signed PWM and known command durations.
The full command path starts at a local origin and uses a fixed 3 mm marking plane.
Recorded poses support calibration on other episodes, diagnostics and scoring.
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
    d=csv_read(read,'data.csv')[['image','sim_time_s','gt_x_m','gt_y_m','gt_yaw_deg']].copy()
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
    if (d.sim_time_s.diff().dropna()<=0).any(): raise ValueError('Non-increasing time')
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

def odometry(times,left,right,forward,turn):
    dt=np.diff(times)
    speed=forward[0]*(left[:-1]+right[:-1])/2+forward[1]
    rate=turn[0]*(right[:-1]-left[:-1])+turn[1]
    angle=np.r_[0.,np.cumsum(rate*dt)]
    heading=(angle[:-1]+angle[1:])/2
    position=np.r_[0j,np.cumsum(speed*dt*np.exp(1j*heading))]
    return position,np.exp(1j*angle)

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
    plane=.003
    if depth.empty or abs(depth.world_y_m.median()-plane)>.0005: raise ValueError('Expected 3 mm road markings')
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
    body=[]
    for i,u in enumerate(p):
        u=u[u.imag>cy+1e-6]
        z=fy*h/(u.imag-cy)
        body.append(fwd+1j*left+z*(1-1j*(u.real-cx)/fx))
    def project(cloud,x,y,yaw0):
        camera=x+1j*y+(fwd+1j*left)*np.exp(1j*yaw0)
        local=(cloud-camera)/np.exp(1j*yaw0)
        local=local[local.real>1e-6]
        uv=cx-fx*local.imag/local.real+1j*(cy+fy*h/local.real)
        uv=uv[(local.real>1e-6)&(uv.real>=0)&(uv.real<1920)&(uv.imag>=0)&(uv.imag<1080)]
        return uv
    return p,body,project

def evaluate(label,d,p,body,project,forward,turn):
    estimated,direction=odometry(d.sim_time_s.to_numpy(),d.u_left.to_numpy(),
                                 d.u_right.to_numpy(),forward,turn)
    estimated_map=[x+r*b for x,r,b in zip(estimated,direction,body)]
    actual=d.gt_x_m.to_numpy()+1j*d.gt_y_m.to_numpy()
    heading=np.exp(1j*np.deg2rad(d.gt_yaw_deg.to_numpy()))
    actual_map=[x+r*b for x,r,b in zip(actual,heading,body)]
    trees=[cKDTree(np.c_[x.real,x.imag]) if len(x) else None for x in p]
    records=[]
    starts=range(0,len(d)-10,FORECAST_STRIDE)
    for index,i in enumerate(starts):
        if index%10==0:
            print(f'  Forecast start {index+1}/{len(starts)}',flush=True)
        if not len(body[i]): continue
        span=slice(max(0,i-10),i+1)
        memory=np.concatenate(estimated_map[span])
        reference=np.concatenate(actual_map[span])
        for step in range(1,11):
            j=i+step
            if trees[j] is None: continue
            def render(cloud,position,orientation):
                return project(cloud,position.real,position.imag,np.angle(orientation))
            single=render(estimated_map[i],estimated[j],direction[j])
            full=render(memory,estimated[j],direction[j])
            # Align relative command motion to the recorded start for the old baseline.
            alignment=heading[i]/direction[i]
            hybrid_pos=actual[i]+(estimated[j]-estimated[i])*alignment
            hybrid_dir=direction[j]*alignment
            hybrid=render(reference,hybrid_pos,hybrid_dir)
            oracle=render(reference,actual[j],heading[j])
            def error(points):
                return score(points,p[j],trees[j])
            records.append(dict(episode=label,start=i,step=step,
                persistence=error(p[i]),command_projection=error(single),
                recorded_past_memory=error(hybrid),full_command_memory=error(full),
                oracle_memory=error(oracle),pose_xy_error_m=abs(hybrid_pos-actual[j]),
                yaw_mae_deg=abs(np.angle(hybrid_dir/heading[j],deg=True)),
                empty_single=int(not len(single)),empty_full=int(not len(full))))
    if not records: raise ValueError('No forecasts for '+label)
    return pd.DataFrame(records)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path,nargs='?',default=Path(r'C:\world model1'))
    a=ap.parse_args()
    expected=['g1ye4j', 'v8bnw4', 'fg9qyj', 'ygzztk', 'rhxdqn', 'htphqn', 'qe5w4t', 'p7k8l1', '0cimnd', '1kva5q', 'kf8f07', 'ir02gp', '7fa5j6']
    held=['g1ye4j', 'rhxdqn', '0cimnd', '7fa5j6']
    episodes=[]
    for path in sorted(a.root.rglob('data.csv')):
        episodes.append((str(path.parent.relative_to(a.root)),lambda name,p=path.parent:(p/name).open('rb')))
    for path in sorted(a.root.rglob('*.zip')):
        try:
            z=zipfile.ZipFile(path)
            for item in z.namelist():
                if item=='data.csv' or item.endswith('/data.csv'):
                    prefix=item[:-8]
                    episodes.append((str(path.relative_to(a.root))+'/'+prefix,lambda name,z=z,prefix=prefix:z.open(prefix+name)))
        except Exception as exc: print('Archive error',path,exc)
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
    selected={}
    for name,read,data in loaded:
        for key in expected:
            if '_'+key in name:
                if key in selected: raise ValueError('Ambiguous episode '+key)
                selected[key]=(name,read,data)
    missing=set(expected)-set(selected)
    if missing: raise SystemExit('Missing original episodes: '+str(sorted(missing)))
    train=[selected[key][2] for key in expected if key not in held]
    forward,turn=fit_calibration(train)
    print('Calibration',forward,turn,flush=True)
    out=Path.cwd()/('full_memory_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Output',out.resolve(),flush=True)
    (out/'config.json').write_text(json.dumps(dict(episodes=expected,held=held,
        forward=forward.tolist(),turn=turn.tolist(),plane_m=.003,history=10,
        start_stride=FORECAST_STRIDE,point_stride=SAMPLE_STRIDE),indent=2))
    parts=[]
    for key in held:
        name,read,data=selected[key]
        print('Scoring',name,flush=True)
        pixels,body,project=load_geometry(read,data)
        part=evaluate(name,data,pixels,body,project,forward,turn)
        part['gain_px']=part.command_projection-part.full_command_memory
        part['past_pose_cost_px']=part.full_command_memory-part.recorded_past_memory
        part.to_csv(out/(key+'.csv'),index=False)
        parts.append(part)
    frame=pd.concat(parts,ignore_index=True)
    frame.to_csv(out/'frames.csv',index=False)
    metrics=['persistence','command_projection','recorded_past_memory','full_command_memory',
             'oracle_memory','gain_px','past_pose_cost_px','pose_xy_error_m','yaw_mae_deg']
    ep=frame.groupby('episode')[metrics].mean()
    steps=frame.groupby('step')[metrics].mean()
    ep.to_csv(out/'episode.csv')
    steps.to_csv(out/'step.csv')
    summary=pd.DataFrame({'forecast_mean':frame[metrics].mean(),'episode_mean':ep.mean(),
                          'step_10':steps.loc[10]})
    summary.to_csv(out/'summary.csv')
    print(summary.round(4).to_string())
    print('Forecasts',len(frame),'Episodes improved',int((ep.gain_px>0).sum()),'of',len(ep))
    print('Empty predictions',frame[['empty_single','empty_full']].sum().to_dict())
    print('Output',out.resolve())

if __name__=='__main__': main()
