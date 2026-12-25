import argparse,csv,json,math,subprocess,sys
from pathlib import Path
import cv2,numpy as np

def project(p,H):
 p=np.asarray(p,dtype=float).reshape(-1,2); a=np.c_[p,np.ones(len(p))]@H.T
 return np.divide(a[:,:2],a[:,2,None],out=np.full((len(p),2),np.nan),where=np.abs(a[:,2,None])>1e-10)
def transform(p,center,yaw):
 # local right, forward; world yaw measured CCW from +X
 c,s=np.cos(yaw),np.sin(yaw)
 return np.asarray(p)@np.array([[s,-c],[c,s]])+center

def center(c):
 a=np.cross([*c[0],1],[*c[2],1]); b=np.cross([*c[1],1],[*c[3],1]); z=np.cross(a,b); return z[:2]/z[2]

def detector():
 p=cv2.aruco.DetectorParameters();p.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
 return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),p)
def pose(img,H,cfg,det):
 corners,ids,_=det.detectMarkers(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY))
 if ids is None:return None
 m={int(i):c.reshape(4,2) for i,c in zip(ids.ravel(),corners)}
 if 0 not in m:return None
 h,w=img.shape[:2]; nadir=project([[(w-1)/2,(h-1)/2]],H)[0]
 g=project(m[0],H); r=nadir+(1-cfg['marker_height']/cfg['camera_height'])*(g-nadir)
 d=r[:2].mean(0)-r[2:].mean(0); yaw=np.arctan2(d[1],d[0])+np.deg2rad(cfg['marker_heading_offset_deg'])
 pos=transform([cfg['marker_to_robot_right_forward']],center(r),yaw)[0]
 err=float(np.mean(abs(np.linalg.norm(r-np.roll(r,1,axis=0),axis=1)-cfg['marker_size'])))
 drift={str(i):float(np.linalg.norm(project([center(m[i])],H)[0]-v)) for i,v in ((int(k),v) for k,v in cfg['ground_markers'].items()) if i in m}
 return pos,yaw,err,drift

def runs(p,valid):
 # split cyclic contour at rejected points; never bridge missing segments
 if valid.all():return [np.vstack([p,p[:1]])]
 if not valid.any():return []
 k=np.flatnonzero(~valid)[0];p=np.roll(p,-k,axis=0);valid=np.roll(valid,-k)
 ix=np.flatnonzero(np.diff(np.r_[False,valid,False]));return [p[a:b] for a,b in zip(ix[::2],ix[1::2]) if b-a>=2]
def resample(p,step):
 d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]; keep=np.r_[True,np.diff(d)>1e-9];p=p[keep];d=d[keep]
 if d[-1]<step:return p
 t=np.r_[np.arange(0,d[-1],step),d[-1]];return np.column_stack([np.interp(t,d,p[:,i]) for i in range(2)])
def curves(img,H,cfg):
 hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV);mask=cv2.inRange(hsv,np.array([15,65,65]),np.array([40,255,255]));kernel=np.ones((5,5),np.uint8)
 mask=cv2.morphologyEx(cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel),cv2.MORPH_CLOSE,kernel)
 contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);out=[];h,w=mask.shape; xmin,xmax,ymin,ymax=cfg['front_roi']
 for c in contours:
  if cv2.contourArea(c)<300:continue
  p=c.reshape(-1,2);g=project(p,H);x,y=g.T;u,v=p.T
  valid=np.isfinite(g).all(1)&(x>=xmin)&(x<=xmax)&(y>=ymin)&(y<=ymax)&(u>3)&(u<w-4)&(v>3)&(v<h-4)
  for r in runs(g,valid):
   # break unusually large metric jumps
   for s in np.split(r,np.flatnonzero(np.linalg.norm(np.diff(r,axis=0),axis=1)>.025)+1):
    if len(s)>=2:out.append(resample(s,cfg['sample_spacing_m']))
 return out,mask

def readrows(p):
 with open(p,newline='') as f:return list(csv.DictReader(f))
def loadimg(folder,row,size):
 p=(folder/row['file']).resolve()
 if folder.resolve() not in p.parents:raise ValueError('Unsafe frame path')
 img=cv2.imread(str(p));
 if img is None or tuple(img.shape[1::-1])!=tuple(size):raise ValueError('Missing or wrong resolution: '+str(p))
 return img

def main():
 a=argparse.ArgumentParser();a.add_argument('--phone',type=Path,required=True);a.add_argument('--pi',type=Path,required=True);a.add_argument('--calibration',type=Path,required=True);a.add_argument('--config',type=Path,default=Path(__file__).with_name('config.json'));a.add_argument('--out',type=Path,required=True);a.add_argument('--anchors',type=Path);a.add_argument('--allow-preliminary',action='store_true');args=a.parse_args();cfg=json.loads(args.config.read_text())
 if not args.allow_preliminary:raise SystemExit('Calibration and exposure accuracy not independently certified; use --allow-preliminary for exploratory export.')
 for root in (args.phone,args.pi,args.calibration):
  if args.out.resolve()==root.resolve() or root.resolve() in args.out.resolve().parents:raise ValueError('Output must be outside input folders')
 args.out.mkdir(parents=True,exist_ok=False)
 (args.out/'config.json').write_text(json.dumps(cfg,indent=2)); front=np.load(args.calibration/'front_ground_calibration.npz');over=np.load(args.calibration/'overhead_ground_calibration.npz')
 pairs=args.out/'pairs.csv';cmd=[sys.executable,str(Path(__file__).with_name('synchronize.py')),str(args.phone/'frames.csv'),str(args.phone/'clock_sync.csv'),str(args.pi/'frames.csv'),str(pairs),'--max-ms',str(cfg['max_pair_ms'])]
 if args.anchors:cmd+=['--anchors',str(args.anchors)]
 subprocess.run(cmd,check=True);ph={r['frame']:r for r in readrows(args.phone/'frames.csv')};pi={r['frame']:r for r in readrows(args.pi/'frames.csv')};det=detector();cache={};last=None;prev=None;count=0;rejected=0
 with (args.out/'observations.jsonl').open('x') as f:
  for pair in readrows(pairs):
   pf=int(pair['pi_frame'])
   hf=int(pair['phone_frame'])
   pi_excluded=[(0,55),(247,417),(635,778)]
   phone_excluded=[(0,61),(150,241),(340,421)]
   if any(a<=pf<=b for a,b in pi_excluded) or any(a<=hf<=b for a,b in phone_excluded):
    prev=None
    continue
   if pair['within_pairing_threshold']!='True':continue
   pr=pi[pair['pi_frame']];ts=int(pr['timestamp_ns'])
   if last is not None and ts-last<1e9/cfg['sample_hz']:continue
   last=ts;pid=pair['phone_frame']
   if pid not in cache:cache[pid]=pose(loadimg(args.phone,ph[pid],over['image_size']),over['H'],cfg,det)
   result=cache[pid]
   if result is None:print("REJECT",pid,"Robot marker missing");rejected+=1;continue
   pos,yaw,err,drift=result;print("POSE",pid,"position",pos,"marker_error_mm",round(err*1000,2),"ground_markers",len(drift),"ground_drift_mm",{k:round(v*1000,2) for k,v in drift.items()})
   if not np.isfinite(pos).all() or not np.isfinite(yaw) or err>.015 or len(drift)<3 or max(drift.values())>.015:rejected+=1;continue
   local,_=curves(loadimg(args.pi,pr,front['image_size']),front['H'],cfg)
   cam=transform([cfg['robot_to_camera_right_forward']],pos,yaw)[0];world=[transform(p,cam,yaw+np.deg2rad(cfg['camera_yaw_offset_deg'])) for p in local]
   vel=None;omega=None
   if prev is not None:
    dt=(ts-prev[0])/1e9
    if 0<dt<=max(.5,2/cfg['sample_hz']):
     vel=((pos-prev[1])/dt).tolist();omega=float(np.arctan2(np.sin(yaw-prev[2]),np.cos(yaw-prev[2]))/dt)
   prev=(ts,pos,yaw)
   f.write(json.dumps(dict(frame=int(pr['frame']),phone_frame=int(pid),timestamp_ns=ts,position_m=pos.tolist(),yaw_rad=float(yaw),velocity_world_m_s=vel,yaw_rate_rad_s=omega,pair_difference_ms=float(pair['difference_ms']),marker_side_error_m=err,ground_marker_drift_m=drift,curves_local_m=[p.tolist() for p in local],curves_world_m=[p.tolist() for p in world]),allow_nan=False)+'\n');count+=1
 (args.out/'report.json').write_text(json.dumps(dict(status='preliminary',frames=count,rejected_pose=rejected,extrinsics_measured=cfg['extrinsics_measured'],warning='Nearest-frame pose, approximate nadir, extrapolated front homography, no exposure accuracy certification; velocity is unsmoothed finite difference.'),indent=2));print('Exported',count,'observations; rejected poses',rejected)
if __name__=='__main__':main()


