"""Read-only export geometry audit. Explicitly supply a train/dev episode or ZIP, never test data."""
import argparse,json,zipfile,hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

def audit(path):
    z=zipfile.ZipFile(path) if path.is_file() else None
    def read(n):
        if z:
            matches=[k for k in z.namelist() if k.lstrip('./')==n or k.endswith('/'+n)]
            if len(matches)!=1: raise ValueError(f'{n}: {len(matches)} matches')
            return z.open(matches[0])
        return (path/n).open('rb')
    with read('world_model/index.json') as f: records=json.load(f)['records']
    with read('depth/image-samples.csv') as f: s=pd.read_csv(f,low_memory=False)
    with read('image_frames.csv') as f: frames=pd.read_csv(f,low_memory=False)
    with read('ground_truth.csv') as f: gt=pd.read_csv(f,low_memory=False)
    assert not frames.image.duplicated().any() and not gt.frame_id.duplicated().any()
    fr=frames.set_index('image'); truth=gt.set_index('frame_id'); rows=[]
    def stats(row,name,x):
        x=np.asarray(x,float); x=x[np.isfinite(x)];row[name+'_n']=len(x)
        for k,v in [('mean',np.mean),('p95',lambda a:np.percentile(a,95)),('max',np.max)]:row[name+'_'+k]=float(v(x)) if len(x) else np.nan
    for r in records:
        im=r['image']; q=s[s.image==im]; row={'image':im,'samples':len(q),'status':r.get('status')}
        if im not in fr.index or r['frame_id'] not in truth.index: row['missing_join']=1;rows.append(row);continue
        f=fr.loc[im];g=truth.loc[r['frame_id']];pose=r['pose'];row['pose_error_cm']=100*np.hypot(pose['x_m']-g.gt_x_m,pose['y_m']-g.gt_y_m);row['yaw_error_deg']=abs((np.degrees(pose['yaw_rad'])-g.gt_yaw_deg+180)%360-180);row['rgb_time_error_ms']=1000*abs(r['capture_sim_s']-f.image_capture_sim_s)
        if not len(q):rows.append(row);continue
        row['frame_id_mismatch']=int((q.capture_id!=r['frame_id']).sum());row['source_frame_mismatch']=int((q.patch_source_frame_index!=r['source_frame_index']).sum());row['unaligned_samples']=int((q.rgb_pixel_aligned!=1).sum());stats(row,'depth_time_ms',1000*abs(q.patch_capture_sim_s-r['capture_sim_s']))
        M=np.array(r['camera_world_matrix']).reshape(4,4,order='F');P=np.array(r['camera_projection_matrix']).reshape(4,4,order='F');R=M[:3,:3];row['rotation_orthogonality']=np.linalg.norm(R.T@R-np.eye(3));row['rotation_det']=np.linalg.det(R)
        W,H=r['image_width'],r['image_height'];u=q.u.to_numpy();v=q.v.to_numpy();d=q.z_depth_m.to_numpy();rad=q.range_m.to_numpy();world=q[['world_x_m','world_y_m','world_z_m']].to_numpy();world=np.c_[world,np.ones(len(q))];cam=world@np.linalg.inv(M).T;clip=cam@P.T;ndc=clip[:,:2]/clip[:,3,None];pix=np.c_[(ndc[:,0]+1)*W/2,(1-ndc[:,1])*H/2];expected=np.c_[u*W,v*H];stats(row,'reprojection_px',np.linalg.norm(pix-expected,axis=1));stats(row,'axial_error_cm',100*abs(-cam[:,2]-d));stats(row,'range_error_cm',100*abs(np.linalg.norm(cam[:,:3],axis=1)-rad));stats(row,'pixel_export_error_px',np.linalg.norm(expected-q[['image_x_continuous_px','image_y_continuous_px']].to_numpy(),axis=1));row['invalid_depth']=int((~np.isfinite(d)|(d<=0)).sum());row['dimension_mismatch']=int(((q.source_width_px!=W)|(q.source_height_px!=H)).sum())
        ray=np.c_[2*u-1,1-2*v,np.zeros(len(q)),np.ones(len(q))]@np.linalg.inv(P).T;ray=ray[:,:3]/ray[:,3,None];ray=ray/(-ray[:,2,None]);
        for name,xyz in [('axial',ray*d[:,None]),('radial',ray/np.linalg.norm(ray,axis=1)[:,None]*rad[:,None]),('wrong_radial_as_axial',ray*rad[:,None])]:
            pred=np.c_[xyz,np.ones(len(q))]@M.T;stats(row,name+'_world_cm',100*np.linalg.norm(pred[:,:3]-world[:,:3],axis=1))
        rows.append(row)
    if z:z.close()
    return pd.DataFrame(rows),s.surface.value_counts().to_dict()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--episode',type=Path,required=True);p.add_argument('--out',type=Path,default=Path.cwd());a=p.parse_args();df,surfaces=audit(a.episode);out=a.out/('v74a_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True);df.to_csv(out/'frames.csv',index=False);summary={k:float(df[k].max()) for k in df.select_dtypes('number') if df[k].notna().any()};(out/'summary.json').write_text(json.dumps({'frames':len(df),'sample_count':int(df.samples.sum()),'surface_counts':surfaces,'max_across_frames':summary},indent=2));print((out/'summary.json').read_text());print('Saved',out)
if __name__=='__main__':main()
