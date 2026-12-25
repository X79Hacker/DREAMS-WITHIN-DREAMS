"""V46E: CPU audit of V46D geometric feature support. No training."""
from pathlib import Path
from datetime import datetime
from functools import lru_cache
from types import SimpleNamespace
import argparse,json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
def config(path):
    return json.loads((path/'config.json').read_text())

def lift(p,c,limit):
    w,h,fx,fy,cx,cy,f,l,m,plane=c
    x,y=p[p[:,1]>cy].T
    z=fy*(m-plane)/(y-cy)
    ok=(z>.05)&(z<=limit)
    return complex(f,l)+z[ok]*(1-1j*(x[ok]-cx)/fx)

STATIONS=(.45,.85,1.5,2.5,4.,6.)
# per side log arc, directed tangent, signed curvature, then log width/area/perimeter
D=9
G=len(STATIONS)*D

def image_xy(z,c):
    w,h,fx,fy,cx,cy,f,l,height,ground=c
    q=z-complex(f,l)
    if np.any(q.real<=.05): return None
    p=np.c_[cx-fx*q.imag/q.real,cy+fy*(height-ground)/q.real]
    return p if np.all((p>=0)&(p<[w,h])) else None

def measure(sides):
    g=np.full(D,np.nan)
    for k,p in enumerate(sides):
        if p is None: continue
        arc=np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
        a,b=p[2]-p[0],p[-1]-p[2]
        if arc<3 or min(np.linalg.norm(a),np.linalg.norm(b))<1: continue
        turn=np.arctan2(a[0]*b[1]-a[1]*b[0],a@b)
        g[3*k:3*k+3]=[np.log(arc),np.arctan2(*(a+b)[::-1]),2*turn/arc]
    if np.isfinite(g[:6]).all():
        a,b=sides
        # Require ordered, noncrossing boundaries at the same depths.
        if np.all(a[:,0]>b[:,0]+2) and np.all(np.diff(a[:,1])<0) and np.all(np.diff(b[:,1])<0):
            ring=np.vstack([a,b[::-1],a[:1]])
            area=.5*abs(np.sum(ring[:-1,0]*ring[1:,1]-ring[:-1,1]*ring[1:,0]))
            per=np.linalg.norm(np.diff(ring,axis=0),axis=1).sum()
            if area>4: g[6:]=np.log([np.linalg.norm(a[2]-b[2]),area,per])
    return g

def geometry(hist,indices,times,body,heading,c):
    # World correspondence is approximate. Require support for all five
    # stations of a side in each historical cloud before measuring a change.
    anchor=indices[-1]
    z=hist[-1]
    trees=[cKDTree(np.c_[q.real,q.imag]) for q in hist[:-1]]
    features=[]
    for depth in STATIONS:
        sides=[]
        for sign in (-1,1):
            q=z[z.imag*sign>0]
            pts=[]
            for d in np.linspace(depth,depth+max(.32,.2*depth),5):
                yy=q.imag[abs(q.real-d)<max(.025,.012*d)]
                if not len(yy) or np.ptp(yy)>.32: break
                pts.append(complex(d,np.median(yy)))
            sides.append(np.asarray(pts) if len(pts)==5 and np.max(abs(np.diff(pts)))<.45 else None)
        now=measure([image_xy(q,c) if q is not None else None for q in sides])
        numer=np.zeros(D); denom=np.zeros(D)
        for f,tree in zip(indices[:-1],trees):
            dt=times[anchor]-times[f]
            if dt<=.001: continue
            old=[]
            for q in sides:
                if q is None or tree.query(np.c_[q.real,q.imag])[0].max()>.08:
                    old.append(None)
                else:
                    past=(body[anchor]-body[f]+q*np.exp(1j*heading[anchor]))*np.exp(-1j*heading[f])
                    old.append(image_xy(past,c))
            diff=now-measure(old)
            diff[[1,4]]=np.angle(np.exp(1j*diff[[1,4]]))
            ok=np.isfinite(diff)
            numer[ok]+=dt*diff[ok]
            denom[ok]+=dt*dt
        # Through-anchor least squares slope over valid past observations.
        slope=numer/np.maximum(denom,1e-9)
        static=(now-[4,0,0,4,0,0,6,9,6])/[2,3,.03,2,3,.03,2,3,2]
        dynamic=slope/[2,2,.05,2,2,.05,2,4,2]
        features.append([np.nan_to_num(static),dynamic,np.isfinite(now),denom>0])
    return np.asarray(features,np.float32).transpose(1,0,2).reshape(-1).clip(-5,5)


def trace(hist,ids,times,body,heading,c):
    z=hist[-1]
    a=ids[-1]
    truth=geometry(hist,ids,times,body,heading,c).reshape(4,len(STATIONS),D)[2:,:,[0,3,6]]
    trees=[cKDTree(np.c_[q.real,q.imag]) for q in hist[:-1]]
    for j,depth in enumerate(STATIONS):
        sides=[]; reasons=[]
        for sign in (-1,1):
            q=z[z.imag*sign>0]
            pts=[]
            why='valid'
            for d in np.linspace(depth,depth+max(.32,.2*depth),5):
                yy=q.imag[abs(q.real-d)<max(.025,.012*d)]
                if not len(yy):
                    why='no_side_points' if not len(q) else 'missing_depth_sample'
                    break
                if np.ptp(yy)>.32:
                    why='lateral_spread_over_32cm'
                    break
                pts.append(complex(d,np.median(yy)))
            if why=='valid' and np.max(abs(np.diff(pts)))>=.45: why='jump_at_least_45cm'
            sides.append(np.asarray(pts) if why=='valid' else None)
            reasons.append(why)
        proj=[None if q is None else image_xy(q,c) for q in sides]
        good=np.isfinite(measure(proj)[[0,3,6]])
        for k in range(2):
            if not good[k] and reasons[k]=='valid':
                reasons[k]='outside_camera' if proj[k] is None else 'too_short_in_pixels'
        reasons.append('valid' if good[2] else ('neither_side_valid' if not any(good[:2]) else
                       'only_one_side_valid' if not all(good[:2]) else 'strip_order_width_or_area'))
        counts=np.zeros((3,4),int)
        for f,tree in zip(ids[:-1],trees):
            if times[a]-times[f]<=.001: continue
            old=[]; supported=[]
            for q in sides:
                ok=q is not None and tree.query(np.c_[q.real,q.imag])[0].max()<=.08
                supported.append(ok)
                old.append(image_xy((body[a]-body[f]+q*np.exp(1j*heading[a]))*np.exp(-1j*heading[f]),c) if ok else None)
            visible=[q is not None for q in old]
            counts[:,0]+=1
            counts[:,1]+=supported+[all(supported)]
            counts[:,2]+=visible+[all(visible)]
            counts[:,3]+=np.isfinite(measure(old)[[0,3,6]])
        for k,label in enumerate(['right','left','strip']):
            stage=int((counts[k]>0).sum())
            dyn='static_failed' if not good[k] else ['time','no_8cm_match','outside_past_camera','past_measure_failed','valid'][stage]
            if tuple(truth[:,j,k])!=(reasons[k]=='valid',dyn=='valid'):
                raise ValueError('V46D flag mismatch')
            yield dict(depth_m=depth,slot=label,static=reasons[k],dynamic=dyn,matched_frames=int(counts[k,3]) if good[k] else 0)

def report(rows,run,out):
    df=pd.DataFrame(rows)
    if df.empty: raise ValueError('No matching observations')
    df.to_csv(out/'slots.csv',index=False)
    df['kind']=np.where(df.slot=='strip','strip','side')
    results=[]
    for name in ['static','dynamic']:
        for kind in ['side','strip']:
            a=df[df.kind==kind]
            if name=='dynamic':
                a=a[a.static=='valid']
            v=a.groupby(name).weight.sum().sort_values(ascending=False)
            print(name,kind,'(dynamic conditional on valid static)',(100*v/max(1,v.sum())).round(2).to_dict())
        r=df.assign(valid=df.weight*(df[name]=='valid')).groupby(['depth_m','kind'])[['valid','weight']].sum()
        q=(r.valid/r.weight).unstack().add_suffix('_fraction').reset_index()
        results.append(q.assign(feature=name))
    table=pd.concat(results,ignore_index=True)
    table.to_csv(out/'support.csv',index=False)
    print(table.round(4).to_string(index=False))
    keys=['feature','depth_m']
    old=pd.read_csv(run/'eval_support.csv').set_index(keys).sort_index()
    new=table.set_index(keys).sort_index()
    if not old.index.equals(new.index): raise ValueError('Different depth stations')
    drift=np.abs(old[new.columns].to_numpy()-new.to_numpy()).max()
    print('Max V46D support drift',drift,flush=True)
    if not drift<1e-5: raise ValueError('Support mismatch. Check run and dataset.')
    df.groupby(['kind','depth_m','static','dynamic']).weight.sum().to_csv(out/'reasons.csv')
    print('Saved',out.resolve())

def episode(row,read,meta,source,args,rows,windows):
    d=audit.session(row.episode,read,row.telemetry_sha256)
    clean_yaw=np.deg2rad(d.gt_yaw_deg.to_numpy(float))

    if args.external and row.split!='train':
        past=args.external_past[row.telemetry_sha256]
    else:
        with np.load(source/row.telemetry_sha256/'data.npz',allow_pickle=False) as a:
            if not bool(a['enabled']): raise ValueError('Disabled geometry '+row.episode)
            past=a['past']
    c=warp.camera(read)
    if tuple(c[:2])!=(1920,1080) or c[-2]<=c[-1]: raise ValueError('Invalid HD camera')
    times=d.sim_time_s.to_numpy(float)
    names=d.image.astype(str).tolist()
    curves=audit.curves_for(read,set(names))
    pos,theta=warp.v16.v11.estimated_trajectory(d,meta['calibration_forward'],meta['calibration_turn'])
    yaw=np.deg2rad(d.gt_yaw_deg.to_numpy(float))
    truth=d.gt_x_m.to_numpy(float)+1j*d.gt_y_m.to_numpy(float)
    if args.history=='sim':
        body=d.gt_x_m.to_numpy(float)+1j*d.gt_y_m.to_numpy(float)
        heading=yaw
    else:
        body,heading=pos,theta
    if not all(np.isfinite(x).all() for x in [times,body,heading,pos,theta,yaw]) or np.any(np.diff(times)<0):
        raise ValueError('Bad telemetry '+row.episode)
    @lru_cache(maxsize=100)
    def points(j):
        return audit.points(np.asarray(audit.draw(curves.get(names[j],[]),1920))>0)

    for i,g in windows.groupby('window'):
        ids=past[int(i)][-5:]
        a=int(ids[-1])
        if len(ids)!=5 or not (g.anchor==a).all() or np.any(ids>a): raise ValueError('Anchor mismatch')
        hist=[]
        for f in past[i][-5:]:
            if f>a: raise ValueError("Future observation in input")
            rel=(body[f]-body[a]+np.exp(1j*heading[f])*lift(points(f),c,12))*np.exp(-1j*heading[a])
            hist.append(rel)
        if len(hist)!=5: raise ValueError('Expected five past indices')

        for rec in trace(hist,ids,times,body,heading,c):
            rows.append(dict(episode=row.episode,window=i,anchor=a,weight=len(g),**rec))

def run_one(run,external):
    global audit,warp
    args=SimpleNamespace(**config(run))
    args.external=external
    args.v19c_run=Path(args.v19c_run)
    import dwd_v19a as audit
    import dwd_v17_future_warp as warp
    v17=Path(config(args.v19c_run)['source_run'])
    c=config(Path(config(v17)['v16_run']))
    raw=(Path(c['v14'])/'run_metadata.json').read_bytes()
    meta=json.loads(raw)
    ctrl=(Path(c['v15_run'])/'control.pt').read_bytes()
    if warp.digest(ctrl)!=c['control_sha256']: raise ValueError('Changed control checkpoint')
    source=Path(c['cache'])/warp.digest(ctrl+raw+b'v16a')[:16]
    split=pd.read_csv(v17/'episode_split.csv')
    if split.telemetry_sha256.duplicated().any(): raise ValueError('Duplicate signatures')
    if set(split.split)!={'train','validation'}: raise ValueError('Invalid split')

    out=Path('v46e_'+('external_' if external else 'validation_')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    df=pd.read_csv(run/'windows.csv')
    df=df[df.method=='control']
    if df.duplicated(['episode','window','horizon_s']).any(): raise ValueError('Duplicate windows')
    if not external: readers=dict(audit.V.discover([Path(r) for r in meta['training_roots']]))
    jobs=[]
    if args.external:
        seen=set()
        args.external_past={}
        for name,read in audit.V.discover([args.external]):
            ep=audit.V.load_episode(name,read)
            sig=warp.v16.exp.signature(ep)
            if sig in set(split.telemetry_sha256): raise ValueError('Development telemetry overlap '+str(name))
            if sig in seen: continue
            seen.add(sig)
            args.external_past[sig]=np.asarray([r[1] for r in warp.v16.v10.WindowSet([ep],{0}).rows])
            jobs.append((SimpleNamespace(episode=name,split='validation',telemetry_sha256=sig),read))
            del ep
            if args.limit and len(jobs)>=args.limit: break
    else:
        jobs=[(r,readers[r.episode]) for r in split[split.split=='validation'].itertuples(index=False)]
        if args.limit: jobs=jobs[:args.limit]
    if not jobs: raise ValueError('No episodes found')

    rows=[]
    for r,read in jobs:
        w=df[df.episode==r.episode]
        if w.empty: continue
        print('Audit',r.episode,flush=True)
        episode(r,read,meta,source,args,rows,w)
    if set(df.episode)!={r['episode'] for r in rows}: raise ValueError('Missing episodes')
    report(rows,run,out)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation-run',type=Path,default=Path('v46d_validation_20261216_204325_968401'))
    parser.add_argument('--external-run',type=Path,default=Path('v46d_external_20261216_213908_076428'))
    parser.add_argument('--external',type=Path)
    parser.add_argument('--only',choices=['both','validation','external'],default='both')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        z=np.arange(.3,8,.003)
        z=np.r_[z+.35j,z-.35j]
        t=np.arange(5)*.2
        c=(1920,1080,900,900,960,540,0,0,.2,0)
        def check(h): return list(trace(h,np.arange(5),t,t*.3,t*0,c))
        assert any(r['dynamic']=='valid' for r in check([z]*5))
        assert any(r['dynamic']=='no_8cm_match' for r in check([z[:0]]*4+[z]))
        assert all(r['static']!='valid' for r in check([z[:0]]*5))
        print('Synthetic audit passed')
        return
    if args.only!='external': run_one(args.validation_run,None)
    if args.only!='validation':
        root=args.external or config(args.external_run).get('external')
        if not root: parser.error('Pass --external with the episode directory')
        run_one(args.external_run,Path(root))

if __name__=='__main__': main()
