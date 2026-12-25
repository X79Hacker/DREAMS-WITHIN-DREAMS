"""V32A: validation-only descriptor repeatability under V31 pose perturbations.
No neural training, future inputs or external data. Run from project root.
"""
from pathlib import Path
from datetime import datetime
import argparse,json
import numpy as np
import pandas as pd
from scipy.fft import dct
import dwd_v31_suite as suite

# Fixed 40 cm strips, 5 cm forward spacing. Approximate lateral spans,
# not true lane widths. Ambiguous cross sections deliberately left missing.
X=np.arange(9)*.05
def describe(z):
    out={}
    for start in (.15,.55,.95,1.35):
        sides=[]
        for sign in (1,-1):
            y=[]
            for x in X+start:
                q=sign*z.imag[np.abs(z.real-x)<=.024]
                q=q[q>0]
                if not len(q) or np.ptp(q)>.12: break
                y.append(sign*np.median(q))
            if len(y)!=9 or max(abs(np.diff(y)))>.12:
                sides.append(None)
                continue
            y=np.array(y)
            sides.append(y)
            a,b,c=np.polyfit(X-.2,y,2)
            residual=y-np.linspace(y[0],y[-1],9)
            spec=np.fft.rfft(residual[:-1])/8
            cos=dct(residual,norm='ortho')/3
            out[start,sign]=dict(offset_m=c,tangent_deg=np.degrees(np.arctan(b)),
                curvature_inv_m=2*a/(1+b*b)**1.5,arc_m=np.hypot(.05,np.diff(y)).sum(),
                fourier1_m=2*abs(spec[1]),fourier2_m=2*abs(spec[2]),
                dct1_m=cos[1],dct2_m=cos[2])
        if all(v is not None for v in sides):
            span=sides[0]-sides[1]
            out[start,0]=dict(span_m=span[4],area_m2=.025*sum(span[1:]+span[:-1]),
                perimeter_m=span[0]+span[-1]+sum(out[start,s]['arc_m'] for s in (1,-1)))
    return out

def summary(df):
    keys=['level','feature']
    g=df.groupby(keys+['episode'])
    ep=g.agg(clean_valid=('clean','count'),paired=('error','count'),slots=('error','size'),
             mae=('error','mean'),clean_sd=('clean','std')).reset_index()
    ep['clean_pct']=100*ep.clean_valid/ep.slots
    ep['paired_pct']=100*ep.paired/ep.slots
    tab=ep.groupby(keys).agg(episodes=('mae','count'),clean_pct=('clean_pct','mean'),
        paired_pct=('paired_pct','mean'),mae=('mae','mean'),clean_sd=('clean_sd','mean'))
    return ep,tab

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v19c-run',type=Path,default=Path('v19c_20261215_004034_473452'))
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--draws',type=int,default=1)
    ap.add_argument('--levels',type=float,nargs='+',default=[.5,1,2,5])
    args=ap.parse_args()
    if args.draws<1 or args.limit<0 or not all(np.isfinite(k) and k>0 for k in args.levels): ap.error('Invalid arguments')
    import dwd_v19a as audit
    import dwd_v17_future_warp as warp
    def cfg(p): return json.loads((p/'config.json').read_text())
    v17=Path(cfg(args.v19c_run)['source_run'])
    c=cfg(Path(cfg(v17)['v16_run']))
    raw=(Path(c['v14'])/'run_metadata.json').read_bytes()
    ctrl=(Path(c['v15_run'])/'control.pt').read_bytes()
    if warp.digest(ctrl)!=c['control_sha256']: raise ValueError('Control checkpoint mismatch')
    source=Path(c['cache'])/warp.digest(ctrl+raw+b'v16a')[:16]
    split=pd.read_csv(v17/'episode_split.csv')
    if split.telemetry_sha256.duplicated().any(): raise ValueError('Duplicate telemetry')
    val=split[split.split=='validation']
    if args.limit: val=val.head(args.limit)
    readers=dict(audit.V.discover([Path(r) for r in json.loads(raw)['training_roots']]))
    out=Path('v32a_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('V32A | validation only |',out.resolve(),flush=True)
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    template=describe(np.r_[X+.15+.3j,X+.15-.3j])
    rows=[]
    for i,r in enumerate(val.itertuples(index=False),1):
        sig=r.telemetry_sha256
        read=readers[r.episode]
        d=audit.session(r.episode,read,sig)
        with np.load(source/sig/'data.npz',allow_pickle=False) as cache:
            if not bool(cache['enabled']): raise ValueError('Geometry disabled '+r.episode)
            past=cache['past']
        t=d.sim_time_s.to_numpy(float)
        anchors=set()
        for tail in past:
            a=int(tail[-1])
            wanted=t[a]-np.array([3.8,2.8,1.8,1.2])
            if wanted[0]<t[0]-1e-6: continue
            ids=np.array([audit.V.nearest_index(t,q) for q in wanted])
            if max(abs(t[ids]-wanted))<=.15 and np.all(np.diff(t[np.r_[ids,tail]])>0): anchors.add(a)
        print(i,'/',len(val),Path(r.episode).name,len(anchors),'anchors',flush=True)
        if not anchors: continue
        cam=warp.camera(read)
        names=d.image.astype(str).tolist()
        curves=audit.curves_for(read,set(names))
        clouds=[]
        for name in names[:max(anchors)+1]:
            p=audit.points(np.asarray(audit.draw(curves.get(name,[]),1920))>0)
            clouds.append(suite.lift(p,cam,6.))
        def extract(obs):
            pos=obs.gt_x_m.to_numpy(float)+1j*obs.gt_y_m.to_numpy(float)
            yaw=np.deg2rad(obs.gt_yaw_deg.to_numpy(float))
            mem=suite.Map(.005)
            result={}
            for j,z in enumerate(clouds):
                mem.add(pos[j]+z*np.exp(1j*yaw[j]),t[j])
                if j in anchors:
                    local,_,_=mem.read(pos[j],yaw[j],t[j],6.)
                    result[j]=describe(local)
            return result
        clean=extract(d)
        for draw in range(1,args.draws+1):
            for level in sorted(set(args.levels)):
                test=extract(suite.perturb(d,sig,level,draw))
                for a in sorted(anchors):
                    for start in (.15,.55,.95,1.35):
                        for side in (-1,0,1):
                            key=start,side
                            for f in template[.15,side]:
                                x=clean[a].get(key,{}).get(f,np.nan)
                                y=test[a].get(key,{}).get(f,np.nan)
                                rows.append((sig,a,level,draw,start,side,f,x,y,abs(x-y)))
    if not rows: raise ValueError('No eligible anchors')
    df=pd.DataFrame(rows,columns='episode anchor level draw start_m side feature clean noisy error'.split())
    ep,tab=summary(df)
    df.to_csv(out/'samples.csv.gz',index=False)
    ep.to_csv(out/'episodes.csv',index=False)
    tab.to_csv(out/'summary.csv')
    print('Equal episode means | errors only on paired valid strips | stability, not forecast accuracy')
    print(tab.round(6).to_string())
    print('Output',out.resolve())
if __name__=='__main__': main()
