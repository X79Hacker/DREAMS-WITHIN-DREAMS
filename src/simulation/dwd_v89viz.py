"""Quick read-only BEV geometry visuals using unmodified dwd_v89a.py.
Default uses the same project observation loader as V89a. --exported-world
uses simulator-exported boundary samples instead, for visual diagnostics only.
No training, no future pose prediction, no independent benchmark claims.
"""
import argparse
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import hashlib
import json
import time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import dwd_v89a as m

def check(ok,msg):
    if not ok: raise ValueError(msg)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def discover(root,needle):
    eps=sorted({f.parent for f in root.rglob('data.csv')})
    return [e for e in eps if not needle or any(x.lower() in e.name.lower() for x in needle)]

def project_load(ep):
    import dwd_v76b as h
    r=SimpleNamespace(path=str(ep),episode=ep.name,sha256=sha(ep/'data.csv'),family='visual',group='visual',role='external_candidate',status='native_candidate')
    d,t,pos,yaw,cmd=h.v.telemetry(r)
    idx=h.v.load(ep/'world_model/index.json')
    rec={h.v.key(z['image']):z for z in idx['records']}
    clouds=h.w.depth(ep,d,t,rec)
    gs=sorted(ep.glob('world_model/geometry/road_*.json'))
    g=json.loads(gs[0].read_text(encoding='utf-8-sig')) if len(gs)==1 else None
    return d,np.asarray(t),np.asarray(pos,complex),np.asarray(yaw),clouds,g

def export_load(ep):
    # Explicit alternative, not equivalent to the benchmark depth loader.
    d=pd.read_csv(ep/'data.csv')
    use=['image','region_label','world_x_m','world_z_m']
    samples=pd.read_csv(ep/'depth/image-samples.csv',usecols=use)
    samples=samples[samples.region_label.str.contains('road boundary',case=False,na=False)]
    key=lambda x: str(x).replace('\\','/').split('/')[-1]
    groups={}
    for name,z in samples.groupby('image',sort=False):
        q=z.world_x_m.to_numpy(float)-1j*z.world_z_m.to_numpy(float)
        groups[key(name)]=q[np.isfinite(q)]
    # Preserve telemetry order; missing observations remain empty, not skipped.
    clouds=[groups.get(key(name),np.empty(0,complex)) for name in d.image]
    check(any(len(c) for c in clouds),'No matching exported boundary samples')
    cols=['gt_x_m','gt_y_m','gt_yaw_deg'] if {'gt_x_m','gt_y_m','gt_yaw_deg'}<=set(d) else ['x_m','y_m','yaw_deg']
    pos=d[cols[0]].to_numpy(float)+1j*d[cols[1]].to_numpy(float)
    yaw=np.deg2rad(d[cols[2]].to_numpy(float))
    gs=sorted(ep.glob('world_model/geometry/road_*.json'))
    g=json.loads(gs[0].read_text(encoding='utf-8-sig')) if len(gs)==1 else None
    if g is not None:check('-Three.js z' in str(g.get('coordinate_frame')),'Unknown exported coordinate convention')
    return d,d.sim_time_s.to_numpy(),pos,yaw,clouds,g

def road_lines(g):
    if g is None:return []
    out=[]
    for r in g.get('boundaries',[]):
        if r['kind']!='perimeter':continue
        a=np.asarray(r['polyline_xyz_m'],float)
        z=a[:,0]+1j*a[:,1]
        if r.get('closed'):z=np.r_[z,z[0]]
        out.append(z)
    return out

def metric(z,raw):
    if not len(z) or not len(raw):return np.nan,np.nan,np.nan,np.nan
    dz=cKDTree(m.original_xy(raw)).query(m.original_xy(z))[0]
    dr=cKDTree(m.original_xy(z)).query(m.original_xy(raw))[0]
    p=np.mean(dz<=.025);r=np.mean(dr<=.025)
    return 100*p,100*r,100*(2*p*r/(p+r) if p+r else 0),100*np.percentile(dz,90)

def camera(ep,d,i,ax):
    name=str(d.image.iloc[i]).replace('\\','/')
    file=ep/name
    if not file.is_file():file=ep/'images'/Path(name).name
    if file.is_file():
        ax.imshow(plt.imread(file))
    else:ax.text(.5,.5,'Camera image unavailable',transform=ax.transAxes,ha='center')
    ax.set_title(f'Robot camera | frame {i}',loc='left',fontweight='bold')
    ax.axis('off')

def panel(ax,title,z,raw,fresh,lines,center,limits,size=None,history=None):
    for line in lines: ax.plot(line.real,line.imag,color='#bdc4cb',lw=.8,zorder=0)
    ax.scatter(raw.real,raw.imag,s=2,color='#bcc7d3',alpha=.4,zorder=1)
    if size is not None:
        bad=cKDTree(m.original_xy(raw)).query(m.original_xy(z))[0]>.05 if len(raw) and len(z) else np.zeros(len(z),bool)
        ax.scatter(z.real,z.imag,s=4,c=np.where(bad,'#d14343','#166b90'),zorder=2)
        p,r,f,p90=metric(z,raw)
        ax.text(.02,.02,f'F1 to observations: {f:.1f}% | P90: {p90:.2f} cm',transform=ax.transAxes,fontsize=8,
                bbox=dict(facecolor='white',edgecolor='none',alpha=.85))
        subtitle=f'{size} / 256 B'
    else:
        ax.scatter(raw.real,raw.imag,s=3,color='#2979a8',zorder=2)
        subtitle='Unlimited reference'
    ax.scatter(fresh.real,fresh.imag,s=3,color='#04ae88',alpha=.9,zorder=3)
    if np.isfinite(center):ax.scatter(center.real,center.imag,s=35,marker='^',color='#20242b',zorder=4)
    ax.set_title(title+' | '+subtitle,loc='left',fontweight='bold',fontsize=10)
    ax.set(xlim=limits[:2],ylim=limits[2:],aspect='equal',xlabel='World x (m)',ylabel='World y (m)')
    ax.grid(alpha=.12)

def plot(out,ep,d,i,t,pos,raw,fresh,lines,packets,mode):
    z={k:m.compact_decode(p) if k in ('Adaptive Fourier','Stable Fourier') else m.poly_decode(p) for k,p in packets.items()}
    allz=np.concatenate([raw,*z.values(),np.array([pos[i]])])
    allz=allz[np.isfinite(allz)]
    check(len(allz)>0,'No geometry to plot')
    limits=(allz.real.min()-.2,allz.real.max()+.2,allz.imag.min()-.2,allz.imag.max()+.2)
    fig,ax=plt.subplots(2,3,figsize=(16,10),layout='constrained')
    camera(ep,d,i,ax[0,0])
    panel(ax[0,1],'Observed history',raw,raw,fresh,lines,pos[i],limits)
    for a,k in zip([ax[0,2],ax[1,0],ax[1,1],ax[1,2]],z):
        panel(a,k,z[k],raw,fresh,lines,pos[i],limits,len(packets[k]))
    fig.suptitle(f'Dreams Within Dreams | {ep.name} | t={t[i]:.2f}s\n'
                 'Blue: memory • green: latest ingested observation • red: >5 cm from observed history • grey: map/reference\n'
                 f'{mode} | pre-anchor geometry only; no future prediction',fontsize=13)
    p=out/f'{ep.name}_anchor_{i:05d}.png'
    fig.savefig(p,dpi=160,facecolor='white');plt.close(fig)
    rows=[]
    for k,a in z.items():
        p0,r,f,p90=metric(a,raw)
        rows.append(dict(episode=ep.name,anchor=i,method=k,packet_bytes=len(packets[k]),precision_pct=p0,recall_pct=r,F1_pct=f,decoded_to_observed_p90_cm=p90,mode=mode))
    print('Saved',p.name,flush=True)
    return rows

def run_episode(ep,out,args):
    load=export_load if args.exported_world else project_load
    d,t,pos,yaw,clouds,g=load(ep)
    check(len(d)==len(t)==len(pos)==len(yaw)==len(clouds),'Loader frame alignment mismatch')
    check(np.isfinite(pos).all() and np.isfinite(yaw).all(),'Invalid poses')
    n=len(d)
    anchors=sorted({min(i,n-1) for i in args.anchors if i>0 and n>1})
    check(anchors,'No usable anchors')
    lines=road_lines(g)
    packets={'Adaptive Fourier':bytes(6),'Stable Fourier':bytes(6),'Distance':bytes(2),'Polyline':bytes(2)}
    history=[];rows=[];start=time.perf_counter()
    for i in range(max(anchors)):
        q=np.asarray(clouds[i],complex).reshape(-1)
        check(np.isfinite(q).all(),'Nonfinite observation')
        history.append(q.copy())
        packets['Adaptive Fourier']=m.adaptive_update(packets['Adaptive Fourier'],q)
        packets['Stable Fourier']=m.stable_update(packets['Stable Fourier'],q)
        packets['Distance']=m.poly_update(packets['Distance'],q,'distance',pos[i],yaw[i])
        packets['Polyline']=m.poly_update(packets['Polyline'],q)
        check(max(map(len,packets.values()))<=256,'Budget violated')
        if i+1 in anchors:
            raw=m.grid(np.unique(np.concatenate(history)))[1]
            if not len(raw):continue
            rows.extend(plot(out,ep,d,i+1,t,pos,raw,q,lines,packets,
                'Exported-world diagnostic' if args.exported_world else 'V89a project loader'))
    check(rows,'No nonempty visual anchors')
    print(ep.name,round(time.perf_counter()-start,1),'seconds',flush=True)
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(r'C:\BEV model1'))
    ap.add_argument('--episode',action='append',help='Episode name or unique suffix; repeat for multiple choices')
    ap.add_argument('--episodes',type=int,default=2)
    ap.add_argument('--anchors',type=int,nargs='+',default=[38,68])
    ap.add_argument('--out',type=Path)
    ap.add_argument('--exported-world',action='store_true',help='Use exported boundary world samples; diagnostic only')
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    check(args.episodes>0 and all(i>0 for i in args.anchors),'Positive episode count and anchors required')
    m.BUDGET=256;m.CAP=63
    if args.self_test:
        m.adaptive_tests();m.poly_test();m.compact_test();print('V89viz encoder compatibility passed');return
    check(args.root.is_dir(),'Root not found: '+str(args.root))
    eps=discover(args.root,args.episode)
    check(eps,'No extracted episodes with data.csv found')
    # Prefer distinct geometry IDs, then fill in deterministic path order.
    def layout(ep):
        gs=sorted(ep.glob('world_model/geometry/road_*.json'))
        return gs[0].stem.split('_s100_')[0] if len(gs)==1 else 'unknown'
    first=[];rest=[];seen=set()
    for e in eps:
        tag=layout(e)
        if tag not in seen:first.append(e);seen.add(tag)
        else:rest.append(e)
    out=args.out or Path('v89viz_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    rows=[];fail=[];done=0
    print('Found',len(eps),'episodes; replaying up to',args.episodes,flush=True)
    print('Frozen V89a SHA256',sha(Path(m.__file__)),flush=True)
    for ep in first+rest:
        if done>=args.episodes:break
        try:
            rows.extend(run_episode(ep,out,args));done+=1
        except Exception as e:
            print('SKIP',ep.name,repr(e),flush=True);fail.append(dict(episode=str(ep),error=repr(e)))
    pd.DataFrame(rows).to_csv(out/'visual_metrics.csv',index=False)
    pd.DataFrame(fail,columns=['episode','error']).to_csv(out/'skipped.csv',index=False)
    (out/'protocol.json').write_text(json.dumps(dict(encoder_sha256=sha(Path(m.__file__)),packet_cap=256,loader='exported-world' if args.exported_world else 'project',selection='deterministic layout diversity',requested_anchors=args.anchors,episodes=done,scope='offline observed-history visualization; no benchmark F1 or future pose claim'),indent=2))
    check(done>0,'No usable episodes. Inspect skipped.csv in '+str(out))
    print('Saved',out.resolve(),flush=True)
if __name__=='__main__':main()
