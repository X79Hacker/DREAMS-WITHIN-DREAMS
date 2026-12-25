"""Read-only simulated V96b poster replay. Run from original project directory."""
import argparse, runpy, json, hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def near(a,b,eps):
    if not len(a) or not len(b): return np.zeros(len(a),bool)
    return cKDTree(np.c_[b.real,b.imag]).query(np.c_[a.real,a.imag])[0]<=eps

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('dwd_v96b.py'))
    p.add_argument('--manifest',type=Path,default=Path('v92a_exploratory_frozen/manifest.json'))
    p.add_argument('--episode',help='Episode name or suffix; default scans first three')
    p.add_argument('--episodes',type=int,default=3)
    p.add_argument('--frames',type=int,default=150)
    p.add_argument('--frame',type=int,help='Exact zero-based frame; requires --episode')
    p.add_argument('--budget',type=int,choices=[120,256,512],default=256)
    p.add_argument('--method',choices=['fourier_cost','fourier_adaptive','fourier_one','quadratic_one'],default='fourier_cost')
    a=p.parse_args()
    if a.frame is not None and (not a.episode or a.frame<0): p.error('--frame requires --episode and nonnegative index')
    if min(a.episodes,a.frames)<1:p.error('Positive limits required')
    src=a.source.resolve(); before=hashlib.sha256(src.read_bytes()).hexdigest()
    m=runpy.run_path(str(src),run_name='poster_v96b')
    ctx=runpy.run_path(str(src.parent/'dwd_v93a.py'),run_name='v94_context');ctx['configure']()
    v,c,frozen,sha=ctx['_context'](a.manifest)
    rows=frozen['episodes']; rows=[r for r in rows if r['episode'].endswith(a.episode)] if a.episode else rows[:a.episodes]
    if not rows:raise ValueError('No matching simulation episodes')
    if a.frame is not None and len(rows)!=1:raise ValueError('Episode suffix must identify exactly one episode')
    best=None; eps=m['EPS']; kind=m['base'](a.method)
    for row in rows:
        if v.hash_tree(row['path'])!=row['files']:raise ValueError('Input changed')
        e=v.load_episode(row,c)
        if e.keys!=row['windows'] or not e.keys:raise ValueError('Window mismatch')
        stop=min(max(k[0] for k in e.keys),len(e.clouds),a.frame+1 if a.frame is not None else a.frames)
        if a.frame is not None and a.frame>=stop:raise ValueError('Frame outside frozen replay prefix')
        packet=m['EMPTY']; v.setup_budget(c.m,a.budget)
        for i in range(stop):
            q=np.asarray(e.clouds[i],complex).reshape(-1)
            if not np.isfinite(q).all():raise ValueError('Invalid points')
            old=packet; packet=m['run_update'](a.method,old,q,a.budget,v,c,e.pos[i],e.yaw[i])
            if len(packet)>a.budget:raise ValueError('Budget exceeded')
            if a.frame is not None and i!=a.frame:continue
            prev=m['decode'](old,a.method,c.m); new=m['decode'](packet,a.method,c.m)
            hist=near(new,prev,eps)&~near(new,q,eps); fresh=near(new,q,eps)&~near(new,prev,eps)
            score=int(min(hist.sum(),fresh.sum()))
            if a.frame is None and (not len(prev) or not len(q) or not len(new)):continue
            if best is None or score>best[0]:best=(score,row['episode'],i,old,packet,prev,q,new,complex(e.pos[i]))
        if v.hash_tree(row['path'])!=row['files']:raise ValueError('Input changed during replay')
        print('Scanned',row['episode'],stop,flush=True)
    if best is None:raise RuntimeError('No eligible frame')
    score,episode,i,old,packet,prev,q,new,pos=best
    out=Path('poster_sim_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    orange='#D28A28'; cyan='#008EAF'; gray='#64748B'; both='#7654A3'
    allp=np.concatenate([prev,q,new,np.array([pos])]); x=allp.real;y=allp.imag
    pad=max(.1,.08*max(np.ptp(x),np.ptp(y)))
    lim=(x.min()-pad,x.max()+pad,y.min()-pad,y.max()+pad)
    fig,axs=plt.subplots(1,3,figsize=(10,3.8),layout='constrained')
    for ax,title in zip(axs,['Previous memory','Current observation','Updated memory']):
        ax.set_title(title,fontsize=13,fontweight='bold');ax.set_aspect('equal');ax.set_xlim(*lim[:2]);ax.set_ylim(*lim[2:]);ax.set_xlabel('x (m)');ax.grid(alpha=.12);ax.spines[['top','right']].set_visible(False)
        ax.scatter([pos.real],[pos.imag],marker='^',s=35,c='#222222',zorder=5)
    axs[0].set_ylabel('y (m)')
    for ax,pk,col in [(axs[0],old,orange)]:
        for _,z in m['parse'](pk,kind):ax.plot(z.real,z.imag,color=col,lw=1.8,marker='.' if len(z)==1 else None)
    axs[1].scatter(q.real,q.imag,s=7,c=cyan)
    h=near(new,prev,eps);f=near(new,q,eps)
    for mask,col in [(h&~f,orange),(f&~h,cyan),(h&f,both),(~h&~f,gray)]:axs[2].scatter(new.real[mask],new.imag[mask],s=7,c=col)
    for ax,label in zip(axs,[f'{len(old)} / {a.budget} bytes',f'{len(q)} observed samples',f'{len(packet)} / {a.budget} bytes']):ax.text(.5,-.23,label,transform=ax.transAxes,ha='center',fontsize=10)
    fig.suptitle(f'Simulated geometric memory | {episode} | frame {i}',fontsize=12)
    handles=[Line2D([],[],marker='o',ls='',color=col,label=lab) for col,lab in [(orange,'Previous support'),(cyan,'Current support'),(both,'Both'),(gray,'Neither'),('#222222','Robot position')]]
    fig.legend(handles=handles,loc='outside lower center',ncol=5,fontsize=8)
    for ext in ['svg','pdf','png']:fig.savefig(out/f'memory_triptych.{ext}',dpi=450,bbox_inches='tight')
    plt.close(fig)
    np.savez_compressed(out/'geometry.npz',previous=prev,current=q,updated=new,robot=pos)
    (out/'previous.bin').write_bytes(old);(out/'updated.bin').write_bytes(packet)
    meta=dict(episode=episode,frame=i,method=a.method,budget=a.budget,previous_bytes=len(old),updated_bytes=len(packet),source_sha256=before,manifest_sha256=sha,selection_score=score,support_tolerance_m=eps,scope='simulation; exploratory illustrative frame; colors indicate geometric proximity, not record provenance; no independent truth claim')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    v.verify_files(frozen['protected_hashes'])
    if hashlib.sha256(src.read_bytes()).hexdigest()!=before:raise ValueError('Source changed')
    print('Saved',out.resolve())
if __name__=='__main__':main()
