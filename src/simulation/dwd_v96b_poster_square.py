"""Simulation-only endpoint poster figure. Rank layouts by observed trajectory complexity, not benchmark difficulty."""
import argparse,runpy,json,hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def near(a,b,eps):
    return cKDTree(np.c_[b.real,b.imag]).query(np.c_[a.real,a.imag])[0]<=eps if len(a) and len(b) else np.zeros(len(a),bool)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('dwd_v96b.py'));p.add_argument('--manifest',type=Path,default=Path('v92a_exploratory_frozen/manifest.json'))
    p.add_argument('--budget',type=int,choices=[120,256,512],default=512);p.add_argument('--start',type=int,choices=[0,1],default=0);p.add_argument('--episode');p.add_argument('--recorded-end',action='store_true',help='Use last recorded frame rather than final frozen benchmark update')
    a=p.parse_args();src=a.source.resolve();digest=hashlib.sha256(src.read_bytes()).hexdigest();m=runpy.run_path(str(src),run_name='poster_v96b');ctx=runpy.run_path(str(src.parent/'dwd_v93a.py'),run_name='v94_context');ctx['configure']();v,c,frozen,sha=ctx['_context'](a.manifest)
    ranking=[];best=None
    for row in frozen['episodes']:
        if a.episode and not row['episode'].endswith(a.episode):continue
        if v.hash_tree(row['path'])!=row['files']:raise ValueError('Input changed')
        e=v.load_episode(row,c)
        if e.keys!=row['windows'] or not e.keys:raise ValueError('Window mismatch')
        stop=len(e.clouds) if a.recorded_end else max(k[0] for k in e.keys)
        if stop<=a.start+1 or not len(e.clouds[a.start]) or not len(e.clouds[stop-1]):continue
        pos=np.asarray(e.pos[:stop],complex);yaw=np.asarray(e.yaw[:stop]);turn=float(np.sum(np.abs(np.diff(np.unwrap(yaw)))));travel=float(np.sum(abs(np.diff(pos))))
        history=np.concatenate(e.clouds[:stop-1]);q=np.asarray(e.clouds[stop-1],complex);bins=np.unique(np.round(np.c_[history.real,history.imag]/.1).astype(int),axis=0);z=(bins[:,0]+1j*bins[:,1])*.1;hidden=int((~near(z,q,.15)).sum());score=hidden*(1+turn/np.pi)
        rec=dict(episode=row['episode'],layout=row['layout'],end=stop-1,turn_rad=turn,travel_m=travel,historical_cells_outside_final_view=hidden,score=score);ranking.append(rec);print(rec,flush=True)
        if best is None or score>best[0]:best=(score,row,e,stop)
    if best is None:raise RuntimeError('No eligible episode with nonempty endpoint observations')
    _,row,e,stop=best;v.setup_budget(c.m,a.budget);packet=m['EMPTY'];method='fourier_cost'
    for i in range(stop):
        q=np.asarray(e.clouds[i],complex).reshape(-1)
        if not np.isfinite(q).all():raise ValueError('Invalid observation')
        packet=m['run_update'](method,packet,q,a.budget,v,c,e.pos[i],e.yaw[i])
        if len(packet)>a.budget:raise ValueError('Budget exceeded')
        if i==a.start:initial_packet=packet
    first=np.asarray(e.clouds[a.start],complex);last=q;new=m['decode'](packet,method,c.m);history=np.concatenate(e.clouds[:stop-1]);pos=np.asarray(e.pos[:stop],complex);eps=m['EPS'];h=near(new,history,eps);f=near(new,last,eps)
    out=Path('poster_sim_endpoints_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    allp=np.concatenate([first,last,new,pos,history]); cx=(allp.real.min()+allp.real.max())/2;cy=(allp.imag.min()+allp.imag.max())/2;half=max(.1,.55*max(np.ptp(allp.real),np.ptp(allp.imag)))
    for name,groups in [('01_initial',[(first,'#D28A28')]),('02_final_current',[(last,'#008EAF')]),('03_final_memory',[(new[h&~f],'#D28A28'),(new[f],'#008EAF'),(new[~h&~f],'#64748B')])]:
        fig=plt.figure(figsize=(4,4));ax=fig.add_axes([0,0,1,1]);ax.set_aspect('equal');ax.set_xlim(cx-half,cx+half);ax.set_ylim(cy-half,cy+half);ax.axis('off')
        for z,col in groups:ax.scatter(z.real,z.imag,s=12,c=col,linewidths=0)
        for ext in ['svg','png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=450,transparent=True)
        plt.close(fig)
    np.savez_compressed(out/'geometry.npz',initial=first,final=last,memory=new,trajectory=pos);(out/'initial.bin').write_bytes(initial_packet);(out/'final.bin').write_bytes(packet)
    (out/'metadata.json').write_text(json.dumps(dict(ranking=sorted(ranking,key=lambda r:r['score'],reverse=True),selected=row['episode'],start=a.start,end=stop-1,recorded_end=a.recorded_end,bytes=len(packet),budget=a.budget,source_sha256=digest,manifest_sha256=sha,support_tolerance_m=eps,scope='Illustrative simulation replay; complexity heuristic, not independent difficulty benchmark; colors indicate support proximity.'),indent=2));v.verify_files(frozen['protected_hashes']);assert v.hash_tree(row['path'])==row['files'];assert hashlib.sha256(src.read_bytes()).hexdigest()==digest;print('Saved',out.resolve())
if __name__=='__main__':main()
