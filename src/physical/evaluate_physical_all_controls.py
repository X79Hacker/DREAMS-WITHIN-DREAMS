"""Physical observed-history benchmark using unchanged DWD codecs."""
import argparse,csv,json,runpy,time,sys,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np

def main():
 p=argparse.ArgumentParser(); p.add_argument('--v96b',type=Path,required=True); p.add_argument('--observations',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--repeats',type=int,default=3); p.add_argument('--frames',type=int); a=p.parse_args()
 if a.repeats<1 or (a.frames is not None and a.frames<1): p.error('Positive repeats and frames required')
 sys.path.insert(0,str(a.v96b.resolve().parent))
 v=runpy.run_path(str(a.v96b.resolve()),run_name='physical_v96b')
 import dwd_v89a as m
 import dwd_v92a_explore as baseline
 c=SimpleNamespace(m=m)
 methods=tuple(v['METHODS'])+('cubic','bspline','distance','polyline')
 assert len(set(methods))==12
 budgets=(32,48,64,80,96,120,256,512)
 rows=[json.loads(l) for l in a.observations.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
 assert rows and all(b['timestamp_ns']>r['timestamp_ns'] for r,b in zip(rows,rows[1:]))
 rows=rows[:a.frames]; observations=[]
 for r in rows:
  q=np.array([pt for curve in r['curves_world_m'] for pt in curve],float).reshape(-1,2)
  pos=np.asarray(r['position_m'],float); yaw=float(r['yaw_rad'])
  assert pos.shape==(2,) and np.isfinite(pos).all() and np.isfinite(yaw) and np.isfinite(q).all()
  observations.append((r['frame'],q[:,0]+1j*q[:,1],complex(*pos),yaw))
 a.out.mkdir(parents=True,exist_ok=False)
 protocol=dict(status='running',methods=methods,budgets=budgets,frames=len(rows),repeats=a.repeats,scope='Observed history only; not independent ground truth',pose='position_m x+iy; yaw_rad passed unchanged; verify heading convention',epsilon_m=float(v['EPS']),sources={str(x):hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in (a.v96b,a.observations,m.__file__,baseline.__file__,v['REF_FILE'])})
 def save(): (a.out/'protocol.json').write_text(json.dumps(protocol,indent=2))
 save(); results=[]
 with (a.out/'scores.csv').open('x',newline='') as f:
  w=csv.writer(f); w.writerow(['budget','frame','method','bytes','ms','F1','history_recall'])
  for budget in budgets:
   baseline.setup_budget(m,budget)
   states={k:bytes(2) if k in ('distance','polyline') else v['EMPTY'] for k in methods}; old=np.empty(0,complex)
   for i,(frame,q,pos,yaw) in enumerate(observations):
    parent=states.copy(); times={k:[] for k in methods}; packets={}
    for rep in range(a.repeats):
     shift=(i+rep)%len(methods)
     for k in methods[shift:]+methods[:shift]:
      t=time.perf_counter_ns(); packet=v['run_update'](k,parent[k],q,budget,baseline,c,pos,yaw); times[k].append((time.perf_counter_ns()-t)/1e6)
      if len(packet)>budget: raise RuntimeError(f'Budget violation: {k} {budget} {frame}')
      if k in packets and packet!=packets[k]: raise RuntimeError(f'Nondeterministic packet: {k} {frame}')
      packets[k]=packet
    scorer=v['FrameScores'](old,q)
    for k in methods:
     states[k]=packets[k]; f1,hr=scorer.score(packets[k],k,m)
     record=[budget,frame,k,len(packets[k]),float(np.median(times[k])),f1,hr]; w.writerow(record); results.append(record)
    if states['quadratic']!=states['quadratic_one'] or states['fourier']!=states['fourier_qr']: raise RuntimeError(f'Packet parity failure at {frame}')
    old=scorer.raw
   f.flush(); print(f'{budget} B complete: {len(rows)} frames x {len(methods)} methods',flush=True)
 with (a.out/'summary.csv').open('x',newline='') as f:
  w=csv.writer(f); w.writerow(['budget','method','F1','HR','Bytes','Latency_ms','HR_samples'])
  for budget in budgets:
   for k in methods:
    x=np.array([r[3:] for r in results if r[0]==budget and r[2]==k],float)
    mean=lambda z: float(np.mean(z[np.isfinite(z)])) if np.isfinite(z).any() else float('nan')
    w.writerow([budget,k,mean(x[:,2]),mean(x[:,3]),mean(x[:,0]),mean(x[:,1]),int(np.isfinite(x[:,3]).sum())])
 protocol.update(status='complete',records=len(results),budget_violations=0); save(); print('Complete:',a.out)
if __name__=='__main__': main()
