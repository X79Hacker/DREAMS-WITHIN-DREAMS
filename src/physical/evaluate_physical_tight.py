import argparse,csv,json,runpy,time,sys
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('--v96b',type=Path,required=True);p.add_argument('--observations',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--repeats',type=int,default=3);a=p.parse_args();assert a.repeats>0
 sys.path.insert(0,str(a.v96b.resolve().parent));v=runpy.run_path(str(a.v96b.resolve()),run_name='physical_v96b');rows=[json.loads(l) for l in a.observations.read_text().splitlines()];assert rows and all(b['timestamp_ns']>c['timestamp_ns'] for c,b in zip(rows,rows[1:]))
 methods=('quadratic','quadratic_one','fourier_one','fourier_adaptive','fourier_cost');a.out.mkdir(parents=True,exist_ok=False)
 with (a.out/'scores.csv').open('x',newline='') as f:
  w=csv.writer(f);w.writerow(['budget','frame','method','bytes','ms','F1','history_recall'])
  for budget in (32,48,64,80,96,120,256,512):
   states={k:v['EMPTY'] for k in methods};old=np.empty(0,complex)
   for i,r in enumerate(rows):
    q=np.array([p for c in r['curves_world_m'] for p in c],float).reshape(-1,2);q=q[:,0]+1j*q[:,1];assert np.isfinite(q).all();parent=states.copy();times={k:[] for k in methods}
    for rep in range(a.repeats):
     shift=(i+rep)%len(methods);order=methods[shift:]+methods[:shift]
     for k in order:
      t=time.perf_counter_ns();packet=v['run_update'](k,parent[k],q,budget);times[k].append((time.perf_counter_ns()-t)/1e6);assert len(packet)<=budget
      if rep:assert packet==states[k]
      states[k]=packet
    assert states['quadratic']==states['quadratic_one'];scores=v['FrameScores'](old,q)
    for k in methods:
     f1,hr=scores.score(states[k],k,None);w.writerow([budget,r['frame'],k,len(states[k]),np.median(times[k]),f1,hr])
    old=scores.raw
 print('Exploratory observed-history scores saved; not independent ground truth.')
if __name__=='__main__':main()

