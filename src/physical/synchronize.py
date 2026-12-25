"""Map clocks without treating callback or read completion as exposure. Visual anchors use frame IDs of shared events."""
import argparse,csv,json,numpy as np
from pathlib import Path

def rows(p):
 with open(p,newline='') as f:return list(csv.DictReader(f))
def fit(x,y):
 x=np.asarray(x,dtype=np.int64);y=np.asarray(y,dtype=np.int64);x0=int(x[0]);y0=int(y[0]);u=(x-x0)/1e9;v=(y-y0)/1e9
 if len(x)<2 or np.ptp(u)<1:raise ValueError('Need anchors separated by at least one second')
 a,b=np.polyfit(u,v,1)
 if a<=0:raise ValueError('Invalid clock slope')
 return lambda t:y0+(a*((np.asarray(t,dtype=np.int64)-x0)/1e9)+b)*1e9, float((a-1)*1e6), (v-a*u-b)*1000

def clock(sync):
 groups={}
 for r in sync:
  t1,t2,t3,t4=[int(r[k]) for k in ('t1','t2','t3','t4')];d=t4-t1-(t3-t2)
  if d>=0:groups.setdefault(r['batch'],[]).append(((t1+t4)//2,(t2+t3)//2,d))
 best=sorted([min(g,key=lambda v:v[2]) for g in groups.values()]);
 if len(best)<2:raise ValueError('Need at least two successful sync batches')
 fn,ppm,res=fit([v[0] for v in best],[v[1] for v in best]);return fn,dict(clock_drift_ppm=ppm,clock_residual_ms=res.tolist(),best_rtt_ms=[v[2]/1e6 for v in best])
def main():
 p=argparse.ArgumentParser();p.add_argument('phone_frames');p.add_argument('clock_sync');p.add_argument('pi_frames');p.add_argument('output');p.add_argument('--max-ms',type=float,default=50);p.add_argument('--anchors',help='CSV phone_frame,pi_frame,role (fit or check)');p.add_argument('--phone-fps',type=float,default=15);p.add_argument('--pi-fps',type=float,default=30);a=p.parse_args()
 phone=rows(a.phone_frames);pi=rows(a.pi_frames);t=np.array([int(r['timestamp_ns']) for r in phone]);v=np.array([int(r['timestamp_ns']) for r in pi]);
 if len(t)<2 or len(v)<2 or np.any(np.diff(t)<=0) or np.any(np.diff(v)<=0):raise ValueError('Empty or nonmonotonic frames')
 fn,report=clock(rows(a.clock_sync));known=all(r['source']=='REALTIME' for r in phone)
 if known: mapped=fn(t)
 else:
  cb=np.array([int(r['callback_ns']) for r in phone]);bridge,ppm,res=fit(t,cb);mapped=fn(bridge(t).astype(np.int64));report.update(callback_bridge_ppm=ppm,callback_residual_ms=res.tolist())
 report['mode']='system_clock' if known else 'callback_proxy_unvalidated';report['visual_check_ms']=[]
 if a.anchors:
  ph={r['frame']:int(r['timestamp_ns']) for r in phone};pp={r['frame']:int(r['timestamp_ns']) for r in pi};anchors=rows(a.anchors);train=[r for r in anchors if r['role']=='fit'];check=[r for r in anchors if r['role']=='check'];visual,ppm,res=fit([ph[r['phone_frame']] for r in train],[pp[r['pi_frame']] for r in train]);mapped=visual(t);report.update(mode='visual_fit',visual_drift_ppm=ppm,visual_fit_residual_ms=res.tolist(),visual_check_ms=[float((visual(ph[r['phone_frame']])-pp[r['pi_frame']])/1e6) for r in check]);
  if check:report['visual_checks_within_threshold']=all(abs(d)<=a.max_ms for d in report['visual_check_ms'])
 if np.any(np.diff(mapped)<=0):raise ValueError('Nonmonotonic mapping')
 with open(a.output,'w',newline='') as f:
  w=csv.writer(f);w.writerow(['pi_frame','phone_frame','difference_ms','within_pairing_threshold']);
  for r,ts in zip(pi,v):
   j=np.searchsorted(mapped,ts);j=min((max(0,j-1),min(len(mapped)-1,j)),key=lambda k:abs(mapped[k]-ts));d=(mapped[j]-ts)/1e6;w.writerow([r['frame'],phone[j]['frame'],d,bool(abs(d)<=a.max_ms and mapped[0]<=ts<=mapped[-1])])
 report.update(phone_fps=float(1e9/np.diff(t).mean()),pi_fps=float(1e9/np.diff(v).mean()),phone_gaps=int(np.sum(np.diff(t)>1.5e9/a.phone_fps)),pi_gaps=int(np.sum(np.diff(v)>1.5e9/a.pi_fps)),warning='Pairing threshold is not exposure accuracy. Callback and read completion have latency; visual checks have frame quantization and event ambiguity.')
 Path(a.output+'.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
