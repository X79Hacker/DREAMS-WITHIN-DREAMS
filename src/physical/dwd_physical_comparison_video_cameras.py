"""Replay unchanged physical codecs; render all twelve methods and verify saved scores."""
import argparse,csv,json,runpy,sys,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import cv2

def camera_index(folder):
 with (folder / "frames.csv").open(newline="", encoding="utf-8-sig") as f:
  return {int(r["frame"]): folder / r["file"] for r in csv.DictReader(f)}

def camera_panel(ax, path, title):
 ax.clear(); ax.axis("off")
 img=cv2.imread(str(path))
 if img is None: raise RuntimeError(f"Missing camera frame: {path}")
 ax.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)); ax.set_title(title,fontsize=11,fontweight="bold",pad=4)
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

NAMES={'fourier':'Original Fourier','quadratic':'Quadratic Bezier','quadratic_one':'Optimized quadratic','fourier_one':'One-term Fourier','fourier_two':'Two-term Fourier','fourier_qr':'QR Fourier','fourier_adaptive':'Adaptive Fourier','fourier_cost':'Cost-aware Fourier','cubic':'Cubic Bezier','bspline':'B-spline','distance':'Distance','polyline':'Polyline'}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--v96b',type=Path,required=True);p.add_argument('--observations',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
 p.add_argument('--budget',type=int,default=48,choices=[32,48,64,80,96,120,256,512]);p.add_argument('--fps',type=int,default=5);p.add_argument('--frames',type=int);p.add_argument('--no-video',action='store_true');p.add_argument('--dpi',type=int,default=120)
 p.add_argument("--pi",type=Path,required=True);p.add_argument("--phone",type=Path,required=True)
 a=p.parse_args();assert a.fps>0 and a.dpi>0 and (a.frames is None or a.frames>0)
 protocol=json.loads((a.results/'protocol.json').read_text());assert protocol['status']=='complete' and protocol['budget_violations']==0
 sys.path.insert(0,str(a.v96b.resolve().parent));v=runpy.run_path(str(a.v96b.resolve()),run_name='physical_v96b')
 import dwd_v89a as m
 import dwd_v92a_explore as baseline
 paths=[a.v96b,a.observations,Path(m.__file__),Path(baseline.__file__),Path(v['REF_FILE'])]
 expected={str(k).replace('\\','/').split('/')[-1]:h for k,h in protocol['sources'].items()}
 for path in paths:
  if sha(path)!=expected.get(path.name):raise RuntimeError(f'Source hash mismatch: {path}')
 methods=tuple(protocol['methods']);assert len(methods)==12 and set(methods)==set(NAMES)
 rows=[json.loads(l) for l in a.observations.read_text(encoding='utf-8-sig').splitlines() if l.strip()];assert len(rows)==protocol['frames'];rows=rows[:a.frames]
 pi_index=camera_index(a.pi); phone_index=camera_index(a.phone)
 for r in rows:
  for idx,key in ((pi_index,"frame"),(phone_index,"phone_frame")):
   if int(r[key]) not in idx or not idx[int(r[key])].is_file(): raise RuntimeError(f"Missing {key}: {r[key]}")
 obs=[]
 for r in rows:
  q=np.asarray([pt for curve in r['curves_world_m'] for pt in curve],float).reshape(-1,2);pos=complex(*r['position_m']);yaw=float(r['yaw_rad']);assert np.isfinite(q).all() and np.isfinite(pos) and np.isfinite(yaw)
  obs.append((r['frame'],q[:,0]+1j*q[:,1],pos,yaw))
 assert all(b['timestamp_ns']>r['timestamp_ns'] for r,b in zip(rows,rows[1:]))
 with (a.results/'scores.csv').open(newline='') as f: scores={(int(r['frame']),r['method']):r for r in csv.DictReader(f) if int(r['budget'])==a.budget}
 writer=None
 if not a.no_video:
  import imageio.v2 as imageio
  import imageio_ffmpeg
  imageio_ffmpeg.get_ffmpeg_exe()
 a.out.mkdir(parents=True,exist_ok=False);(a.out/'frames').mkdir()
 baseline.setup_budget(m,a.budget);c=SimpleNamespace(m=m);states={k:bytes(2) if k in ('distance','polyline') else v['EMPTY'] for k in methods};old=np.empty(0,complex)
 allp=np.concatenate([q for _,q,_,_ in obs]+[np.array([pos for _,_,pos,_ in obs])]);center=(allp.real.min()+allp.real.max())/2+1j*(allp.imag.min()+allp.imag.max())/2;half=max(np.ptp(allp.real),np.ptp(allp.imag),.1)*.6+.025
 eps=float(v['EPS']);cyan='#008ca8';orange='#d97706';gray='#9ca3af';dark='#172438'
 fig=plt.figure(figsize=(16,12),dpi=a.dpi); gs=fig.add_gridspec(4,10,height_ratios=[1.5,1,1,1],left=.025,right=.985,top=.92,bottom=.075,wspace=.35,hspace=.55); cameras=[fig.add_subplot(gs[0,:5]),fig.add_subplot(gs[0,5:])]; axs=[fig.add_subplot(gs[1+i//5,2*(i%5):2*(i%5)+2]) for i in range(15)]
 def panel(ax,title,z,q,pos,yaw,detail='',reference=False):
  ax.clear();ax.set_title(title,fontsize=11,fontweight='bold',color=dark,pad=5);ax.set_aspect('equal');ax.set_xlim(center.real-half,center.real+half);ax.set_ylim(center.imag-half,center.imag+half);ax.set_xticks([]);ax.set_yticks([])
  for s in ax.spines.values():s.set_color('#d4dce5')
  if len(z):
   near=cKDTree(np.c_[q.real,q.imag]).query(np.c_[z.real,z.imag])[0]<=eps if len(q) else np.zeros(len(z),bool)
   ax.scatter(z.real[~near],z.imag[~near],s=4,c=orange,linewidths=0);ax.scatter(z.real[near],z.imag[near],s=4,c=cyan,linewidths=0)
  ax.scatter([pos.real],[pos.imag],s=20,c=dark,marker='o',zorder=5)
  ax.text(.5,-.075,detail,transform=ax.transAxes,ha='center',va='top',fontsize=8,color=dark)
 def fmt(x):return f'{x:.2f}%' if np.isfinite(x) else 'N/A'
 try:
  if not a.no_video:writer=imageio.get_writer(str(a.out/'comparison.mp4'),fps=a.fps,codec='libx264',quality=8,macro_block_size=2)
  for i,(frame,q,pos,yaw) in enumerate(obs):
   r0=rows[i]; camera_panel(cameras[0],pi_index[int(frame)],f"Raspberry Pi camera | frame {frame}"); camera_panel(cameras[1],phone_index[int(r0['phone_frame'])],f"Overhead phone | frame {r0['phone_frame']} | pair difference {float(r0['pair_difference_ms']):.1f} ms"); scorer=v['FrameScores'](old,q);panel(axs[0],'Current observation',q,q,pos,yaw,f'{len(q)} points');panel(axs[1],'Observed-history reference',scorer.raw,q,pos,yaw,f'{len(scorer.raw)} unique points')
   metrics=[]
   for j,k in enumerate(methods):
    packet=v['run_update'](k,states[k],q,a.budget,baseline,c,pos,yaw);states[k]=packet;z=v['decode'](packet,k,m);f1,hr=scorer.score(packet,k,m);r=scores[(frame,k)]
    if len(packet)>a.budget or len(packet)!=int(r['bytes']) or not np.allclose([f1,hr],[float(r['F1']),float(r['history_recall'])],rtol=0,atol=1e-7,equal_nan=True):raise RuntimeError(f'Replay mismatch {frame} {k}')
    ms=float(r['ms']);metrics.append((k,f1,hr,len(packet),ms));panel(axs[j+2],NAMES[k],z,q,pos,yaw,f'F1 {fmt(f1)} | HR {fmt(hr)}\n{len(packet)}/{a.budget} B | {ms:.2f} ms')
    if k=='fourier_cost':
     for s in axs[j+2].spines.values():s.set_color(cyan);s.set_linewidth(2)
   old=scorer.raw;ax=axs[14];ax.clear();ax.axis('off');ax.set_title('Frame summary',fontweight='bold',fontsize=11)
   best=max(metrics,key=lambda t:t[1] if np.isfinite(t[1]) else -1);hrs=[t for t in metrics if np.isfinite(t[2])];small=min(metrics,key=lambda t:t[3]);fast=min(metrics,key=lambda t:t[4]);text=f'Best F1\n{NAMES[best[0]]}: {fmt(best[1])}\n\nBest HR\n'+(f'{NAMES[max(hrs,key=lambda t:t[2])[0]]}: {fmt(max(t[2] for t in hrs))}' if hrs else 'N/A')+f'\n\nSmallest packet\n{NAMES[small[0]]}: {small[3]} B\n\nFastest recorded update\n{NAMES[fast[0]]}: {fast[4]:.2f} ms'
   ax.text(.03,.97,text,va='top',fontsize=9,color=dark,transform=ax.transAxes)
   fig.suptitle(f'DREAMS WITHIN DREAMS  |  Physical Trial 05  |  {a.budget} B  |  Frame {i+1}/{len(obs)} (ID {frame})',fontsize=17,fontweight='bold',color=dark,y=.97)
   if i==0:fig.legend(handles=[Line2D([],[],marker='o',ls='',color=cyan,label='Within 2.5 cm of current observation'),Line2D([],[],marker='o',ls='',color=orange,label='Outside current support (not proof of provenance)'),Line2D([],[],marker='o',ls='',color=dark,label='Recorded robot position')],loc='lower center',bbox_to_anchor=(.5,.025),ncol=3,fontsize=9,frameon=False);fig.text(.5,.012,'Observed-history reference only, not independent ground truth. Latency from original benchmark. Fixed display scale uses sequence extent; no future geometry enters encoder.',ha='center',fontsize=8,color=dark)
   fig.canvas.draw();rgb=np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy();plt.imsave(a.out/'frames'/f'{i:05d}.png',rgb)
   if writer is not None:writer.append_data(rgb)
   print(f'{i+1}/{len(obs)} frame {frame} verified',flush=True)
 finally:
  if writer is not None:writer.close()
  plt.close(fig)
 (a.out/'metadata.json').write_text(json.dumps(dict(status='complete',frames=len(obs),budget=a.budget,fps=a.fps,methods=methods,scope=protocol['scope'],score_parity='all displayed F1, HR and bytes matched original scores',camera_folders={'pi':str(a.pi),'phone':str(a.phone)},camera_alignment='Recorded frame IDs from observations.jsonl; no independent synchronization validation',sources=protocol['sources']),indent=2));print('Complete:',a.out)
if __name__=='__main__':main()
