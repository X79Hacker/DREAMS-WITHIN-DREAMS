"""Six-panel observed-history plots. Run in Dreams-Within-Dreams beside V96b.
python dwd_v97poster.py --episode whban8 --frames 68 --budget 120 256 512
Add --failure for a frame illustrating an F1 loss at each budget, if any.
This exports figures and CSVs only. It never changes the frozen data or run.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
# The sealed loader tracks all imported dwd_* modules. Match the original
# runner's context without registering a new project dependency.
d = SimpleNamespace(**runpy.run_path(str(HERE / "dwd_v96b.py"), run_name="reference96"))
LABELS = {"distance":"Distance", "polyline":"Polyline", "quadratic_one":"Optimized quadratic Bézier",
          "bspline":"B-spline", "fourier_cost":"Cost-aware Fourier"}
PAIR = ("fourier_cost", "quadratic_one")
INK, GREY, CURRENT = "#10283b", "#8396aa", "#3155cd"
TEAL, AMBER, RED = "#007e83", "#d07500", "#c32639"

def example_loss(ref, budget, stop):
    """Median negative F1 gap among frames with history, using offline scores only."""
    candidates = []
    for i in range(stop):
        rows = [ref[budget,i,k] for k in PAIR]
        if not all(np.isfinite(float(r["history_recall"])) for r in rows):
            continue
        diff = float(rows[0]["F1"]) - float(rows[1]["F1"])
        if diff < -1e-9:
            candidates.append((diff, i))
    if not candidates:
        return None
    mid = np.median([x[0] for x in candidates])
    return min(candidates, key=lambda x: (abs(x[0] - mid), x[1]))[1]

def pct(x):
    return f"{x:.2f}%" if np.isfinite(x) else "n/a"

def draw(out, episode, budget, i, states, scores, pos, q, m, role, dpi):
    name = f"{episode.split('_')[-1]}_{budget}B_frame{i:04d}"
    clouds = {k:d.decode(p,k,m) for k,p in states.items()}
    raw = scores.raw
    z = np.concatenate([raw, np.array([pos]), *clouds.values()])
    x0,x1,y0,y1 = z.real.min(),z.real.max(),z.imag.min(),z.imag.max()
    pad = max(.1,.05*max(x1-x0,y1-y0))
    fig, ax = plt.subplots(2,3,figsize=(15,10.6))
    fig.subplots_adjust(top=.835, bottom=.11, left=.057, right=.978, hspace=.42, wspace=.22)
    fig.text(.05,.945, "Reconstructing observed road boundaries", color=INK, weight="bold", fontsize=23)
    fig.text(.05,.899, f"{episode.split('_')[-1]}   /   Frame {i}   /   {budget} B cap   /   {100*d.EPS:g} cm tolerance   /   {role}",
             fontsize=13, color=INK)
    def points(a, v, col, size):
        if len(v):
            a.scatter(v.real,v.imag,s=size,c=col,linewidths=0)
    rows=[]
    for a,k in zip(ax.flat,[None,*LABELS]):
        a.set_aspect("equal")
        a.set(xlim=(x0-pad,x1+pad),ylim=(y0-pad,y1+pad))
        a.set_axisbelow(True)
        a.grid(color="#e4ebf1",linewidth=.65)
        a.tick_params(labelsize=9, colors="#465766", length=2)
        for s in a.spines.values():
            s.set_color("#c7d3df")
        if k is None:
            title = "Observed geometry"
            label = "All observations through this frame"
            points(a, raw, GREY, 7)
            points(a, q, CURRENT, 9)
        else:
            title = LABELS[k]
            p=states[k]
            f1,hr=scores.score(p,k,m)
            label=f"{len(p)} B    F1 {pct(f1)}    HR {pct(hr)}"
            z=clouds[k]
            hit=d.FrameScores.hits(d.xy(z),scores.tree)
            missing=~d.FrameScores.hits(scores.x,d.cKDTree(d.xy(z)) if len(z) else None)
            points(a,raw,"#d5e0ea",5)
            points(a,z[hit],TEAL,8)
            points(a,z[~hit],RED,12)
            points(a,raw[missing],AMBER,10)
            rows.append(dict(episode=episode,budget=budget,frame=i,selection=role,method=k,
                             F1=f1,history_recall=hr,bytes=len(p),reference_points=len(raw),
                             missed=int(missing.sum()),unsupported=int((~hit).sum()),
                             packet_sha256=hashlib.sha256(p).hexdigest()))
        a.scatter([pos.real],[pos.imag],marker="^",s=62,c=INK,zorder=8)
        a.set_title(title,color=TEAL if k==PAIR[0] else INK,weight="bold",fontsize=14,pad=7)
        a.set_xlabel(label,color=INK,fontsize=11,labelpad=5)
    legend=[(GREY,"All observations"),(CURRENT,"Current"),(TEAL,"Matched"),(AMBER,"Missed reference"),
            (RED,"Unsupported"),(INK,"Robot position")]
    fig.legend(handles=[Line2D([],[],marker="^" if col==INK else "o",linestyle="",color=col,label=l,
                             markersize=8) for col,l in legend],loc="lower center",ncol=6,
               frameon=False,bbox_to_anchor=(.5,.038),fontsize=11,handletextpad=.25)
    fig.text(.5,.020,"World x and y in metres. HR is recall of earlier points beyond the current observation tolerance. Single frame only.",
             ha="center",color=INK,fontsize=11)
    for ext in ("pdf","png"):
        fig.savefig(out/(name+"."+ext),dpi=dpi,facecolor="white")
    plt.close(fig)
    print("Rendered",name,role,flush=True)
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episode",default="whban8")
    ap.add_argument("--budget",type=int,nargs="+",default=list(d.BUDGETS),choices=d.BUDGETS)
    ap.add_argument("--frames",type=int,nargs="+",help="Zero-based. Default frame 68 or the last eligible frame.")
    ap.add_argument("--reference",type=Path,default=HERE/"v96b_full_20261221_210829_376938")
    ap.add_argument("--manifest",type=Path,default=HERE/"v92a_exploratory_frozen/manifest.json")
    ap.add_argument("--dpi",type=int,default=300)
    ap.add_argument("--failure",action="store_true",help="Also show a typical negative F1 gap if present.")
    args=ap.parse_args()
    if len(set(args.budget))!=len(args.budget) or not 72<=args.dpi<=600:
        ap.error("Use distinct budgets and 72 to 600 dpi.")
    ctx=runpy.run_path(str(HERE/"dwd_v93a.py"),run_name="v94_context")
    ctx["configure"]()
    v,c,frozen,sha=ctx["_context"](args.manifest)
    found=[r for r in frozen["episodes"] if r["episode"].endswith(args.episode)]
    d.require(len(found)==1,"Episode suffix must match exactly once.")
    row=found[0]
    episode=row["episode"]
    inputs=[args.reference/s for s in ("protocol.json","frames.csv")]
    hashes={str(p):v.sha(p) for p in inputs}
    protocol=json.loads(inputs[0].read_text(encoding="utf-8"))
    d.require(protocol["status"]=="complete" and protocol["manifest_sha256"]==sha,"Reference mismatch.")
    d.require(episode in protocol["episodes"] and set(args.budget)<=set(protocol["budgets"]),"Episode or budget absent.")
    d.require(d.EPS==protocol["cutoff_m"],"Tolerance mismatch.")
    d.require(v.hash_tree(row["path"])==row["files"],"Episode changed.")
    e=v.load_episode(row,c)
    d.require(e.keys==row["windows"],"Window mismatch.")
    stop=max(k[0] for k in e.keys)
    if protocol.get("max_frames") is not None:
        stop=min(stop,protocol["max_frames"])
    frames=set(args.frames or [min(68,stop-1)])
    d.require(0<=min(frames)<=max(frames)<stop,f"Use frames 0 to {stop-1}.")
    checked=set(protocol["methods"])&set(LABELS)
    d.require(set(PAIR)<=checked,"Missing Fourier or quadratic control.")
    ref={}
    with inputs[1].open(newline="",encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["episode"]==episode and r["method"] in checked:
                key=int(r["budget"]),int(r["frame"]),r["method"]
                d.require(key not in ref,"Duplicate reference row.")
                ref[key]=r
    out=HERE/("v97poster_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir()
    rows=[]
    for b in args.budget:
        v.setup_budget(c.m,b)
        todo={i:"Selected example" for i in frames}
        if args.failure:
            j=example_loss(ref,b,stop)
            if j is None:
                print("No eligible negative F1 gap for",b,"bytes.")
            else:
                todo[j]="Typical Fourier loss vs. quadratic Bézier (selected by F1)"
        states={k:d.EMPTY if d.base(k) in d.CAP else bytes(2) for k in LABELS}
        old=d.ZERO
        for i in range(max(todo)+1):
            q=np.asarray(e.clouds[i],complex).reshape(-1)
            scores=d.FrameScores(old,q)
            for k,p in states.items():
                p=d.run_update(k,p,q,b,v,c,e.pos[i],e.yaw[i])
                d.require(len(p)<=b,"Packet exceeds cap.")
                states[k]=p
                if k in checked:
                    r=ref[b,i,k]
                    d.require(len(p)==int(r["bytes"]) and hashlib.sha256(p).hexdigest()==r["packet_sha256"],
                              f"Packet mismatch at {b} B frame {i} method {k}")
                    d.require(np.allclose(scores.score(p,k,c.m),[float(r["F1"]),float(r["history_recall"])],
                                          atol=1e-8,rtol=0,equal_nan=True),f"Score mismatch {b} {i} {k}")
            old=scores.raw
            if i in todo:
                rows.extend(draw(out,episode,b,i,states,scores,e.pos[i],q,c.m,todo[i],args.dpi))
    v.verify_files(frozen["protected_hashes"])
    v.verify_files(hashes)
    d.require(v.hash_tree(row["path"])==row["files"] and v.sha(args.manifest)==sha,"Input changed.")
    with (out/"examples.csv").open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=[*rows[0],"check"])
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(r,check="V96b packet and score matched" if r["method"] in checked else "replayed only"))
    print("Matched",sorted(checked)," | Replayed only",sorted(set(LABELS)-checked))
    print("PASS. Saved",out)

if __name__=="__main__":
    main()
