"""Read-only reconstruction replay. Run beside dwd_v96b.py.
Verifies every selected V96b packet against the completed run before plotting.
"""
import argparse, csv, hashlib, json, runpy
from pathlib import Path
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from types import SimpleNamespace
d = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parent / 'dwd_v96b.py'), run_name='reference96'))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episode", default="whban8")
    ap.add_argument("--budget", nargs="+", type=int, choices=d.BUDGETS, default=[120,256,512])
    ap.add_argument("--frames", nargs="+", type=int, default=None, help="Zero-based frame indices")
    ap.add_argument("--reference", type=Path, default=Path("v96b_full_20261221_210829_376938"))
    ap.add_argument("--manifest", type=Path, default=Path("v92a_exploratory_frozen/manifest.json"))
    ap.add_argument("--dpi", type=int, default=220)
    args=ap.parse_args()
    ctx=runpy.run_path(str(d.HERE/"dwd_v93a.py"),run_name="v94_context")
    ctx["configure"]()
    v,c,frozen,sha=ctx["_context"](args.manifest)
    rows=[r for r in frozen["episodes"] if r["episode"].endswith(args.episode)]
    d.require(len(rows)==1,"Episode suffix must match exactly one episode")
    row=rows[0]; episode=row["episode"]
    protocol=json.loads((args.reference/"protocol.json").read_text())
    d.require(protocol["status"]=="complete" and protocol["manifest_sha256"]==sha,"Reference mismatch")
    d.require(v.hash_tree(row["path"])==row["files"],"Input changed")
    e=v.load_episode(row,c)
    d.require(e.keys==row["windows"],"Window mismatch")
    stop=max(k[0] for k in e.keys)
    frames=sorted(set(args.frames if args.frames is not None else [stop//4,stop//2,stop-1]))
    d.require(frames and min(frames)>=0 and max(frames)<stop,"Frame outside evaluated prefix")
    methods=("distance","polyline","quadratic_one","cubic","bspline","fourier","fourier_one","fourier_two","fourier_qr","fourier_adaptive","fourier_cost")
    labels=("Distance","Polyline","Optimized quadratic Bezier","Cubic Bezier","B-spline","Original Fourier","Fourier One","Fourier Two","Fourier QR","Adaptive Fourier","Cost-aware Fourier")
    ref={}
    with (args.reference/"frames.csv").open(newline="",encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["episode"]==episode:
                ref[int(r["budget"]),int(r["frame"]),r["method"]]=r
    out=Path("v97viz_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir()
    for budget in args.budget:
        v.setup_budget(c.m,budget)
        states={k:d.EMPTY if d.base(k) in d.CAP else bytes(2) for k in methods}
        old=d.ZERO
        for i in range(max(frames)+1):
            q=np.asarray(e.clouds[i],complex).reshape(-1)
            scores=d.FrameScores(old,q)
            for k in methods:
                states[k]=d.run_update(k,states[k],q,budget,v,c,e.pos[i],e.yaw[i])
                d.require(len(states[k])<=budget,"Budget exceeded")
                if k in d.METHODS:
                    r=ref[budget,i,k]
                    d.require(hashlib.sha256(states[k]).hexdigest()==r["packet_sha256"],f"Packet drift {budget} {i} {k}")
                    f1,hr=scores.score(states[k],k,c.m)
                    d.require(np.allclose([f1,hr],[float(r["F1"]),float(r["history_recall"])],atol=1e-8,rtol=0,equal_nan=True),"Score drift")
            old=scores.raw
            if i not in frames: continue
            fig,axs=plt.subplots(3,4,figsize=(17,12),layout="constrained")
            raw=scores.raw
            decoded={k:d.decode(states[k],k,c.m) for k in methods}
            allz=np.concatenate([raw,np.asarray([e.pos[i]],complex)]+list(decoded.values()))
            pad=.15
            for ax in axs.flat:
                ax.set_aspect("equal")
                ax.set_xlim(allz.real.min()-pad,allz.real.max()+pad)
                ax.set_ylim(allz.imag.min()-pad,allz.imag.max()+pad)
                ax.set_xlabel("World x (m)"); ax.set_ylabel("World y (m)")
                ax.grid(alpha=.15)
                ax.scatter(e.pos[i].real,e.pos[i].imag,c="black",marker="^",s=35,zorder=5)
            ax=axs.flat[0]
            ax.scatter(raw.real,raw.imag,s=2,c="#94a3b8",label="Observed history")
            ax.scatter(q.real,q.imag,s=3,c="#d97706",label="Current observation")
            ax.set_title("Observed geometry (reference)")
            ax.legend(fontsize=8,loc="best")
            for ax,k,label in zip(list(axs.flat)[1:],methods,labels):
                z=decoded[k]
                f1,hr=scores.score(states[k],k,c.m)
                ax.scatter(raw.real,raw.imag,s=2,c="#cbd5e1")
                if len(z):
                    good=d.FrameScores.hits(d.xy(z),scores.tree)
                    ax.scatter(z.real[good],z.imag[good],s=3,c="#087f8c")
                    ax.scatter(z.real[~good],z.imag[~good],s=5,c="#dc2626")
                missed=~d.FrameScores.hits(scores.x,d.cKDTree(d.xy(z)) if len(z) else None)
                ax.scatter(raw.real[missed],raw.imag[missed],s=4,c="#d97706")
                r=ref.get((budget,i,k))
                timing=f" | {float(r['ms']):.2f} ms" if r else ""
                ax.set_title(f"{label}\\n{len(states[k])} B | F1 {f1:.2f}% | HR {hr:.2f}%{timing}",fontsize=10)
            fig.suptitle(f"DWD | {episode} | frame {i} | {budget} B cap\\nTeal: matched reconstruction; red: unsupported prediction; orange: missed reference (2.5 cm tolerance)",fontsize=15)
            fig.savefig(out/f"{args.episode}_{budget}B_frame{i:04d}.png",dpi=args.dpi)
            plt.close(fig)
            print(f"Saved {budget} B frame {i}",flush=True)
    v.verify_files(frozen["protected_hashes"])
    d.require(v.hash_tree(row["path"])==row["files"] and v.sha(args.manifest)==sha,"Input changed")
    print("PASS: selected V96b replay hashes and metrics matched. Saved",out.resolve())

if __name__=="__main__":
    main()
