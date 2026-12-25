"""Read-only V93a visual replay on frozen BEV3 episodes, 512 bytes.
Run beside the original project scripts. No training or dataset modification.
"""
import argparse, csv, json, time
from pathlib import Path
from datetime import datetime
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TOL=.025
COL=dict(reference="#aab4c0",recent="#16a34a",retained="#2563eb",
         missed="#dc2626",unsupported="#ea580c")
def dist(a,b):
    a=np.asarray(a,complex); b=np.asarray(b,complex)
    if not len(b): return np.full(len(a),np.inf)
    return cKDTree(np.c_[b.real,b.imag]).query(np.c_[a.real,a.imag])[0]
def classify(z,old,recent):
    hist=old[dist(old,recent)>TOL]
    raw=np.unique(np.r_[old,recent])
    dh=dist(hist,z); dz=dist(z,raw)
    supported=dz<=TOL
    current=supported & (dist(z,recent)<=TOL)
    return hist,dh,supported,current,dz
def dots(ax,z,color,size=3,alpha=1):
    ax.scatter(z.real,z.imag,s=size,c=color,alpha=alpha,linewidths=0)
def metrics(z,old,recent):
    hist,dh,support,current,dz=classify(z,old,recent)
    raw=np.unique(np.r_[old,recent])
    precision=float(support.mean()) if len(z) else 0.
    recall=float((dist(raw,z)<=TOL).mean()) if len(raw) else np.nan
    f=2*precision*recall/(precision+recall) if precision+recall>0 else 0.
    return dict(precision_pct=100*precision,recall_pct=100*recall,F1_pct=100*f,
        historical_recall_pct=100*float((dh<=TOL).mean()) if len(hist) else np.nan,
        missed_history_pct=100*float((dh>TOL).mean()) if len(hist) else np.nan,
        unsupported_pct=100*(1-precision) if len(z) else np.nan,
        p90_cm=100*float(np.percentile(dz,90)) if len(dz) and np.isfinite(dz).all() else np.nan)
def render(out, name, i, e, old, recent, decoded, states, timings, hashes):
    raw=np.unique(np.r_[old,recent])
    allz=np.r_[raw,*decoded.values(),e.pos[:i+1]]
    lo=np.array([allz.real.min(),allz.imag.min()])-.15
    hi=np.array([allz.real.max(),allz.imag.max()])+.15
    fig,axs=plt.subplots(2,3,figsize=(17,10))
    fig.subplots_adjust(left=.06,right=.98,bottom=.12,top=.87,wspace=.25,hspace=.34)
    fig.suptitle(f"DREAMS WITHIN DREAMS | {name}\nAnchor {i} | {e.t[i]:.2f} s | 512-byte memory | observed-history diagnostic",fontsize=15,fontweight="bold")
    def base(ax):
        ax.plot(e.pos[:i+1].real,e.pos[:i+1].imag,color="#475569",lw=.8,ls="--",alpha=.7)
        ax.scatter(e.pos[i].real,e.pos[i].imag,marker="^",c="#111827",s=45,zorder=8)
        ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),aspect="equal",xlabel="World x (m)",ylabel="World y (m)")
        ax.grid(alpha=.15)
    ax=axs.flat[0]; dots(ax,old,COL["reference"],4); dots(ax,recent,COL["recent"],5); base(ax)
    ax.set_title("A | All ingested observations",loc="left",fontweight="bold")
    rows=[]
    for ax,(method,z) in zip(axs.flat[1:5],decoded.items()):
        hist,dh,support,current,dz=classify(z,old,recent)
        dots(ax,raw,COL["reference"],3,.35)
        dots(ax,recent,COL["recent"],3,.35)
        dots(ax,hist[dh>TOL],COL["missed"],8)
        dots(ax,z[support & ~current],COL["retained"],5)
        dots(ax,z[current],COL["recent"],5)
        dots(ax,z[~support],COL["unsupported"],8)
        base(ax)
        m=metrics(z,old,recent)
        ax.set_title(f"{method} | {len(states[method])} B\nF1 {m['F1_pct']:.1f}% | history recall {m['historical_recall_pct']:.1f}%",loc="left",fontsize=10,fontweight="bold")
        rows.append(dict(episode=name,anchor=i,method=method,bytes=len(states[method]),
                         replay_update_ms=timings[method],**m))
    ax=axs.flat[5]
    z=decoded["V93a Fourier"]
    hist,dh,support,current,dz=classify(z,old,recent)
    dots(ax,raw,COL["reference"],4,.45)
    dots(ax,hist[dh>TOL],COL["missed"],12)
    dots(ax,z[~support],COL["unsupported"],12)
    base(ax)
    errors=np.r_[hist[dh>TOL],z[~support]]
    if len(errors):
        center=errors[0]
        ax.set_xlim(center.real-.3,center.real+.3);ax.set_ylim(center.imag-.3,center.imag+.3)
        ax.set_title("F | First error region (0.6 m zoom)",loc="left",fontsize=10)
    else: ax.set_title("F | No threshold violations",loc="left",fontsize=10)
    fig.legend(handles=[Line2D([],[],marker="o",linestyle="",color=c,label=k) for k,c in COL.items()],
               loc="lower center",ncol=5,bbox_to_anchor=(.5,.035))
    fig.text(.5,.012,"Recent = last ingested frame; history excludes points within 2.5 cm of recent. Sample-based diagnostic, not future-view benchmark F1.",ha="center",fontsize=9)
    stem=out/f"{name}_anchor_{i:05d}"
    fig.savefig(stem.with_suffix(".png"),dpi=240,facecolor="white")
    fig.savefig(stem.with_suffix(".svg"),facecolor="white")
    plt.close(fig)
    np.savez_compressed(stem.with_suffix(".npz"),old=old,recent=recent,trajectory=e.pos[:i+1],**decoded)
    print("Saved",stem.name,flush=True)
    return rows
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest",type=Path,default=Path("v92a_exploratory_frozen/manifest.json"))
    ap.add_argument("--reference",type=Path,default=Path("v93a_b512_20261221_153034_641511/frames.csv"))
    ap.add_argument("--episode",nargs="+",default=["mi3wxp","qwy1wx","gwgeti","whban8"])
    ap.add_argument("--anchors",nargs="+",type=int,default=[38,68,98])
    ap.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    if args.self_test:
        h,dh,s,c,d=classify(np.array([0j,2j,9j]),np.array([0j,1j]),np.array([2j]))
        assert np.array_equal(dh<=TOL,[True,False])
        assert np.array_equal(s,[True,True,False]) and np.array_equal(c,[False,True,False])
        print("Visualization classification PASS");return
    import dwd_v93a as r
    r.configure()
    v,c,frozen,sha=r._context(args.manifest)
    with args.reference.open(newline="",encoding="utf-8") as f:
        expected={(x["episode"],int(x["frame"])):x["packet_sha256"] for x in csv.DictReader(f)}
    rows=[x for x in frozen["episodes"] if any(x["episode"].endswith(k) for k in args.episode)]
    if not rows:raise ValueError("No matching frozen episodes")
    out=Path("v93viz_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    out.mkdir(exist_ok=False)
    results=[]
    for row in rows:
        name=row["episode"]
        r.check(v.hash_tree(row["path"])==row["files"],"Frozen files changed")
        e=v.load_episode(row,c)
        r.check(e.keys==row["windows"],"Window mismatch")
        anchors=sorted({i for i in args.anchors if 0<i<=max(k[0] for k in e.keys)})
        if not anchors:
            print("No valid anchors",name);continue
        states={"Distance":bytes(2),"Polyline":bytes(2),"Adaptive Fourier":bytes(6),"V93a Fourier":bytes(6)}
        history=[]
        for i in range(max(anchors)):
            q=np.asarray(e.clouds[i],complex).reshape(-1)
            r.check(np.isfinite(q).all(),"Invalid observation")
            timings={}
            for method in states:
                start=time.perf_counter_ns()
                if method=="V93a Fourier":p=r.fast_update(states[method],q,e.pos[i],e.yaw[i],True)
                else:p=v.packet_update(c,{"Distance":"distance","Polyline":"polyline","Adaptive Fourier":"adaptive"}[method],states[method],q,e.pos[i],e.yaw[i])
                timings[method]=(time.perf_counter_ns()-start)/1e6
                r.check(len(p)<=512,"Budget violation")
                states[method]=p
            r.check(r.digest(states["V93a Fourier"])==expected[(name,i)],"Prior V93a packet hash mismatch")
            if i+1 in anchors:
                old=np.unique(np.concatenate(history)) if history else np.empty(0,complex)
                decoded={k:v.decode(c,"distance" if k in ("Distance","Polyline") else "uncertain",p) for k,p in states.items()}
                results.extend(render(out,name,i+1,e,old,np.unique(q),decoded,states,timings,expected))
            history.append(q.copy())
        r.check(v.hash_tree(row["path"])==row["files"],"Dataset changed")
    if not results:raise ValueError("No figures produced")
    with (out/"visual_metrics.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    v.verify_files(frozen["protected_hashes"])
    r.check(v.sha(args.manifest)==sha,"Manifest changed")
    (out/"protocol.json").write_text(json.dumps(dict(scope="observed history diagnostic",budget=512,tolerance_m=TOL,manifest_sha256=sha,reference=str(args.reference),packet_hashes_verified=True),indent=2))
    print("Saved",out)
if __name__=="__main__":main()
