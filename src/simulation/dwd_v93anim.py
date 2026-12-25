import argparse, sys
from pathlib import Path
import dwd_v93viz as viz
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, writers

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--episode",default="whban8")
    p.add_argument("--fps",type=int,default=10)
    p.add_argument("--stride",type=int,default=1)
    p.add_argument("--stop",type=int,default=10000)
    a=p.parse_args()
    if min(a.fps,a.stride,a.stop)<1: p.error("Positive values required")
    if not writers.is_available("ffmpeg"): p.error("Restart CMD or install FFmpeg")
    out=Path(f"DWD_{a.episode}_animation.mp4").resolve()
    if out.exists(): raise FileExistsError(out)
    tmp=out.with_suffix(".partial.mp4")
    writer=FFMpegWriter(fps=a.fps,codec="libx264",bitrate=3500,extra_args=["-pix_fmt","yuv420p","-preset","fast"])
    render0=viz.render
    save0=plt.Figure.savefig
    npz0=viz.np.savez_compressed
    started=False
    count=0
    def capture(fig,filename,*args,**kwargs):
        nonlocal started,count
        if Path(filename).suffix.lower()!=".png": return
        if not started:
            writer.setup(fig,str(tmp),dpi=100)
            started=True
        writer.fig=fig
        writer.grab_frame(facecolor="white")
        count+=1
        print(f"Video frame {count}",flush=True)
    def render(*args,**kwargs):
        plt.Figure.savefig=capture
        viz.np.savez_compressed=lambda *x,**y: None
        try: return render0(*args,**kwargs)
        finally:
            plt.Figure.savefig=save0
            viz.np.savez_compressed=npz0
    viz.render=render
    sys.argv=["dwd_v93viz.py","--episode",a.episode,"--anchors",*map(str,range(1,a.stop+1,a.stride))]
    try:
        viz.main()
    finally:
        viz.render=render0
        if started: writer.finish()
    if not count: raise RuntimeError("No frames generated")
    tmp.rename(out)
    print(f"Saved {count} frames: {out}")
if __name__=="__main__": main()
