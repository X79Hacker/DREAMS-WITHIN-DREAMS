"""Stream the original DWD V93 visualization to one MP4 (no frame files).

Place beside dwd_v93viz.py in Dreams-Within-Dreams and run from that folder.
The frozen manifest, model, and reference packet hashes are checked by the
unchanged visualizer, which is executed as __main__, not imported.
"""
import argparse
from datetime import datetime
from pathlib import Path
import os
import re
import runpy
import shutil
import subprocess
import sys
import uuid


def stream(args, viz_path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    import numpy as np

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg not found. Reopen CMD after installation.")
    out = Path(args.output or
               f"DWD_{args.episode}_animation_{datetime.now():%Y%m%d_%H%M%S_%f}.mp4").resolve()
    if out.suffix.lower() != ".mp4":
        raise ValueError("Output must end with .mp4")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.{uuid.uuid4().hex}.partial.mp4")
    save0, npz0, argv0 = Figure.savefig, np.savez_compressed, sys.argv
    process = None
    size = None
    count = 0

    def is_anchor(path):
        if not isinstance(path, (str, bytes, os.PathLike)):
            return False
        path = Path(os.fsdecode(path))
        return (path.parent.name.startswith("v93viz_")
                and re.search(r"_anchor_\d+$", path.stem) is not None)

    def capture(fig, filename, *a, **kw):
        nonlocal process, size, count
        if not is_anchor(filename):
            return save0(fig, filename, *a, **kw)
        suffix = Path(filename).suffix.lower()
        if suffix == ".svg":
            return
        if suffix != ".png":
            return save0(fig, filename, *a, **kw)
        fig.set_dpi(args.dpi)
        fig.set_facecolor("white")
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        if process is None:
            size = (w, h)
            cmd = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
                "-n", "-f", "rawvideo", "-pixel_format", "rgba",
                "-video_size", f"{w}x{h}", "-framerate", str(args.fps),
                "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast",
                "-crf", "20", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp),
            ]
            process = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        if (w, h) != size:
            raise RuntimeError("Figure dimensions changed during video")
        try:
            process.stdin.write(memoryview(fig.canvas.buffer_rgba()).cast("B"))
        except BrokenPipeError as exc:
            raise RuntimeError("FFmpeg stopped while encoding") from exc
        count += 1
        print(f"Video frame {count}", flush=True)

    def no_anchor_npz(filename, *a, **kw):
        if not is_anchor(filename):
            return npz0(filename, *a, **kw)

    try:
        Figure.savefig = capture
        np.savez_compressed = no_anchor_npz
        sys.argv = [str(viz_path), "--episode", args.episode,
                    "--anchors", *map(str, range(args.start, args.stop + 1, args.stride))]
        if args.manifest:
            sys.argv.extend(["--manifest", args.manifest])
        if args.reference:
            sys.argv.extend(["--reference", args.reference])
        # Essential: importing as dwd_v93viz adds an unexpected protected module.
        # run_path preserves all original integrity checks.
        runpy.run_path(str(viz_path), run_name="__main__")
        if process is None or not count:
            raise RuntimeError("Visualizer generated no frames")
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("FFmpeg encoding failed")
        if not tmp.is_file() or tmp.stat().st_size == 0:
            raise RuntimeError("FFmpeg did not produce a video")
        if out.exists():
            raise FileExistsError(out)
        tmp.rename(out)
        print(f"Saved {count} frames ({count / args.fps:.2f} s): {out}")
        return out
    finally:
        Figure.savefig = save0
        np.savez_compressed = npz0
        sys.argv = argv0
        if process is not None and process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if process is not None and process.stdin and not process.stdin.closed:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
        if tmp.exists():
            tmp.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episode", default="whban8")
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--stop", type=int, default=10000)
    p.add_argument("--dpi", type=int, default=100)
    p.add_argument("--output")
    p.add_argument("--manifest")
    p.add_argument("--reference")
    a = p.parse_args()
    if min(a.fps, a.start, a.stride, a.stop, a.dpi) < 1 or a.stop < a.start:
        p.error("Use positive settings and stop >= start")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.episode):
        p.error("Use an episode suffix, e.g. whban8")
    viz_path = Path(__file__).resolve().with_name("dwd_v93viz.py")
    if not viz_path.is_file():
        p.error("Place this script beside dwd_v93viz.py")
    if "dwd_v93viz" in sys.modules:
        p.error("Run this script directly in a fresh Python process")
    stream(a, viz_path)


if __name__ == "__main__":
    main()
