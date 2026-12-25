"""V51 preparation: read-only audit and proposed episode/group split.
No images are copied; no training or future observations are used as inputs.
Python standard library only. Run on the machine holding the extracted data.
"""
import argparse
import bisect
import csv
import hashlib
import json
import math
import os
import random
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOTS = ("world model", "world model1", "world model2", "world model4",
         "world model5", "world model6", "world model7", "world models",
         "world models3", "BEV model")
H = (.5, 1., 2., 3., 5.)
LAYERS = ("road", "paint", "curb", "marking", "boundary", "valid")


def jread(path):
    with path.open(encoding="utf-8-sig") as f:
        return json.load(f)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def num(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def name(s):
    return str(s or "").replace("\\", "/").rsplit("/", 1)[-1].casefold()


def local(ep, value):
    # Only inspect paths beneath this episode; old absolute image references
    # can be resolved by basename in images/.
    p = Path(str(value or "").replace("\\", "/"))
    if not p.parts or p.is_absolute() or ".." in p.parts or ":" in str(p):
        return ep / "__invalid_reference__"
    return ep / p


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                      ensure_ascii=True).encode()).hexdigest()


def discover(root):
    # Stop walking inside discovered episode directories.
    for base, dirs, files in os.walk(root):
        dirs.sort()
        if "data.csv" in files:
            yield Path(base)
            dirs[:] = []
        else:
            dirs[:] = [d for d in dirs if d not in
                       {"images", "depth", "visometra", "world_model", "__MACOSX"}]


def frame_set(path, native=False):
    counts = Counter()
    for r in rows(path):
        k = name(r.get("image_name") or r.get("image") or r.get("image_path")
                 or r.get("filename") or r.get("frame"))
        if not k:
            continue
        if native:
            if r.get("layer") != "original" or r.get("camera_edge_closure") != "0":
                continue
            u, v = num(r.get("u")), num(r.get("v"))
            if u is None or v is None or not (0 <= u <= 1 and 0 <= v <= 1):
                continue
        counts[k] += 1
    return {k for k, n in counts.items() if n >= (2 if native else 1)}


def windows(times, keys, allowed_anchor, allowed_target, history, stride, tol):
    # Timing/support candidates, not a guarantee that the final model loader
    # will accept the full sequence, or that future actions are available.
    out = Counter()
    if not times:
        return out
    last = -math.inf
    for i, t in enumerate(times):
        if t < times[0] + history - 1e-8 or t < last + stride - 1e-8:
            continue
        if keys[i] not in allowed_anchor:
            continue
        last = t
        for h in H:
            q = t + h
            k = bisect.bisect_left(times, q)
            js = [j for j in (k-1, k) if i < j < len(times)]
            if js:
                j = min(js, key=lambda j: abs(times[j]-q))
                if abs(times[j]-q) <= tol and keys[j] in allowed_target:
                    out[h] += 1
    return out


def audit(ep, source, digest, args):
    r = dict(source=source, episode=ep.name, path=str(ep.resolve()), sha256=digest,
             split="review", frames=0, duration_s=0, median_dt_s="", missing_rgb=0,
             timing_errors=0, native_outline_frames=0, legacy_outline_frames=0,
             legacy_fourier="", depth_files=0, native_bev_frames=0, bev_sync_errors=0,
             quality="unknown", terrain="unknown", family="", group="", group_keys="",
             status="review", notes="")
    for h in H:
        for a in ("outline", "bev_joint"):
            r[f"{a}_{h:g}s"] = 0
    notes = []
    ids = set()
    mpath = ep / "metadata.json"
    m = jread(mpath) if mpath.is_file() else {}
    track = m.get("environment", {}).get("track") or {}
    if not isinstance(track, dict):
        track = {}
    settings = (track.get("custom_library") or {}).get("settings", {})
    r["family"] = str(settings.get("id") or track.get("name") or track.get("id") or "")
    # Exact centreline across old/new exports, regardless of camera/marking changes.
    points = track.get("custom_points")
    if isinstance(points, list) and len(points) > 1:
        try:
            pts = [[round(float(x), 3) for x in p] for p in points]
            ids.add("centerline:" + fingerprint(min(pts, pts[::-1])))
        except (TypeError, ValueError):
            notes.append("invalid custom_points")
    elif track.get("id") not in (None, "", "custom"):
        ids.add("track:" + fingerprint([track.get("id"), track.get("seed")]))
    qpath = ep / "quality.json"
    quality = jread(qpath) if qpath.is_file() else {}
    if quality:
        r["quality"] = quality.get("status", "unknown")
        if quality.get("pass") is False:
            notes.append("simulator quality failed")
    data = [a for a in rows(ep / "data.csv") if a.get("image")]
    r["frames"] = len(data)
    ref = {}
    times, keys = [], []
    run_ids = set()
    frame_ids = set()
    z, tilt = [], []
    for a in data:
        k = name(a["image"])
        t = num(a.get("image_capture_sim_s"))
        if t is None:
            t = num(a.get("sim_time_s"))
        if k in ref or t is None or (times and t <= times[-1]):
            r["timing_errors"] += 1
            continue
        if a.get("frame_id"):
            if a["frame_id"] in frame_ids:
                r["timing_errors"] += 1
            frame_ids.add(a["frame_id"])
        if a.get("run_id"):
            run_ids.add(a["run_id"])
        if not local(ep, a["image"]).is_file() and not (ep / "images" / k).is_file():
            r["missing_rgb"] += 1
        ref[k] = (a, t)
        times.append(t)
        keys.append(k)
        v = num(a.get("gt_z_m"))
        if v is not None:
            z.append(v)
        for key in ("gt_pitch_deg", "gt_roll_deg"):
            v = num(a.get(key))
            if v is not None:
                tilt.append(abs(v))
    for run in run_ids:
        ids.add("run:" + run)
    if len(run_ids) > 1:
        notes.append("multiple run IDs")
    if len(times) > 1:
        r["duration_s"] = round(times[-1]-times[0], 4)
        r["median_dt_s"] = round(statistics.median(b-a for a,b in zip(times,times[1:])), 6)
    if z or tilt:
        r["terrain"] = "nonplanar" if ((z and max(z)-min(z) > .005)
                                      or (tilt and max(tilt) > 1.)) else "approximately_planar"
    native = ep / "depth/image-outlines.csv"
    native_set = frame_set(native, True) & ref.keys() if native.is_file() else set()
    r["native_outline_frames"] = len(native_set)
    legacy = ep / "visometra/fourier.csv"
    if not legacy.is_file() and (ep / "fourier.csv").is_file():
        legacy = ep / "fourier.csv"
    legacy_set = set()
    if legacy.is_file():
        r["legacy_fourier"] = str(legacy)
        legacy_set = frame_set(legacy) & ref.keys()
    r["legacy_outline_frames"] = len(legacy_set)
    if source != "BEV model" and not native_set:
        notes.append("legacy loader/annotation compatibility still needs verification")
    r["depth_files"] = sum(1 for _ in (ep / "depth/frames").glob("*.json"))
    if not r["depth_files"] and (ep / "depth/image-samples.csv").is_file():
        notes.append("depth sample CSV present, frame files absent")
    depth_ok = set()
    for k,(a,t) in ref.items():
        f = local(ep,a.get("patch_file"))
        if not f.is_file():
            f = ep / "depth/frames" / (name(a["image"]) + ".json")
        if f.is_file():
            depth_ok.add(k)
    bev = set()
    ipath = ep / "world_model/index.json"
    if ipath.is_file():
        idx = jread(ipath)
        seen = set()
        for b in idx.get("records", []):
            if b.get("layout_id"):
                ids.add("layout:" + str(b["layout_id"]))
            k = name(b.get("image"))
            if k in seen or k not in ref:
                r["bev_sync_errors"] += 1
                continue
            seen.add(k)
            a,t = ref[k]
            bt = num(b.get("capture_sim_s"))
            src = a.get("image_source_frame_index")
            src_match = (src in (None,"") or num(src) == num(b.get("source_frame_index")))
            if (bt is None or abs(bt-t) > 1e-5 or
                (a.get("frame_id") and a["frame_id"] != b.get("frame_id")) or
                (a.get("run_id") and a["run_id"] != b.get("run_id")) or not src_match or
                b.get("rgb_pixel_aligned") is not True or b.get("status") != "complete"):
                r["bev_sync_errors"] += 1
                continue
            prefix = local(ep, b.get("ego_prefix"))
            if not all((prefix / (layer+".pgm")).is_file() for layer in LAYERS):
                continue
            if not all(isinstance(b.get(key),list) and len(b[key])==16
                       for key in ("camera_world_matrix","camera_projection_matrix")):
                continue
            bev.add(k)
    r["native_bev_frames"] = len(bev)
    r["group_keys"] = "|".join(sorted(ids))
    outline = native_set or legacy_set
    wc = windows(times, keys, outline, outline, args.history, args.stride, args.tolerance)
    joint = windows(times, keys, native_set & depth_ok, native_set & bev,
                    args.history, args.stride, args.tolerance)
    for h in H:
        r[f"outline_{h:g}s"] = wc[h]
        r[f"bev_joint_{h:g}s"] = joint[h]
    bad = (not data or r["missing_rgb"] or r["timing_errors"] or
           len(run_ids)>1 or quality.get("pass") is False)
    if not bad:
        if source != "BEV model":
            r["status"] = "legacy_candidate"
        elif r["bev_sync_errors"]:
            notes.append("BEV sync errors")
        elif sum(joint.values()):
            r["status"] = "native_candidate"
        else:
            notes.append("no native joint timing/support candidates")
    r["notes"] = "; ".join(notes)
    return r, ids


def assign(entries, seed):
    # Transitive union: shared run, simulator layout ID or centreline.
    parent = list(range(len(entries)))
    def find(i):
        while parent[i]!=i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    by_key = {}
    for i,(r,ids) in enumerate(entries):
        for key in sorted(ids):
            if key in by_key:
                parent[find(i)] = find(by_key[key])
            else:
                by_key[key] = i
    groups = {}
    for i,(r,ids) in enumerate(entries):
        groups.setdefault(find(i), []).append((r,ids))
    candidates = []
    for group in groups.values():
        gid = fingerprint(sorted(r["sha256"] for r,_ in group))[:12]
        has_old = any(r["source"] != "BEV model" for r,_ in group)
        for r,ids in group:
            r["group"] = gid
            if r["status"] == "legacy_candidate":
                r["split"] = "train_legacy_candidate"
            elif r["status"] == "native_candidate":
                r["split"] = "train_native_candidate"
        # Holdout candidates need actual group identity, native 5 s windows,
        # and no known overlap with any historical episode, even review rows.
        native = [r for r,ids in group if r["status"] == "native_candidate"]
        if (not has_old and native and
            all(r["status"] == "native_candidate" and r["bev_joint_5s"]>0 and
                any(k.startswith(("layout:","centerline:","track:")) for k in ids)
                for r,ids in group)):
            candidates.append(native)
    random.Random(seed).shuffle(candidates)
    # Group-level balancing aims for 6 episodes per held-out split. Never
    # sacrifice the last native candidate group if that leaves no native train.
    total_train = sum(r["split"]=="train_native_candidate" for r,_ in entries)
    remaining = total_train
    counts = {"validation_candidate":0, "test_candidate":0}
    for group in candidates:
        label = min(counts, key=lambda k: counts[k])
        if counts[label] >= 6 or remaining <= len(group):
            continue
        for r in group:
            r["split"] = label
        counts[label] += len(group)
        remaining -= len(group)
    return len(groups)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("C:/"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--seed", type=int, default=51)
    ap.add_argument("--history", type=float, default=3.8)
    ap.add_argument("--stride", type=float, default=.5)
    ap.add_argument("--tolerance", type=float, default=.11)
    args = ap.parse_args()
    if args.history<0 or args.stride<=0 or args.tolerance<0:
        ap.error("Invalid timing parameters")
    out = args.out or Path("v51_prepare_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False)
    entries, duplicates, errors = [], [], []
    seen = {}
    present, missing = [], []
    for source in ROOTS:
        base = args.root / source
        if not base.is_dir():
            missing.append(source)
            print("MISSING",base,flush=True)
            continue
        present.append(source)
        for ep in discover(base):
            try:
                digest = hashlib.sha256((ep/"data.csv").read_bytes()).hexdigest()
                if digest in seen:
                    duplicates.append(dict(path=str(ep.resolve()),same_telemetry_as=seen[digest],sha256=digest))
                    continue
                seen[digest] = str(ep.resolve())
                entries.append(audit(ep,source,digest,args))
                print(len(entries),source,ep.name,entries[-1][0]["status"],flush=True)
            except Exception as e:
                errors.append(dict(path=str(ep.resolve()),error=f"{type(e).__name__}: {e}"))
                print("REVIEW",ep,e,flush=True)
    groups = assign(entries,args.seed)
    manifest = [r for r,_ in entries]
    def write_csv(path, data, fields):
        with path.open("w",encoding="utf-8-sig",newline="") as f:
            w = csv.DictWriter(f,fieldnames=fields)
            w.writeheader()
            w.writerows(data)
    if manifest:
        write_csv(out/"episodes.csv",manifest,list(manifest[0]))
    write_csv(out/"duplicates.csv",duplicates,["path","same_telemetry_as","sha256"])
    write_csv(out/"errors.csv",errors,["path","error"])
    summary = dict(unique_telemetry_hashes=len(seen),audited=len(entries),
                   duplicates=len(duplicates),errors=len(errors),groups=groups,
                   roots_present=present,roots_missing=missing,
                   splits=dict(Counter(r["split"] for r in manifest)),
                   history_s=args.history,stride_s=args.stride,tolerance_s=args.tolerance,
                   window_candidates={split:{f"{kind}_{h:g}s":sum(
                       r[f"{kind}_{h:g}s"] for r in manifest if r["split"]==split)
                       for kind in ("outline","bev_joint") for h in H}
                       for split in sorted({r["split"] for r in manifest})},
                   old_without_geometry_identity=sum(
                       r["source"]!="BEV model" and not any(
                           k.startswith(("layout:","centerline:","track:")) for k in ids)
                       for r,ids in entries),
                   note="Provisional splits only. Exact metadata matching cannot rule out near-duplicate layouts or prior exposure. Old labels require loader verification. No forecast scores. Freeze splits before training; reserve newly collected unseen layouts for final evaluation.")
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))
    print("Saved",out.resolve())
    if not manifest:
        raise SystemExit(1)

if __name__=="__main__":
    main()
