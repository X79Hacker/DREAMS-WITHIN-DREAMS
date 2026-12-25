import cv2
import numpy as np
import json
from pathlib import Path
from process_episode import detector, center, project, readrows

root = Path(r"C:\DWD_Physical")
cfg = json.loads(Path("config.json").read_text())
det = detector()
marker_ids = [1, 3, 4]

def collect(trial, start, end):
    phone = root / f"phone_trial{trial}"
    samples = []
    size = None

    for row in readrows(phone / "frames.csv"):
        frame = int(row["frame"])
        if not start <= frame <= end:
            continue

        img = cv2.imread(str(phone / row["file"]))
        if img is None:
            continue

        size = (img.shape[1], img.shape[0])

        corners, ids, _ = det.detectMarkers(
            cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        )

        if ids is None:
            continue

        markers = {
            int(i): c.reshape(4, 2)
            for i, c in zip(ids.ravel(), corners)
        }

        if all(i in markers for i in marker_ids):
            samples.append(
                np.stack([markers[i] for i in marker_ids])
            )

    if len(samples) < 5:
        raise RuntimeError(
            f"Trial {trial}: insufficient calibration frames"
        )

    return np.asarray(samples), size

old, size04 = collect("04", 62, 146)
new, size05 = collect("05", 100, 150)
check, check_size = collect("05", 260, 320)

old_cal = np.load(
    root / "calibration_trial04" /
    "overhead_ground_calibration.npz"
)

if tuple(old_cal["image_size"]) != size04:
    raise RuntimeError("Reference resolution mismatch")

if size04 != size05 or size05 != check_size:
    raise RuntimeError("Camera resolution mismatch")

H04 = old_cal["H"]

old_corners = np.median(old, axis=0)
new_corners = np.median(new, axis=0)

src = new_corners.reshape(-1, 2)
dst = project(old_corners.reshape(-1, 2), H04)

H05, _ = cv2.findHomography(
    src.astype(np.float64),
    dst.astype(np.float64),
    method=0
)

if H05 is None or not np.isfinite(H05).all():
    raise RuntimeError("Homography estimation failed")

world_centers = np.array([
    cfg["ground_markers"][str(i)]
    for i in marker_ids
])

def residuals(samples, H):
    return np.array([
        np.linalg.norm(
            project(
                np.array([center(c) for c in sample]),
                H
            ) - world_centers,
            axis=1
        )
        for sample in samples
    ]) * 1000

before = residuals(check, H04)
after = residuals(check, H05)

print("Reference frames:", len(old))
print("Calibration frames:", len(new))
print("Separate check frames:", len(check))
print("Marker IDs:", marker_ids)
print("Before median residuals mm:",
      np.median(before, axis=0))
print("After median residuals mm:",
      np.median(after, axis=0))
print("After maximum residual mm:", after.max())

if not np.isfinite(after).all() or after.max() > 15:
    raise RuntimeError("Calibration check failed")

if np.median(after) >= np.median(before):
    raise RuntimeError("Calibration did not improve")

out = root / "calibration_trial05" / \
      "overhead_ground_calibration.npz"

np.savez(
    out,
    H=H05,
    image_points=src,
    world_points=dst,
    image_size=np.array(size05)
)

print("Trial 05 calibration saved:", out)
