import cv2
import numpy as np
import json
from pathlib import Path
from process_episode import detector, center, project, readrows

root = Path(r"C:\DWD_Physical")
phone = root / "phone_trial04"
cal = root / "calibration_trial04"

cfg = json.loads(Path("config.json").read_text())
rows = readrows(phone / "frames.csv")
det = detector()
samples = []

for row in rows:
    if not 62 <= int(row["frame"]) <= 146:
        continue

    img = cv2.imread(str(phone / row["file"]))
    if img is None:
        continue

    corners, ids, _ = det.detectMarkers(
        cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    )

    if ids is None:
        continue

    markers = {
        int(i): c.reshape(4, 2)
        for i, c in zip(ids.ravel(), corners)
    }

    if all(i in markers for i in [1,2,3,4]):
        samples.append([
            center(markers[i]) for i in [1,2,3,4]
        ])

if len(samples) < 5:
    raise RuntimeError("Insufficient calibration frames")

samples = np.asarray(samples)
src = np.median(samples, axis=0).astype(np.float32)

dst = np.array([
    cfg["ground_markers"][str(i)]
    for i in [1,2,3,4]
], dtype=np.float32)

H = cv2.getPerspectiveTransform(src, dst)

errors = np.array([
    np.linalg.norm(project(p,H)-dst,axis=1)
    for p in samples
]) * 1000

if not np.isfinite(errors).all() or errors.max() > 15:
    raise RuntimeError("Calibration consistency check failed")

np.savez(
    cal / "overhead_ground_calibration.npz",
    H=H,
    image_points=src,
    world_points=dst,
    image_size=np.array([img.shape[1],img.shape[0]])
)

print("Calibration frames:",len(samples))
print("Median residuals mm:",np.median(errors,axis=0))
print("Maximum residual mm:",errors.max())
print("Trial 04 calibration saved.")
