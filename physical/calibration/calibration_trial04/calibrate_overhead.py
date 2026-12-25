import cv2
import numpy as np
from pathlib import Path
from config import *

ROOT = Path(__file__).resolve().parent

img = cv2.imread(str(ROOT / "overhead.jpg"))

if img is None:
    raise RuntimeError("Calibration image not found")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

params = cv2.aruco.DetectorParameters()
params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

detector = cv2.aruco.ArucoDetector(dictionary, params)
corners, ids, _ = detector.detectMarkers(gray)

if ids is None:
    raise RuntimeError("No markers detected")

markers = {
    int(i): c.reshape(4, 2)
    for i, c in zip(ids.flatten(), corners)
}

missing = set(range(5)) - set(markers)

if missing:
    raise RuntimeError(f"Missing markers: {missing}")

def center(p):
    p = np.column_stack([p, np.ones(4)])
    a = np.cross(p[0], p[2])
    b = np.cross(p[1], p[3])
    c = np.cross(a, b)
    return c[:2] / c[2]

order = [1, 2, 3, 4]

image_points = np.float32([
    center(markers[i]) for i in order
])

world_points = np.float32([
    GROUND_MARKERS[i] for i in order
])

H = cv2.getPerspectiveTransform(
    image_points, world_points
)

def project(points):
    points = np.asarray(points, dtype=np.float32)
    return cv2.perspectiveTransform(
        points.reshape(-1, 1, 2), H
    ).reshape(-1, 2)

print("\nGROUND MARKER CHECK")

for i in order:
    p = project(markers[i])
    edges = np.linalg.norm(
        p - np.roll(p, -1, axis=0), axis=1
    )

    print(
        f"ID {i}: measured side lengths (cm):",
        np.round(edges * 100, 2)
    )

    print(
        "Mean side error (mm):",
        round(
            np.mean(np.abs(edges - GROUND_MARKER_SIZE))
            * 1000, 3
        )
    )

np.savez(
    ROOT / "overhead_ground_calibration.npz",
    H=H,
    image_points=image_points,
    world_points=world_points,
    image_size=np.array([
        img.shape[1], img.shape[0]
    ])
)

# Rectified overhead ground-plane image
# Scale: 1000 pixels per metre

scale = 1000

S = np.array([
    [scale, 0, 0],
    [0, -scale, BOARD_LENGTH * scale],
    [0, 0, 1]
], dtype=np.float64)

rectified = cv2.warpPerspective(
    img,
    S @ H,
    (
        round(BOARD_WIDTH * scale),
        round(BOARD_LENGTH * scale)
    )
)

cv2.imwrite(
    str(ROOT / "ground_rectified.jpg"),
    rectified
)

print("\nHomography matrix:")
print(H)

print("\nSaved:")
print("overhead_ground_calibration.npz")
print("ground_rectified.jpg")

print("\nGround calibration candidate completed.")
print("Robot height correction not yet applied.")
