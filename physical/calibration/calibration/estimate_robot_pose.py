import cv2
import numpy as np
from pathlib import Path
from config import *

ROOT = Path(__file__).resolve().parent

data = np.load(
    ROOT / "overhead_ground_calibration.npz"
)

H = data["H"]

img = cv2.imread(str(ROOT / "overhead.jpg"))

if img is None:
    raise RuntimeError("Image not found")

height, width = img.shape[:2]

if tuple(data["image_size"]) != (width, height):
    raise RuntimeError("Calibration resolution mismatch")

dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

params = cv2.aruco.DetectorParameters()
params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

detector = cv2.aruco.ArucoDetector(dictionary, params)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
corners, ids, _ = detector.detectMarkers(gray)

if ids is None or 0 not in ids.flatten():
    raise RuntimeError("Robot marker not detected")

markers = {
    int(i): c.reshape(4, 2)
    for i, c in zip(ids.flatten(), corners)
}

def project(points):
    points = np.asarray(points, dtype=np.float32)

    return cv2.perspectiveTransform(
        points.reshape(-1, 1, 2), H
    ).reshape(-1, 2)

# Approximate camera nadir:
# assumes nearly vertical camera and centred principal point.

camera_ground = project([
    [(width - 1) / 2, (height - 1) / 2]
])[0]

factor = (
    CAMERA_HEIGHT - ROBOT_MARKER_HEIGHT
) / CAMERA_HEIGHT

robot_ground = project(markers[0])

robot_corrected = (
    camera_ground
    + factor * (robot_ground - camera_ground)
)

robot_center = robot_corrected.mean(axis=0)

# Marker edges 0-1 face the robot front
# in the current mounting arrangement.
front = robot_corrected[[0, 1]].mean(axis=0)
rear = robot_corrected[[2, 3]].mean(axis=0)

direction = front - rear

yaw = np.degrees(
    np.arctan2(direction[1], direction[0])
)

edges = np.linalg.norm(
    robot_corrected
    - np.roll(robot_corrected, -1, axis=0),
    axis=1
)

print("\nROBOT POSE ESTIMATION")

print("Camera ground centre (cm):",
      np.round(camera_ground * 100, 3))

print("Elevation correction factor:",
      round(factor, 6))

print("Robot X (cm):",
      round(float(robot_center[0] * 100), 3))

print("Robot Y (cm):",
      round(float(robot_center[1] * 100), 3))

print("Robot yaw (degrees):",
      round(float(yaw), 3))

print("Corrected marker sides (cm):",
      np.round(edges * 100, 3))

print("Expected marker side: 10 cm")

print("Mean side error (mm):",
      round(float(
          np.mean(np.abs(edges - ROBOT_MARKER_SIZE))
          * 1000
      ), 3))

np.savez(
    ROOT / "robot_pose_initial.npz",
    center=robot_center,
    yaw_deg=yaw,
    corners=robot_corrected,
    camera_ground=camera_ground,
    correction_factor=factor
)

print("\nSaved robot_pose_initial.npz")
print("Preliminary pose estimate completed.")
