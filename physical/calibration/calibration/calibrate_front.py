import cv2
import numpy as np

img = cv2.imread("front_calibration_CDEF.jpg")

if img is None:
    raise RuntimeError("Image not found")

h, w = img.shape[:2]

if (w, h) != (1920, 1080):
    raise RuntimeError("Unexpected resolution")

# Order: C, D, E, F
image_points = np.array([
    [525.80, 382.94],
    [1546.86, 355.50],
    [440.98, 547.88],
    [1656.99, 521.70]
], dtype=np.float32)

# Ground coordinates in metres
ground_points = np.array([
    [-0.08, 0.253],
    [ 0.08, 0.253],
    [-0.08, 0.203],
    [ 0.08, 0.203]
], dtype=np.float32)

H = cv2.getPerspectiveTransform(
    image_points, ground_points
)

H_inv = np.linalg.inv(H)

projected = cv2.perspectiveTransform(
    image_points.reshape(-1, 1, 2), H
).reshape(-1, 2)

print("\nFRONT CAMERA CALIBRATION")
print("\nHomography:")
print(H)

print("\nProjected points (cm):")

for name, point in zip("CDEF", projected):
    print(name, np.round(point * 100, 3))

np.savez(
    "front_ground_calibration.npz",
    H=H,
    H_inv=H_inv,
    image_points=image_points,
    ground_points=ground_points,
    image_size=np.array([w, h])
)

for name, point in zip("CDEF", image_points):
    x, y = np.round(point).astype(int)

    cv2.circle(img, (x, y), 12, (0, 255, 0), 3)

    cv2.putText(
        img, name, (x+15, y-15),
        cv2.FONT_HERSHEY_SIMPLEX,
        1, (0, 255, 0), 2
    )

cv2.imwrite("front_calibration_detected.jpg", img)

print("\nSaved front_ground_calibration.npz")
print("Saved front_calibration_detected.jpg")
print("Preliminary calibration completed.")
