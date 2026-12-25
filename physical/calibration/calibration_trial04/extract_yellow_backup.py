import cv2
import numpy as np

img = cv2.imread("front_calibration_CDEF.jpg")

if img is None:
    raise RuntimeError("Image not found")

data = np.load("front_ground_calibration.npz")
H = data["H"]

h, w = img.shape[:2]

if tuple(data["image_size"]) != (w, h):
    raise RuntimeError("Resolution mismatch")

# Convert RGB image to HSV
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# Initial yellow segmentation thresholds
lower = np.array([15, 65, 65])
upper = np.array([40, 255, 255])

mask = cv2.inRange(hsv, lower, upper)

kernel = np.ones((5, 5), np.uint8)

mask = cv2.morphologyEx(
    mask, cv2.MORPH_OPEN, kernel
)

mask = cv2.morphologyEx(
    mask, cv2.MORPH_CLOSE, kernel
)

contours, _ = cv2.findContours(
    mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_NONE
)

overlay = img.copy()
all_points = []

for contour in contours:

    if cv2.contourArea(contour) < 300:
        continue

    cv2.drawContours(
        overlay, [contour], -1, (0,255,0), 3
    )

    pixels = contour.reshape(-1, 2).astype(
        np.float32
    )

    ground = cv2.perspectiveTransform(
        pixels.reshape(-1, 1, 2), H
    ).reshape(-1, 2)

    # Restrict to preliminary calibrated region
    valid = (
        np.isfinite(ground).all(axis=1)
        & (ground[:, 1] >= 0.203)
        & (ground[:, 1] <= 0.253)
        & (np.abs(ground[:, 0]) <= 0.08)
    )

    all_points.extend(ground[valid])

points = np.asarray(all_points).reshape(-1, 2)

np.savetxt(
    "yellow_geometry.csv",
    points,
    delimiter=",",
    header="x_m,y_m",
    comments=""
)

cv2.imwrite("yellow_mask.jpg", mask)
cv2.imwrite("yellow_overlay.jpg", overlay)

print("\nYELLOW BOUNDARY EXTRACTION")
print("Detected contours:", len(contours))
print("Yellow pixels:", cv2.countNonZero(mask))
print("Points inside calibrated region:", len(points))

if len(points):
    print("X range (cm):",
          points[:,0].min()*100,
          points[:,0].max()*100)

    print("Y range (cm):",
          points[:,1].min()*100,
          points[:,1].max()*100)

print("\nSaved yellow_mask.jpg")
print("Saved yellow_overlay.jpg")
print("Saved yellow_geometry.csv")
