import cv2
import numpy as np

points = np.loadtxt(
    "yellow_geometry.csv",
    delimiter=",",
    skiprows=1
).reshape(-1, 2)

scale = 1000
width = 600
height = 550

canvas = np.full(
    (height, width, 3), 255,
    dtype=np.uint8
)

origin_x = 300
origin_y = 500

# Grid: 5 cm intervals
for x in range(0, width, 50):
    cv2.line(canvas, (x, 0),
             (x, height), (225,225,225), 1)

for y in range(0, height, 50):
    cv2.line(canvas, (0, y),
             (width, y), (225,225,225), 1)

# Coordinate axes
cv2.line(canvas, (300, 0),
         (300, 500), (100,100,100), 2)

cv2.line(canvas, (0, 500),
         (600, 500), (100,100,100), 2)

# Plot measured geometry
for x, y in points:
    px = int(origin_x + x * scale)
    py = int(origin_y - y * scale)

    if 0 <= px < width and 0 <= py < height:
        cv2.circle(canvas, (px, py),
                   2, (0,180,0), -1)

# Camera ground origin
cv2.circle(canvas, (origin_x, origin_y),
           7, (0,0,255), -1)

cv2.putText(canvas, "Camera origin",
            (315, 520),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (0,0,255), 1)

# Original calibration rectangle
cv2.rectangle(
    canvas,
    (220, 247),
    (380, 297),
    (255,0,0), 2
)

cv2.putText(canvas, "Calibration region",
            (385, 275),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4, (255,0,0), 1)

cv2.imwrite("metric_geometry_map.jpg", canvas)

print("Geometry points:", len(points))
print("Grid spacing: 5 cm")
print("Saved metric_geometry_map.jpg")
