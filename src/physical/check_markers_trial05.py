import cv2
from pathlib import Path
from collections import Counter

root = Path(r"C:\DWD_Physical\phone_trial05")
detector = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
    cv2.aruco.DetectorParameters()
)

files = sorted(root.rglob("*.jpg"))
counts = Counter()
valid = []

for p in files:
    img = cv2.imread(str(p))
    if img is None:
        continue
    corners, ids, _ = detector.detectMarkers(img)
    found = set(ids.flatten().tolist()) if ids is not None else set()
    counts.update(found)
    if {1, 2, 3, 4}.issubset(found):
        valid.append(p.name)

print("Total images:", len(files))
print("Marker detections:", dict(counts))
print("All four ground markers visible:", len(valid))
print("First valid images:", valid[:15])
