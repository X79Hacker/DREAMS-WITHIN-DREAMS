import json
import numpy as np
from pathlib import Path

path = Path(r"C:\DWD_Physical\processed_trial05_recovered\observations.jsonl")

rows = [json.loads(l) for l in path.read_text().splitlines()]

total_points = 0
outside_points = 0
affected_frames = 0

print("Total observations:", len(rows))
print("-" * 65)

for x in rows:
    p = np.asarray([
        p for c in x["curves_world_m"] for p in c
    ]).reshape(-1, 2)

    if not len(p):
        continue

    bad = (
        (p[:, 0] < 0) |
        (p[:, 0] > 0.565) |
        (p[:, 1] < 0) |
        (p[:, 1] > 0.86)
    )

    total_points += len(p)
    outside_points += int(bad.sum())

    if bad.any():
        affected_frames += 1

        print(
            "Pi frame:", x["frame"],
            "| Phone frame:", x["phone_frame"],
            "| Outside:", bad.sum(),
            "| Total:", len(p),
            "| Max Y cm:", round(p[:, 1].max()*100, 2)
        )

print("-" * 65)
print("Affected observations:", affected_frames)
print("Total geometry points:", total_points)
print("Outside-board points:", outside_points)

if total_points:
    print("Outside percentage:",
          round(100*outside_points/total_points, 3))
