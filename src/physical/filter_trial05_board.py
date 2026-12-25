import json
import numpy as np
from pathlib import Path

root = Path(r"C:\DWD_Physical")
src = root / "processed_trial05_recovered"
dst = root / "processed_trial05_board"

dst.mkdir(exist_ok=False)

rows = [
    json.loads(l)
    for l in (src / "observations.jsonl").read_text().splitlines()
]

removed = 0
empty = 0

for row in rows:
    world = []
    local = []

    for wc, lc in zip(
        row["curves_world_m"],
        row["curves_local_m"],
        strict=True
    ):
        p = np.asarray(wc).reshape(-1, 2)
        q = np.asarray(lc).reshape(-1, 2)

        assert len(p) == len(q)

        valid = (
            (p[:, 0] >= 0) &
            (p[:, 0] <= 0.565) &
            (p[:, 1] >= 0) &
            (p[:, 1] <= 0.86)
        )

        removed += int((~valid).sum())

        indices = np.flatnonzero(valid)

        for run in np.split(
            indices,
            np.flatnonzero(np.diff(indices) > 1) + 1
        ):
            if len(run) >= 2:
                world.append(p[run].tolist())
                local.append(q[run].tolist())
            else:
                removed += len(run)

    row["curves_world_m"] = world
    row["curves_local_m"] = local
    row["board_constraint_applied"] = True

    if not world:
        empty += 1

with (dst / "observations.jsonl").open("w") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")

print("Observations preserved:", len(rows))
print("Geometry points removed:", removed)
print("Empty observations:", empty)
print("Saved:", dst)
