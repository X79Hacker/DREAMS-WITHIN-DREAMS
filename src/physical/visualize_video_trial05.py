import json
import csv
import sys
import runpy
import cv2
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(r"C:\DWD_Physical")
SRC = Path(r"C:\Dreams-Within-Dreams\dwd_v96b.py")

BUDGET = 48
FPS = 4

sys.path.insert(0, str(SRC.parent))
v = runpy.run_path(str(SRC), run_name="physical_video")

rows = [
    json.loads(l) for l in
    (ROOT / "processed_trial05_board" /
     "observations.jsonl").read_text().splitlines()
]

methods = {
    "quadratic": "Quadratic",
    "fourier_one": "Single Fourier",
    "fourier_adaptive": "Adaptive Fourier",
    "fourier_cost": "Cost-aware Fourier"
}

colors = {
    "quadratic": "#64748b",
    "fourier_one": "#2563eb",
    "fourier_adaptive": "#9333ea",
    "fourier_cost": "#059669"
}

phone_dir = ROOT / "phone_trial05"
pi_dir = ROOT / "pi_trial05"

def frame_index(folder):
    with (folder / "frames.csv").open() as f:
        return {
            int(r["frame"]): r["file"]
            for r in csv.DictReader(f)
        }

phone_index = frame_index(phone_dir)
pi_index = frame_index(pi_dir)

def load_image(folder, index, frame):
    path = folder / index[int(frame)]
    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"Cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

states = {k: v["EMPTY"] for k in methods}
old = np.empty(0, dtype=complex)
trajectory = []

output = ROOT / f"DWD_Trial05_B{BUDGET}.mp4"

fig = plt.figure(figsize=(16, 9), dpi=120)
fig.patch.set_facecolor("#f8fafc")

writer = cv2.VideoWriter(
    str(output),
    cv2.VideoWriter_fourcc(*"mp4v"),
    FPS,
    (1920, 1080)
)

if not writer.isOpened():
    raise RuntimeError("Video writer failed to open")

try:
    for i, r in enumerate(rows):

        points = np.asarray([
            p for curve in r["curves_world_m"]
            for p in curve
        ], dtype=float).reshape(-1, 2)

        q = points[:, 0] + 1j * points[:, 1]

        trajectory.append(r["position_m"])
        traj = np.asarray(trajectory) * 100

        scores = v["FrameScores"](old, q)

        for k in methods:
            states[k] = v["run_update"](
                k, states[k], q, BUDGET
            )
            assert len(states[k]) <= BUDGET

        fig.clear()

        fig.suptitle(
            "DREAMS WITHIN DREAMS",
            fontsize=24,
            fontweight="bold",
            y=0.975
        )

        fig.text(
            0.5, 0.932,
            "Adaptive Geometric Memory for Embodied Intelligence",
            ha="center", fontsize=14
        )

        gs = fig.add_gridspec(
            2, 4,
            left=0.045, right=0.98,
            top=0.88, bottom=0.09,
            hspace=0.30, wspace=0.25,
            height_ratios=[1, 1.2]
        )

        ax = fig.add_subplot(gs[0, :2])
        ax.imshow(load_image(
            phone_dir, phone_index, r["phone_frame"]
        ))
        ax.set_title("External localization camera")
        ax.axis("off")

        ax = fig.add_subplot(gs[0, 2:])
        ax.imshow(load_image(
            pi_dir, pi_index, r["frame"]
        ))
        ax.set_title("Robot onboard camera")
        ax.axis("off")

        for j, (k, name) in enumerate(methods.items()):

            ax = fig.add_subplot(gs[1, j])

            packet = states[k]

            z = np.asarray(
                v["decode"](packet, k, None)
            ).reshape(-1)

            f1, hr = scores.score(packet, k, None)

            ax.scatter(
                old.real * 100,
                old.imag * 100,
                s=5, c="#d1d5db", alpha=0.5
            )

            ax.scatter(
                q.real * 100,
                q.imag * 100,
                s=8, c="#eab308"
            )

            ax.scatter(
                z.real * 100,
                z.imag * 100,
                s=15, c=colors[k]
            )

            ax.plot(
                traj[:, 0], traj[:, 1],
                color="#2563eb",
                linewidth=1, alpha=0.7
            )

            ax.scatter(
                traj[-1, 0], traj[-1, 1],
                s=45, c="#dc2626", zorder=10
            )

            ax.add_patch(Rectangle(
                (0, 0), 56.5, 86,
                fill=False, linestyle="--",
                edgecolor="#94a3b8"
            ))

            ax.set_xlim(-4, 60.5)
            ax.set_ylim(-4, 90)
            ax.set_aspect("equal")
            ax.grid(alpha=0.15)

            ax.set_xlabel("X (cm)")

            if j == 0:
                ax.set_ylabel("Y (cm)")

            hr_text = (
                f"{hr:.2f}%"
                if np.isfinite(hr) else "N/A"
            )

            ax.set_title(
                f"{name}\n"
                f"{len(packet)}/{BUDGET} B | "
                f"F1 {f1:.2f}%\n"
                f"Historical recall {hr_text}",
                fontsize=11,
                color=colors[k],
                fontweight="bold"
            )

        fig.text(
            0.5, 0.055,
            "Grey: observed history | Yellow: current observation | "
            "Colored points: decoded memory | Blue: trajectory",
            ha="center", fontsize=10
        )

        fig.text(
            0.5, 0.028,
            f"Trial 05 | Observation {i+1}/{len(rows)} | "
            f"Pi frame {r['frame']} | "
            f"Current geometry: {len(q)} points | "
            "Preliminary offline evaluation",
            ha="center", fontsize=10
        )

        fig.canvas.draw()

        rgb = np.asarray(
            fig.canvas.buffer_rgba()
        )[:, :, :3]

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        writer.write(bgr)

        old = scores.raw

        if (i + 1) % 10 == 0:
            print(f"Rendered {i+1}/{len(rows)}")

finally:
    writer.release()
    plt.close(fig)

print("VIDEO SAVED:", output)
print("Observations:", len(rows))
print("Playback duration:", len(rows) / FPS, "seconds")
