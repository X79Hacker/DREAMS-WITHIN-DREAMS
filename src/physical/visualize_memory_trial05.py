import json
import runpy
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pathlib import Path

root = Path(r"C:\DWD_Physical")
src = Path(r"C:\Dreams-Within-Dreams\dwd_v96b.py")

sys.path.insert(0, str(src.parent))
v = runpy.run_path(str(src), run_name="physical_v96b")

rows = [
    json.loads(l) for l in
    (root / "processed_trial05_board" /
     "observations.jsonl").read_text().splitlines()
]

methods = {
    "quadratic": "Quadratic",
    "fourier_one": "Single Fourier",
    "fourier_adaptive": "Adaptive Fourier",
    "fourier_cost": "Cost-aware Fourier"
}

out = root / "trial05_memory_visuals"
out.mkdir(exist_ok=True)

for budget in [32,48,120,256]:

    states = {k:v["EMPTY"] for k in methods}
    old = np.empty(0,complex)

    for i,r in enumerate(rows):

        q = np.array([
            p for c in r["curves_world_m"] for p in c
        ],float).reshape(-1,2)

        q = q[:,0] + 1j*q[:,1]

        for k in methods:
            states[k] = v["run_update"](
                k,states[k],q,budget
            )
            assert len(states[k]) <= budget

        scores = v["FrameScores"](old,q)

        if r["frame"] in [224,538,778,1034,1394,1544]:

            fig,axes = plt.subplots(
                2,2,figsize=(12,14),
                sharex=True,sharey=True
            )

            for ax,k in zip(axes.flat,methods):

                packet = states[k]
                z = np.asarray(
                    v["decode"](packet,k,None)
                ).reshape(-1)

                f1,hr = scores.score(packet,k,None)

                ax.scatter(
                    old.real*100,old.imag*100,
                    s=4,c="lightgray",
                    label="Observed history"
                )

                ax.scatter(
                    q.real*100,q.imag*100,
                    s=7,c="#D4A017",
                    label="Current observation"
                )

                ax.scatter(
                    z.real*100,z.imag*100,
                    s=12,c="#008C72",
                    label="Decoded memory"
                )

                pos = np.array([
                    a["position_m"] for a in rows[:i+1]
                ])*100

                ax.scatter(
                    pos[:,0],pos[:,1],
                    s=12,c="royalblue",
                    label="Robot trajectory"
                )

                ax.scatter(
                    *pos[-1],s=60,c="red"
                )

                ax.plot(
                    [0,56.5,56.5,0,0],
                    [0,0,86,86,0],
                    "--",c="gray",alpha=.5
                )

                ax.set_title(
                    f"{methods[k]}\n"
                    f"{len(packet)}/{budget} B | "
                    f"F1 {f1:.2f}% | HR {hr:.2f}%"
                )

                ax.set_aspect("equal")
                ax.set_xlabel("World X (cm)")
                ax.set_ylabel("World Y (cm)")
                ax.grid(alpha=.15)

            axes.flat[0].legend(fontsize=8)

            fig.suptitle(
                "DREAMS WITHIN DREAMS\n"
                f"Physical Trial 05 | Frame {r['frame']} | "
                f"Budget {budget} bytes",
                fontsize=16
            )

            fig.tight_layout()

            path = out / f"frame_{r['frame']}_B{budget}.png"

            fig.savefig(path,dpi=300)
            plt.close(fig)

            print("Saved:",path)

        old = scores.raw

print("Visualization completed.")


