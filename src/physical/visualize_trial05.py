import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

root = Path(r"C:\DWD_Physical")
rows = [
    json.loads(l) for l in
    (root / "processed_trial05_recovered" /
     "observations.jsonl").read_text().splitlines()
]

fig, ax = plt.subplots(figsize=(9,11))

for i,r in enumerate(rows):
    for c in r["curves_world_m"]:
        p = np.asarray(c)*100
        ax.plot(p[:,0],p[:,1],
                color="#D4A017",alpha=0.22)

pos = np.array([r["position_m"] for r in rows])*100

ax.scatter(pos[:,0],pos[:,1],c=np.arange(len(pos)),
           cmap="viridis",s=22,label="Robot positions")

for i in range(0,len(rows),5):
    x,y = pos[i]
    yaw = rows[i]["yaw_rad"]
    ax.arrow(x,y,3*np.cos(yaw),3*np.sin(yaw),
             color="navy",head_width=1.2)

ax.scatter(*pos[0],color="green",s=80,label="Start")
ax.scatter(*pos[-1],color="red",s=80,label="End")

ax.plot([0,56.5,56.5,0,0],[0,0,86,86,0],
        "--",color="gray",label="Physical board")

ax.set_aspect("equal")
ax.set_xlabel("World X (cm)")
ax.set_ylabel("World Y (cm)")
ax.set_title("DREAMS WITHIN DREAMS\nPhysical Trial 05 - Observed Geometry")
ax.grid(alpha=0.2)
ax.legend()
plt.tight_layout()
plt.savefig(root/"trial05_geometry.png",dpi=300)
plt.show()



