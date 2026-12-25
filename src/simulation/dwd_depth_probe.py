"""Read-only initial-frame depth coverage audit for the existing DWD split.
Run from Dreams-Within-Dreams. No training, no future data, no checkpoint writes.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree


def reconstruct(coeff, samples=256):
    order = (coeff.shape[-2] - 1) // 2
    phase = 2 * np.pi * np.arange(-order, order + 1)[:, None] * np.arange(samples)[None, :] / samples
    z = (coeff[..., 0] + 1j * coeff[..., 1]) @ np.exp(1j * phase)
    return np.stack((z.real, z.imag), axis=-1)


def frame_probe(coeff, depth, valid, columns):
    ids = [columns.index(k) for k in ('image_x_continuous_px','image_y_continuous_px','z_depth_m')]
    x, y, z = depth[:, ids].T
    good = valid.astype(bool) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (z > 0)
    good &= (x >= 0) & (x <= 1920) & (y >= 0) & (y <= 1080)
    xy = np.stack((x[good], y[good]), axis=-1)
    curves = reconstruct(coeff)
    if not np.isfinite(curves).all():
        raise ValueError('Nonfinite reconstructed geometry')
    points = curves.reshape(-1, 2)
    inside = (points[:,0]>=0) & (points[:,0]<=1920) & (points[:,1]>=0) & (points[:,1]<=1080)
    distances = np.full(len(points), np.inf)
    if len(xy) and inside.any():
        distances[inside] = cKDTree(xy).query(points[inside], k=1)[0]
    distances = distances.reshape(len(coeff), -1)
    return dict(raw_samples=len(depth), valid_samples=int(good.sum()), contours=len(coeff),
                in_frame_points=int(inside.sum()), total_points=len(points),
                point_hits={str(r):int((distances<=r).sum()) for r in (16,32,64)},
                contour_hits={str(r):int((distances<=r).any(axis=1).sum()) for r in (16,32,64)},
                depth_percentiles_m=np.percentile(z[good],[0,10,50,90,100]).tolist() if good.any() else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,default=Path('results/dwd_residual_pilot_2000w'))
    p.add_argument('--train-sample',type=int,default=200,help='Evenly spaced subset of recorded train windows')
    p.add_argument('--out',type=Path,default=Path('results/dwd_depth_probe.json'))
    a=p.parse_args()
    if a.train_sample<1: p.error('--train-sample must be positive')
    windows=json.loads((a.experiment/'windows.json').read_text(encoding='utf-8'))
    root=Path('processed_data/native_v1')
    output={}
    for split in ('train','validation'):
        rows=windows[split]
        if split=='train' and len(rows)>a.train_sample:
            rows=[rows[i] for i in np.linspace(0,len(rows)-1,a.train_sample,dtype=int)]
        details=[]
        for ep,start in sorted(rows):
            folder=root/ep
            g=np.load(folder/'global_fourier.npy',mmap_mode='r'); go=np.load(folder/'global_offsets.npy',mmap_mode='r')
            d=np.load(folder/'depth_samples.npy',mmap_mode='r'); do=np.load(folder/'depth_offsets.npy',mmap_mode='r')
            v=np.load(folder/'depth_valid.npy',mmap_mode='r'); cols=json.loads((folder/'depth_columns.json').read_text(encoding='utf-8'))
            i,j=go[start:start+2]; k,l=do[start:start+2]
            record=frame_probe(g[i:j],d[k:l],v[k:l],cols)
            details.append(dict(episode=ep,start=start,**record))
        n=len(details); contours=sum(r['contours'] for r in details); points=sum(r['total_points'] for r in details)
        summary=dict(windows=n,episodes=len(set(r['episode'] for r in details)),contours=contours,
                     zero_valid_depth_frames=sum(r['valid_samples']==0 for r in details),
                     median_valid_samples=float(np.median([r['valid_samples'] for r in details])),
                     in_frame_point_fraction=sum(r['in_frame_points'] for r in details)/max(points,1),
                     point_coverage={str(k):sum(r['point_hits'][str(k)] for r in details)/max(points,1) for k in (16,32,64)},
                     contour_coverage={str(k):sum(r['contour_hits'][str(k)] for r in details)/max(contours,1) for k in (16,32,64)})
        print(split.upper()); print(json.dumps(summary,indent=2))
        output[split]=dict(summary=summary,frames=details)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(output,indent=2,allow_nan=False),encoding='utf-8')
    print('Saved:',a.out.resolve())

if __name__=='__main__': main()
