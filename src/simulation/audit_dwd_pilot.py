"""Read-only audit of the existing DWD pilot checkpoint. Run from project root.
Writes diagnostics to a NEW results folder. No training or checkpoint changes.
"""
import argparse
import json
from pathlib import Path
import math
import numpy as np
import torch

THRESHOLDS = (0.10, 0.25, 0.50, 0.65, 0.75, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99)


def distances(curves, truth, chunk=512):
    """For each slot, mean squared distance to truth and truth-to-slot minima."""
    s, k, _ = curves.shape
    flat = curves.reshape(-1, 2)
    forward, backward = [], []
    # Chunk by entire contours (at least one) to bound temporary matrix size.
    group = max(1, chunk // k)
    for i in range(0, s, group):
        a = flat[i*k:min(i+group,s)*k]
        d = torch.cdist(a.float(), truth.float()).square()
        d = d.reshape(-1, k, len(truth))
        forward.append(d.min(dim=2).values.mean(dim=1))
        backward.append(d.min(dim=1).values)
    return torch.cat(forward), torch.cat(backward)


def set_error(forward, backward, ids):
    if ids.numel() == 0:
        return math.hypot(1920, 1080)
    return ((forward[ids].mean() + backward[ids].min(dim=0).values.mean()) / 2).sqrt().item()


def summarize(rows, key, nkey=None):
    values = [r[key] for r in rows if r.get(key) is not None]
    result = {'shape_px': float(np.mean(values)) if values else None,
              'geometry_frames': len(values)}
    if nkey:
        dif = np.array([r[nkey] - r['true_count'] for r in rows])
        result.update(count_mae=float(np.abs(dif).mean()),
                      count_bias=float(dif.mean()),
                      mean_pred_count=float(np.mean([r[nkey] for r in rows])),
                      overpredict_fraction=float((dif > 0).mean()),
                      underpredict_fraction=float((dif < 0).mean()),
                      zero_prediction_fraction=float(np.mean([r[nkey] == 0 for r in rows])))
    return result


def self_test():
    a = torch.tensor([[[0., 0.], [1., 0.]], [[10., 0.], [11., 0.]]])
    truth = a[0]
    f, b = distances(a, truth, chunk=2)
    assert abs(set_error(f, b, torch.tensor([0]))) < 1e-5
    assert set_error(f, b, torch.tensor([1])) > 8
    assert set_error(f, b, torch.tensor([0, 1])) > 0
    assert set_error(f, b, torch.tensor([], dtype=torch.long)) > 2000
    print('Synthetic distance checks passed.')


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='checkpoints/dwd_pilot_measured_100w_best.pt')
    parser.add_argument('--val-windows', type=int, default=44)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    import train_pilot as pilot
    from tqdm import tqdm
    import matplotlib.pyplot as plt
    device = torch.device(args.device)
    pilot.DEVICE = device
    pilot.seed_everything()
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    cls = pilot.ScaledFourierDream if ckpt['scaling'] == 'measured' else pilot.FourierDream
    model = cls(slots=ckpt['slots'], latent_dim=ckpt['latent_dim'], order=ckpt['order']).to(device)
    model.load_state_dict(ckpt['model'], strict=True)
    model.eval()
    criterion = pilot.FourierLoss(order=ckpt['order'], samples=256).to(device)
    data = pilot.PilotDataset('validation', args.val_windows)
    rows, example = [], []
    for i in tqdm(range(len(data)), desc='Auditing validation windows'):
        sample = data[i]
        pred = model(sample['rgb'][None].to(device), sample['actions'][None].to(device), sample['dt'][None].to(device))
        initial = criterion.reconstruct(sample['initial_geometry'].to(device).float()/1920)*1920
        for t, target in enumerate(sample['targets']):
            truth = criterion.reconstruct(target['global_fourier'].to(device).float()/1920)*1920
            curves = criterion.reconstruct(pred['coefficients'][0,t])*1920
            prob = pred['presence'][0,t].float().sigmoid()
            n = len(truth)
            top = prob.argsort(descending=True)[:min(n,len(prob))]
            row = {'window': i, 'episode':sample['episode'], 'start_frame':sample['start_frame'],
                   'step':t+1, 'true_count':n, 'initial_count':len(initial),
                   'probabilities':prob.cpu().tolist(), 'persistence_px':None,
                   'top_count_px':None, 'best_single_slot_px':None, 'best_single_slot_probability':None}
            if n:
                f,b = distances(curves, truth.reshape(-1,2))
                row['top_count_px'] = set_error(f,b,top)
                row['persistence_px'] = pilot.chamfer_pixels(initial.reshape(-1,2), truth.reshape(-1,2))
                if n == 1:
                    errors = ((f + b.mean(dim=1))/2).sqrt()
                    best = int(errors.argmin().item())
                    row['best_single_slot_px'] = float(errors[best].item())
                    row['best_single_slot_probability'] = float(prob[best].item())
            for th in THRESHOLDS:
                ids = (prob >= th).nonzero().flatten()
                row[f'count_{th}'] = len(ids)
                row[f'error_{th}'] = set_error(f,b,ids) if n else None
            rows.append(row)
            if i == 0 and t in (0,4,9):
                example.append((t+1, truth.cpu().numpy(), initial.cpu().numpy(), curves[prob>=0.5].cpu().numpy(), curves[top].cpu().numpy()))
    metrics = {'checkpoint_epoch':ckpt['epoch'], 'windows':len(data), 'frames':len(rows),
               'empty_target_frames':sum(r['true_count']==0 for r in rows),
               'capacity_exceeded_frames':sum(r['true_count']>ckpt['slots'] for r in rows),
               'mean_true_count':float(np.mean([r['true_count'] for r in rows])),
               'persistence':summarize(rows,'persistence_px','initial_count'),
               'thresholds':{str(th):summarize(rows,f'error_{th}',f'count_{th}') for th in THRESHOLDS},
               'oracle_true_count_top_confidence':summarize(rows,'top_count_px'),
               'oracle_best_single_slot':summarize(rows,'best_single_slot_px'),
               'single_contour_subset':{}, 'by_step':{}}
    single = [r for r in rows if r['true_count']==1]
    if single:
        metrics['single_contour_subset'] = {'frames':len(single),
            'persistence':summarize(single,'persistence_px','initial_count'),
            'threshold_0.5':summarize(single,'error_0.5','count_0.5'),
            'oracle_top_one':summarize(single,'top_count_px'),
            'oracle_best_one':summarize(single,'best_single_slot_px'),
            'mean_best_slot_probability':float(np.mean([r['best_single_slot_probability'] for r in single]))}
    for step in range(1,pilot.HORIZON+1):
        subset = [r for r in rows if r['step']==step]
        metrics['by_step'][str(step)] = {'persistence':summarize(subset,'persistence_px','initial_count'),
            'threshold_0.5':summarize(subset,'error_0.5','count_0.5'),
            'oracle_top_count':summarize(subset,'top_count_px')}
    out = Path('results/dwd_pilot_checkpoint_audit')
    out.mkdir(parents=True, exist_ok=True)
    (out/'summary.json').write_text(json.dumps(metrics,indent=2,allow_nan=False),encoding='utf-8')
    (out/'frame_details.json').write_text(json.dumps(rows,allow_nan=False),encoding='utf-8')
    fig, axes = plt.subplots(4,3,figsize=(16,13),layout='constrained')
    for j,(step,*groups) in enumerate(example):
        for k,(group,label) in enumerate(zip(groups,['Truth','Persistence','Threshold 0.5','Oracle top true count'])):
            ax=axes[k,j]
            for curve in group: ax.plot(curve[:,0],curve[:,1],color='black',linewidth=1)
            ax.set_title(f'{label} | Step {step} | {len(group)} contours')
            ax.set_xlim(0,1920); ax.set_ylim(1080,0); ax.set_aspect('equal',adjustable='box')
    fig.savefig(out/'oracle_comparison.png',dpi=150); plt.close(fig)
    print(f'\nCheckpoint epoch: {ckpt["epoch"]} | Windows: {len(data)} | Frames: {len(rows)}')
    print(f'Mean true count: {metrics["mean_true_count"]:.3f}')
    print('Threshold | Shape px | Count MAE | Count bias')
    for th,m in metrics['thresholds'].items():
        print(f'{th:>9} | {m["shape_px"]:8.2f} | {m["count_mae"]:9.3f} | {m["count_bias"]:+10.3f}')
    print('Persistence:',metrics['persistence'])
    print('Oracle count:',metrics['oracle_true_count_top_confidence'])
    print('Single contour subset:',metrics['single_contour_subset'])
    print('Saved to:',out.resolve())


if __name__ == '__main__':
    main()
