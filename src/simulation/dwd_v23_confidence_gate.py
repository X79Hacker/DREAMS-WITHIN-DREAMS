"""V23: train a small confidence gate between frozen V21 and V22D forecasts.

Run from the existing Dreams-Within-Dreams project directory. Uses the original
V21 train/validation split and existing cached V19C/V21 data. It does not train
the image decoder, V21 memory, or V22D motion models.
"""
import argparse, hashlib, json, os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import default_collate
from scipy.spatial import cKDTree

import dwd_v19a as audit
import dwd_v17_future_warp as warp
import dwd_v19c as v19
import dwd_v21 as v21
import dwd_v22c as motion
import dwd_v22d as v22d


def load_state(path):
    return torch.load(path, map_location='cpu', weights_only=True)


class ConfidenceGate(nn.Module):
    """Spatially choose how much of the odometry forecast to add to V21."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(9, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 24, 3, padding=1), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 1, 1),
        )
        # Start conservatively: initially keep nearly all of the V21 forecast.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -2.0)

    def forward(self, base, odometry, batch):
        b, k, _, h, w = base.shape
        small = tuple(batch[5].shape[-2:])
        sh, sw = small
        a = F.interpolate(base.flatten(0, 1), size=small, mode='bilinear', align_corners=False)
        m = F.interpolate(odometry.flatten(0, 1), size=small, mode='bilinear', align_corners=False)
        valid = batch[5].to(base.device).float().flatten(0, 1)
        seq = batch[-1]['aligned'].to(base.device).float()
        # History occupancy cues are averaged/maxed at the native 180x320 grid,
        # then reduced to the 45x80 geometry grid used by the motion warp.
        hist_mean = seq.mean(1).flatten(0, 1).unsqueeze(1)
        hist_recent = seq[:, -1].flatten(0, 1).unsqueeze(1)
        hist_mean = F.adaptive_avg_pool2d(hist_mean, small)
        hist_recent = F.adaptive_max_pool2d(hist_recent, small)
        delta = m - a
        onehot = torch.eye(k, device=base.device, dtype=base.dtype)
        onehot = onehot[None, :, :, None, None].expand(b, -1, -1, sh, sw).flatten(0, 1)
        features = torch.cat([a, m, delta, valid, hist_mean, hist_recent, onehot], dim=1)
        alpha = torch.sigmoid(self.net(features))
        alpha = F.interpolate(alpha, size=base.shape[-2:], mode='bilinear', align_corners=False)
        alpha = alpha.reshape(b, k, 1, h, w)
        return base + alpha * (odometry - base), alpha


def predict(ds, indices, mode, device, baseline, memory):
    ds.mode = mode
    batch = default_collate([ds[int(i)] for i in indices])
    with torch.no_grad():
        logits = v21.forward(batch, device, baseline, memory, 'ordered')
    return batch, logits


def paired_batch(ds, indices, device, baseline, memory):
    base_batch, base = predict(ds, indices, 'original', device, baseline, memory)
    _, odometry = predict(ds, indices, 'odometry', device, baseline, memory)
    return base_batch, base, odometry


def score_logits(ds, predictions, outdir):
    """Same HD-reference F1/Chamfer metrics used by the V21/V22D reports."""
    rows = []
    for mode, dataset_logits in predictions.items():
        for batch, logits in dataset_logits:
            pred = (logits[:, :, 0] > 0).cpu().numpy()
            for bi, (ei, wi) in enumerate(zip(batch[0].tolist(), batch[1].tolist())):
                ep = ds.episodes[ei]
                for k, frame in enumerate(ep['future'][wi]):
                    ref = ep[f'ref{frame}']
                    if not len(ref):
                        continue
                    tree = cKDTree(ref)
                    metrics = audit.measure(pred[bi, k], ref, tree)
                    rows.append(dict(model=mode, episode=ep['name'], window=int(wi),
                                     frame=int(frame), horizon_s=float(warp.HORIZONS[k]), **metrics))
    df = pd.DataFrame(rows)
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / 'windows.csv', index=False)
    cols = ['f1_24', 'f1_12', 'precision_24', 'coverage_24', 'chamfer_hd_px', 'gap95_hd_px']
    episode = df.groupby(['model', 'episode', 'horizon_s'])[cols].mean()
    episode.to_csv(outdir / 'episodes.csv')
    means = episode.groupby(['model', 'horizon_s']).mean()
    return episode, means


def eval_split(ds, batch_size, gate, device, baseline, memory, outdir=None):
    collected = {'v21': [], 'v22d_odometry': [], 'v23_gate': []}
    gate.eval()
    for start in range(0, len(ds), batch_size):
        ids = range(start, min(start + batch_size, len(ds)))
        batch, base, odom = paired_batch(ds, ids, device, baseline, memory)
        fused, _ = gate(base, odom, batch)
        collected['v21'].append((batch, base.detach().cpu()))
        collected['v22d_odometry'].append((batch, odom.detach().cpu()))
        collected['v23_gate'].append((batch, fused.detach().cpu()))
    ep, means = score_logits(ds, collected, outdir or Path('.'))
    return ep, means


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v21-run', type=Path, default=Path('v21_20261215_131828_243803'))
    ap.add_argument('--motion-run', type=Path, default=Path('v22c_20261215_141420_884980'))
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        ap.error('epochs and batch size must be positive')

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    v21cfg = motion.config(args.v21_run)
    run = Path(v21cfg['v19c_run'])
    run_cfg = motion.config(run)
    v17 = Path(run_cfg['source_run'])
    cfg17 = motion.config(v17)
    cfg16 = motion.config(Path(cfg17['v16_run']))
    raw = (Path(cfg16['v14']) / 'run_metadata.json').read_bytes()
    meta = json.loads(raw)
    control_bytes = (Path(cfg16['v15_run']) / 'control.pt').read_bytes()
    if warp.digest(control_bytes) != cfg16['control_sha256']:
        raise ValueError('V15 control checkpoint changed')
    source = Path(cfg16['cache']) / warp.digest(control_bytes + raw + b'v16a')[:16]
    features = Path(cfg17['cache']) / cfg17['feature_key']
    split = pd.read_csv(v17 / 'episode_split.csv')
    if set(split.split) != {'train', 'validation'}:
        raise ValueError('Expected the original train/validation development split')
    if split.telemetry_sha256.duplicated().any():
        raise ValueError('Duplicate episode signatures in split')

    base_state = load_state(run / 'last.pt')
    memory_state = load_state(args.v21_run / 'last.pt')
    motion_state = load_state(args.motion_run / 'last.pt')
    baseline = v19.Decoder().to(device).eval()
    baseline.load_state_dict(base_state['models']['direct320'])
    baseline.requires_grad_(False)
    memory = v21.Memory().to(device).eval()
    memory.load_state_dict(memory_state['heads']['ordered'])
    memory.requires_grad_(False)
    motion_nets = {}
    for key in ('commands', 'odometry'):
        state = motion_state['models'][key]
        net = motion.Motion(state['cal'].numpy())
        net.load_state_dict(state)
        motion_nets[key] = net.to(device).eval()
        motion_nets[key].requires_grad_(False)
    if Path(motion_state['source_run']).resolve() != run.resolve():
        raise ValueError('V22C and V21 use different V19C decoders')

    output = Path('v23_confidence_gate_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True)
    (output / 'config.json').write_text(json.dumps(vars(args), default=str, indent=2))
    print('Output', output.resolve(), '| device', device, flush=True)

    cache = Path('dataset_cache/v19c_01') / cfg17['feature_key']
    readers = dict(audit.V.discover([Path(root) for root in meta['training_roots']]))
    sets = {name: v22d.Study() for name in ('train', 'validation')}
    jobs = []
    for row in split.itertuples(index=False):
        jobs.append((row, sets[row.split]))
    for n, (row, ds) in enumerate(jobs, 1):
        print(f'Preparing {row.split} {n}/{len(jobs)} {Path(row.episode).name}', flush=True)
        old = source / row.telemetry_sha256
        feature_folder = features / row.telemetry_sha256
        if not (old / 'data.npz').is_file() or not (feature_folder / 'inputs.npz').is_file():
            raise FileNotFoundError('Required V21 cache missing: ' + str(old) + ' or ' + str(feature_folder))
        v22d.prepare(ds, row, old, feature_folder, cache, readers[row.episode], meta,
                     motion_nets, device)
    train, val = sets['train'], sets['validation']
    if len(train) != meta['train_windows'] or len(val) != meta['validation_windows']:
        raise ValueError('Prepared window counts differ from the saved split')
    print(f'Train windows {len(train)} | validation windows {len(val)}', flush=True)

    gate = ConfidenceGate().to(device)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=8e-4, weight_decay=1e-4)
    loss_fn = v19.warp.v16.v11.hybrid_loss
    rng = np.random.default_rng(args.seed)
    best_score = -float('inf')
    history = []
    for epoch in range(1, args.epochs + 1):
        gate.train()
        order = rng.permutation(len(train))
        losses = []
        for start in range(0, len(train), args.batch_size):
            ids = order[start:start + args.batch_size]
            batch, base, odom = paired_batch(train, ids, device, baseline, memory)
            target = batch[-1]['direct320'][2].to(device).float().unsqueeze(2)
            fused, alpha = gate(base, odom, batch)
            loss = loss_fn(fused, target) + 0.002 * alpha.mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite V23 loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(gate.parameters(), 2.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if (start // args.batch_size + 1) % 250 == 0 or start + args.batch_size >= len(train):
                print(f'Epoch {epoch}/{args.epochs} batch {min(start+args.batch_size,len(train))}/{len(train)}', flush=True)

        # Validation is only used to select the gate checkpoint; the test/new-track
        # folders must remain untouched until the design is frozen.
        val_ep, val_means = eval_split(val, args.batch_size, gate, device, baseline, memory,
                                       output / f'epoch_{epoch:02d}_validation')
        score = float(val_means.loc[('v23_gate', 1.0), 'f1_24'])
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_f1_24_1s=score))
        print(f'Epoch {epoch}/{args.epochs} loss {np.mean(losses):.5f} | validation F1@1s {score:.5f} | best {max(best_score,score):.5f}', flush=True)
        state = dict(epoch=epoch, history=history, gate=gate.state_dict(),
                     v21_run=str(args.v21_run), motion_run=str(args.motion_run))
        torch.save(state, output / 'last.pt')
        if score > best_score:
            best_score = score
            torch.save(state, output / 'best.pt')

    # Re-evaluate the chosen checkpoint and make paired, episode-level comparisons.
    selected = load_state(output / 'best.pt')
    gate.load_state_dict(selected['gate'])
    ep, means = eval_split(val, args.batch_size, gate, device, baseline, memory, output / 'selected_validation')
    means.to_csv(output / 'means.csv')
    report = []
    for method in ('v22d_odometry', 'v21'):
        diff = ep.loc['v23_gate'] - ep.loc[method]
        for horizon, group in diff.groupby(level='horizon_s'):
            x = group.f1_24.to_numpy()
            boots = np.random.default_rng(args.seed).choice(x, (10000, len(x))).mean(1)
            report.append(dict(reference=method, horizon_s=horizon, episodes=len(group),
                               f1_24_gain=x.mean(), ci_low=np.quantile(boots, .025),
                               ci_high=np.quantile(boots, .975), wins=int((x > 0).sum()),
                               f1_12_gain=group.f1_12.mean(),
                               chamfer_reduction_px=-group.chamfer_hd_px.mean()))
    paired = pd.DataFrame(report)
    paired.to_csv(output / 'paired.csv', index=False)
    print('Selected validation means | descriptive, development only')
    print(means.round(5).to_string())
    print('V23 paired gains | positive F1 gain / chamfer reduction favor V23')
    print(paired.round(5).to_string(index=False))
    print('Best checkpoint', (output / 'best.pt').resolve())
    print('Output', output.resolve())


if __name__ == '__main__':
    main()
