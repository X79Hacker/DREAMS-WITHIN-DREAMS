"""V24: noise-augmented fine-tuning of frozen V22D's odometry predictor.

The image decoder and boundary-memory head stay frozen. Only the V22C
odometry-motion GRU is fine-tuned, with noise on past simulator odometry rates.
The original validation split selects the motion checkpoint; an optional unseen
root is evaluated once at the end.

Example:
  python dwd_v24_noise_robust_motion.py "C:\\world model6" --v21-run "C:\\Dreams-Within-Dreams\\v21_20261215_131828_243803" --motion-run "C:\\Dreams-Within-Dreams\\v22c_20261215_141420_884980"
"""
import argparse, hashlib, json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from scipy.spatial import cKDTree

import dwd_v19a as audit
import dwd_v17_future_warp as warp
import dwd_v19c as v19
import dwd_v21 as v21
import dwd_v22c as motion
import dwd_v22d as v22d


BASE_SPEED_NOISE = .02                 # m/s, per historical odometry sample
BASE_YAW_RATE_NOISE = np.deg2rad(1.)   # rad/s, per historical odometry sample
MAX_NOISE_MULTIPLIER = 5.0


def add_noise(p, generator, maximum=MAX_NOISE_MULTIPLIER):
    """Per-example Gaussian rate perturbation; zero-padded history stays zero."""
    result = p.clone()
    b, t, _ = p.shape
    severity = torch.rand((b, 1, 1), device=p.device, generator=generator) * maximum
    eps = torch.randn((b, t, 2), device=p.device, generator=generator)
    scale = torch.tensor([BASE_SPEED_NOISE, BASE_YAW_RATE_NOISE], device=p.device)
    active = (p[:, :, 5] > 0).unsqueeze(-1)
    result[:, :, 3:5] += eps * severity * scale * active
    return result


def pose_loss(pred, target):
    err = pred - target
    yaw = torch.atan2(torch.sin(err[:, :, 2]), torch.cos(err[:, :, 2]))
    normalized = torch.cat([err[:, :, :2] / .05, yaw[:, :, None] / np.deg2rad(3.)], dim=-1)
    return F.smooth_l1_loss(normalized, torch.zeros_like(normalized))


def pose_validation(net, examples, device, seed):
    net.eval()
    clean_losses, noisy_losses = [], []
    clean_pos, noisy_pos, clean_yaw, noisy_yaw = [], [], [], []
    generator = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        for start in range(0, len(examples), 128):
            p, c, idx, y = motion.batch(examples[start:start+128], device)
            for inputs, losses, pos_list, yaw_list in (
                (p, clean_losses, clean_pos, clean_yaw),
                (add_noise(p, generator), noisy_losses, noisy_pos, noisy_yaw)):
                pred = net(inputs, c, idx, 'odometry')
                losses.append(float(pose_loss(pred, y).cpu()))
                delta = pred - y
                dyaw = torch.atan2(torch.sin(delta[:, :, 2]), torch.cos(delta[:, :, 2]))
                pos_list.extend(torch.linalg.vector_norm(delta[:, :, :2], dim=-1).flatten().cpu().tolist())
                yaw_list.extend(torch.abs(torch.rad2deg(dyaw)).flatten().cpu().tolist())
    return dict(clean_loss=float(np.mean(clean_losses)), noisy_loss=float(np.mean(noisy_losses)),
                clean_xy_rmse_cm=float(np.sqrt(np.mean(np.square(clean_pos))) * 100),
                noisy_xy_rmse_cm=float(np.sqrt(np.mean(np.square(noisy_pos))) * 100),
                clean_yaw_mae_deg=float(np.mean(clean_yaw)), noisy_yaw_mae_deg=float(np.mean(noisy_yaw)))


def prepare_episode(ds, row, old, feature_folder, cache, read, meta, old_net, new_net, device):
    enabled = ds.add(row, old, feature_folder, cache, read, meta, False)
    d = ds.episodes[-1]
    data = audit.session(row.episode, read, row.telemetry_sha256)
    cam = warp.camera(read) if enabled else None
    trajectory = warp.v16.v11.estimated_trajectory(
        data, meta['calibration_forward'], meta['calibration_turn'])
    past, future = d['past'], d['future']
    rows, _ = motion.examples(data, past[:, -1], future)
    p, c, idx, _ = motion.batch(rows, device)
    for key, net in [('v22d', old_net), ('v24', new_net)]:
        with torch.no_grad():
            poses = net(p, c, idx, 'odometry').cpu().numpy().astype(float)
        packed = v22d.project(d['direct320'], past, cam, trajectory, poses)
        grid, valid = v22d.grids(poses, cam)
        d[key] = (packed, grid, valid)
    return enabled


def evaluate(ds, baseline, memory, device, out, batch_size=2):
    out.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    scores = {}
    for label, mode in [('v21', 'original'), ('v22d', 'v22d'), ('v24', 'v24')]:
        ds.mode = mode
        scores[label] = v21.score(baseline, memory, 'ordered', loader, device, out / label)
    ep = pd.concat(scores, names=['model'])
    means = ep.groupby(['model', 'horizon_s']).mean(numeric_only=True)
    means.to_csv(out / 'means.csv')
    reports = []
    for method, reference in [('v24', 'v22d'), ('v24', 'v21')]:
        delta = ep.loc[method] - ep.loc[reference]
        for horizon, group in delta.groupby(level='horizon_s'):
            x = group.f1_24.to_numpy()
            boot = np.random.default_rng(42).choice(x, (10000, len(x))).mean(1)
            reports.append(dict(method=method, reference=reference, horizon_s=horizon,
                episodes=len(group), f1_24_gain=x.mean(), ci_low=np.quantile(boot, .025),
                ci_high=np.quantile(boot, .975), wins=int((x > 0).sum()),
                f1_12_gain=group.f1_12.mean(), chamfer_reduction_px=-group.chamfer_hd_px.mean()))
    paired = pd.DataFrame(reports)
    paired.to_csv(out / 'paired.csv', index=False)
    print('Metrics | higher F1 and lower Chamfer are better')
    print(means[['f1_24','f1_12','chamfer_hd_px','gap95_hd_px']].round(5).to_string())
    print('Paired results | positive gains favor V24')
    print(paired.round(5).to_string(index=False))
    return means, paired


def collect_rows(root, split_signatures=None):
    rows = []
    seen = set()
    for name, read in audit.V.discover([root]):
        ep = audit.V.load_episode(name, read)
        sig = warp.v16.exp.signature(ep)
        del ep
        if split_signatures is not None and sig in split_signatures:
            raise ValueError('External episode overlaps development split: ' + name)
        if sig in seen:
            print('Duplicate skipped:', Path(name).name, flush=True)
            continue
        seen.add(sig)
        rows.append((SimpleNamespace(episode=name, telemetry_sha256=sig,
                                     split='validation'), read))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('external_root', type=Path, nargs='?', help='Optional untouched episode folder')
    ap.add_argument('--v21-run', type=Path, default=Path('v21_20261215_131828_243803'))
    ap.add_argument('--motion-run', type=Path, default=Path('v22c_20261215_141420_884980'))
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch-size', type=int, default=64, help='Motion-model training batch size')
    ap.add_argument('--eval-batch-size', type=int, default=2)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if min(args.epochs, args.batch_size, args.eval_batch_size) < 1:
        ap.error('epochs and batch sizes must be positive')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    cfg21 = motion.config(args.v21_run)
    v19run = Path(cfg21['v19c_run'])
    cfg19 = motion.config(v19run)
    v17run = Path(cfg19['source_run'])
    cfg17 = motion.config(v17run)
    cfg16 = motion.config(Path(cfg17['v16_run']))
    raw_meta = (Path(cfg16['v14']) / 'run_metadata.json').read_bytes()
    meta = json.loads(raw_meta)
    control = (Path(cfg16['v15_run']) / 'control.pt').read_bytes()
    if warp.digest(control) != cfg16['control_sha256']:
        raise ValueError('V15 control checkpoint changed')
    source = Path(cfg16['cache']) / warp.digest(control + raw_meta + b'v16a')[:16]
    feature_root = Path(cfg17['cache']) / cfg17['feature_key']
    split = pd.read_csv(v17run / 'episode_split.csv')
    if set(split.split) != {'train', 'validation'}:
        raise ValueError('Expected the saved train/validation development split')
    if split.telemetry_sha256.duplicated().any():
        raise ValueError('Duplicate split signatures')
    external_rows = collect_rows(args.external_root, set(split.telemetry_sha256)) if args.external_root else []
    if args.external_root and not external_rows:
        raise ValueError('No unique external episodes found')

    old_checkpoint = torch.load(args.motion_run / 'last.pt', map_location='cpu', weights_only=True)
    if Path(old_checkpoint['source_run']).resolve() != v19run.resolve():
        raise ValueError('V22C and V21 use different V19C decoder runs')
    old_odometry = motion.Motion(old_checkpoint['models']['odometry']['cal'].cpu().numpy())
    old_odometry.load_state_dict(old_checkpoint['models']['odometry'])
    old_odometry = old_odometry.to(device).eval()
    robust = motion.Motion(old_checkpoint['models']['odometry']['cal'].cpu().numpy())
    robust.load_state_dict(old_checkpoint['models']['odometry'])
    robust = robust.to(device)

    v19_state = torch.load(v19run / 'last.pt', map_location='cpu', weights_only=True)
    v21_state = torch.load(args.v21_run / 'last.pt', map_location='cpu', weights_only=True)
    baseline = v19.Decoder().to(device).eval()
    baseline.load_state_dict(v19_state['models']['direct320'])
    baseline.requires_grad_(False)
    memory = v21.Memory().to(device).eval()
    memory.load_state_dict(v21_state['heads']['ordered'])
    memory.requires_grad_(False)

    out = Path('v24_noise_robust_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    (out / 'config.json').write_text(json.dumps(vars(args), default=str, indent=2))
    print('Output', out.resolve(), '| device', device, flush=True)

    readers = dict(audit.V.discover([Path(p) for p in meta['training_roots']]))
    train_rows = split[split.split == 'train']
    val_rows = split[split.split == 'validation']
    train_examples, val_examples = [], []
    for label, table, dest in [('train', train_rows, train_examples),
                               ('validation', val_rows, val_examples)]:
        for n, row in enumerate(table.itertuples(index=False), 1):
            print(f'Preparing {label} motion data {n}/{len(table)} {Path(row.episode).name}', flush=True)
            cached = np.load(source / row.telemetry_sha256 / 'data.npz', allow_pickle=False)
            anchors, future = cached['past'][:, -1], cached['future']
            cached.close()
            session = audit.session(row.episode, readers[row.episode], row.telemetry_sha256)
            examples, _ = motion.examples(session, anchors, future)
            dest.extend(examples)
    print('Motion windows', len(train_examples), 'train /', len(val_examples), 'validation', flush=True)

    optimizer = torch.optim.AdamW(robust.parameters(), lr=2e-4, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)
    noise_gen = torch.Generator(device=device).manual_seed(args.seed + 1000)
    best = float('inf')
    history = []
    for epoch in range(1, args.epochs + 1):
        robust.train()
        order = rng.permutation(len(train_examples))
        losses = []
        for start in range(0, len(train_examples), args.batch_size):
            batch_rows = [train_examples[j] for j in order[start:start+args.batch_size]]
            p, c, idx, y = motion.batch(batch_rows, device)
            noisy_p = add_noise(p, noise_gen)
            optimizer.zero_grad(set_to_none=True)
            pred = robust(noisy_p, c, idx, 'odometry')
            loss = pose_loss(pred, y)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite V24 motion loss')
            loss.backward()
            nn.utils.clip_grad_norm_(robust.parameters(), 1.)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            step = start // args.batch_size + 1
            if step % 250 == 0 or start + args.batch_size >= len(train_examples):
                print(f'Epoch {epoch}/{args.epochs} batch {min(start+args.batch_size,len(train_examples))}/{len(train_examples)}', flush=True)
        val = pose_validation(robust, val_examples, device, args.seed + epoch)
        selection = .5 * (val['clean_loss'] + val['noisy_loss'])
        record = dict(epoch=epoch, train_loss=float(np.mean(losses)), selection_loss=selection, **val)
        history.append(record)
        print(record, flush=True)
        checkpoint = dict(epoch=epoch, history=history, odometry=robust.state_dict(),
                          source_run=str(v19run), v21_run=str(args.v21_run),
                          motion_run=str(args.motion_run), noise_speed_std_m_s=BASE_SPEED_NOISE,
                          noise_yaw_rate_std_deg_s=1.0, max_noise_multiplier=MAX_NOISE_MULTIPLIER)
        torch.save(checkpoint, out / 'last.pt')
        if selection < best:
            best = selection
            torch.save(checkpoint, out / 'best.pt')

    selected = torch.load(out / 'best.pt', map_location='cpu', weights_only=True)
    robust.load_state_dict(selected['odometry'])
    robust.eval()
    cache = Path('dataset_cache/v19c_01') / cfg17['feature_key']

    def evaluate_rows(rows, split_name, external=False):
        ds = v22d.Study()
        manifests = []
        for i, entry in enumerate(rows, 1):
            if external:
                row, read = entry
                base = Path('dataset_cache/v19c_external')
                old = base / 'v16' / hashlib.sha256(row.episode.encode()).hexdigest()
                feature_folder = base / 'v17' / row.telemetry_sha256
            else:
                row = entry
                read = readers[row.episode]
                old = source / row.telemetry_sha256
                feature_folder = feature_root / row.telemetry_sha256
            if not (old / 'data.npz').is_file() or not (feature_folder / 'inputs.npz').is_file():
                raise FileNotFoundError('Expected cached image features missing for ' + row.episode)
            print(f'Preparing {split_name} masks {i}/{len(rows)} {Path(row.episode).name}', flush=True)
            enabled = prepare_episode(ds, row, old, feature_folder, cache, read, meta,
                                     old_odometry, robust, device)
            manifests.append(dict(episode=row.episode, geometry_enabled=enabled,
                                 windows=len(ds.episodes[-1]['past'])))
        pd.DataFrame(manifests).to_csv(out / f'{split_name}_manifest.csv', index=False)
        if external and len(rows) != 20:
            raise ValueError(f'Expected 20 unique world model6 episodes, found {len(rows)}')
        return evaluate(ds, baseline, memory, device, out / split_name, args.eval_batch_size)

    val_jobs = list(val_rows.itertuples(index=False))
    means, paired = evaluate_rows(val_jobs, 'validation', external=False)
    if external_rows:
        evaluate_rows(external_rows, 'external', external=True)
    print('V24 selected using pose validation only; external comparison is a final holdout check.')
    print('Output', out.resolve())


if __name__ == '__main__':
    main()
