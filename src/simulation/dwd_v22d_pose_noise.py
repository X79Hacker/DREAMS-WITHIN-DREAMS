"""External pose-noise robustness audit for frozen V22D odometry forecasting.

Injects reproducible Gaussian noise into the past odometry velocity/yaw-rate
channels, reruns the frozen motion model, rebuilds its projected outline memory,
and scores the same unseen episodes. Noise level is a multiplier of the base
standard deviations: 0.02 m/s forward speed and 1 degree/s yaw rate.

Example:
  python dwd_v22d_pose_noise.py "C:\\world model6" --v21-run "C:\\Dreams-Within-Dreams\\v21_20261215_131828_243803" --motion-run "C:\\Dreams-Within-Dreams\\v22c_20261215_141420_884980"
"""
import argparse, hashlib, json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import dwd_v19a as audit
import dwd_v17_future_warp as warp
import dwd_v19c as v19
import dwd_v21 as v21
import dwd_v22c as motion
import dwd_v22d as v22d


def stable_seed(text, level, seed):
    raw = f'{seed}|{text}|{level}'.encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], 'little')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('external_root', type=Path)
    ap.add_argument('--v21-run', type=Path, default=Path('v21_20261215_131828_243803'))
    ap.add_argument('--motion-run', type=Path, default=Path('v22c_20261215_141420_884980'))
    ap.add_argument('--batch-size', type=int, default=2)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--noise-levels', type=float, nargs='+', default=[0, .5, 1, 2, 5],
                    help='Multipliers of 0.02 m/s and 1 degree/s white noise')
    args = ap.parse_args()
    if args.batch_size < 1 or any(x < 0 for x in args.noise_levels):
        ap.error('batch size must be positive and noise levels nonnegative')
    if len(set(args.noise_levels)) != len(args.noise_levels):
        ap.error('noise levels must be unique')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    v21cfg = motion.config(args.v21_run)
    v19run = Path(v21cfg['v19c_run'])
    cfg19 = motion.config(v19run)
    v17run = Path(cfg19['source_run'])
    cfg17 = motion.config(v17run)
    cfg16 = motion.config(Path(cfg17['v16_run']))
    raw_meta = (Path(cfg16['v14']) / 'run_metadata.json').read_bytes()
    meta = json.loads(raw_meta)
    control = (Path(cfg16['v15_run']) / 'control.pt').read_bytes()
    if warp.digest(control) != cfg16['control_sha256']:
        raise ValueError('V15 control checkpoint changed')

    v19_state = torch.load(v19run / 'last.pt', map_location='cpu', weights_only=True)
    v21_state = torch.load(args.v21_run / 'last.pt', map_location='cpu', weights_only=True)
    motion_state = torch.load(args.motion_run / 'last.pt', map_location='cpu', weights_only=True)
    if Path(motion_state['source_run']).resolve() != v19run.resolve():
        raise ValueError('Motion checkpoint and V21 use different V19C decoders')
    baseline = v19.Decoder().to(device).eval()
    baseline.load_state_dict(v19_state['models']['direct320'])
    baseline.requires_grad_(False)
    memory = v21.Memory().to(device).eval()
    memory.load_state_dict(v21_state['heads']['ordered'])
    memory.requires_grad_(False)
    state = motion_state['models']['odometry']
    odometry = motion.Motion(state['cal'].numpy()).to(device).eval()
    odometry.load_state_dict(state)
    odometry.requires_grad_(False)

    split = pd.read_csv(v17run / 'episode_split.csv')
    held_out = set(split.telemetry_sha256.astype(str))
    cache_root = Path('dataset_cache/v19c_external')
    cache = cache_root / 'v19c' / hashlib.sha256(str(v17run.resolve()).encode()).hexdigest()[:12]
    seen, jobs = set(), []
    for name, read in audit.V.discover([args.external_root]):
        ep = audit.V.load_episode(name, read)
        sig = warp.v16.exp.signature(ep)
        del ep
        if sig in held_out:
            raise ValueError('External episode overlaps development data: ' + name)
        if sig in seen:
            print('Duplicate skipped:', Path(name).name, flush=True)
            continue
        seen.add(sig)
        row = SimpleNamespace(episode=name, telemetry_sha256=sig, split='validation')
        old = cache_root / 'v16' / hashlib.sha256(name.encode()).hexdigest()
        features = cache_root / 'v17' / sig
        jobs.append((row, old, features, read))
    if not jobs:
        raise ValueError('No unique episodes found in ' + str(args.external_root))

    out = Path('v22d_pose_noise_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    config = dict(external_root=str(args.external_root), v21_run=str(args.v21_run),
                  motion_run=str(args.motion_run), batch_size=args.batch_size, seed=args.seed,
                  noise_levels=args.noise_levels, base_speed_noise_m_s=.02,
                  base_yaw_rate_noise_deg_s=1.0, episodes=len(jobs))
    (out / 'config.json').write_text(json.dumps(config, indent=2))

    readers = dict(audit.V.discover([Path(x) for x in meta['training_roots']]))
    ds = v22d.Study()
    pose_rows, manifest = [], []
    for ei, (row, old, features, read) in enumerate(jobs, 1):
        print(f'Preparing {ei}/{len(jobs)} {Path(row.episode).name}', flush=True)
        if not (old / 'data.npz').is_file() or not (features / 'inputs.npz').is_file():
            raise FileNotFoundError('Expected external caches missing for ' + row.episode)
        enabled = v22d.prepare(ds, row, old, features, cache, read, meta,
                               {'commands': odometry, 'odometry': odometry}, device)
        d = ds.episodes[-1]
        if not enabled:
            raise ValueError('Geometry disabled for ' + row.episode)
        data = audit.session(row.episode, read, row.telemetry_sha256)
        cam = warp.camera(read)
        trajectory = warp.v16.v11.estimated_trajectory(
            data, meta['calibration_forward'], meta['calibration_turn'])
        past, future = d['past'], d['future']
        examples, _ = motion.examples(data, past[:, -1], future)
        p, commands, end_idx, target_pose = motion.batch(examples, device)
        valid_history = p[:, :, 5] > 0
        modes = {}
        for level in args.noise_levels:
            noisy_p = p.clone()
            if level:
                rng = np.random.default_rng(stable_seed(row.telemetry_sha256, level, args.seed))
                noise = np.zeros((len(examples), p.shape[1], 2), dtype=np.float32)
                noise[:, :, 0] = rng.normal(0, .02 * level, noise.shape[:2])
                noise[:, :, 1] = rng.normal(0, np.deg2rad(1.0 * level), noise.shape[:2])
                noise_t = torch.as_tensor(noise, device=device)
                noisy_p[:, :, 3:5] += noise_t * valid_history.unsqueeze(-1)
            with torch.no_grad():
                poses = odometry(noisy_p, commands, end_idx, 'odometry').cpu().numpy().astype(float)
            error = poses - target_pose.cpu().numpy()
            yaw_err = np.arctan2(np.sin(error[:, :, 2]), np.cos(error[:, :, 2]))
            for k, horizon in enumerate(warp.HORIZONS):
                pose_rows.append(dict(episode=row.episode, noise_level=level, horizon_s=float(horizon),
                    position_mae_cm=float(np.abs(error[:, k, :2]).mean() * 100),
                    position_rmse_cm=float(np.sqrt(np.square(error[:, k, :2]).sum(-1).mean()) * 100),
                    yaw_mae_deg=float(np.abs(np.rad2deg(yaw_err[:, k])).mean())))
            packed = v22d.project(d['direct320'], past, cam, trajectory, poses)
            grid, valid = v22d.grids(poses, cam)
            key = f'noise_{level:g}'
            d[key] = (packed, grid, valid)
            modes[key] = True
        manifest.append(dict(episode=row.episode, windows=len(past), geometry_enabled=enabled))

    pd.DataFrame(manifest).to_csv(out / 'manifest.csv', index=False)
    pd.DataFrame(pose_rows).to_csv(out / 'pose_metrics.csv', index=False)
    print(f'Frozen evaluation | {len(jobs)} episodes | {len(ds)} windows | {device}', flush=True)
    scores = {}
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    # V21 is the no-motion-memory reference; clean V22D is noise level zero.
    ds.mode = 'original'
    scores['v21'] = v21.score(baseline, memory, 'ordered', loader, device, out / 'v21')
    for level in args.noise_levels:
        key = f'noise_{level:g}'
        ds.mode = key
        scores[key] = v21.score(baseline, memory, 'ordered', loader, device, out / key)
    all_ep = pd.concat(scores, names=['model'])
    all_ep.to_csv(out / 'episode_metrics.csv')
    means = all_ep.groupby(['model', 'horizon_s']).mean(numeric_only=True)
    means.to_csv(out / 'means.csv')
    report = []
    clean = 'noise_0'
    for level in args.noise_levels:
        if level == 0:
            continue
        key = f'noise_{level:g}'
        delta = all_ep.loc[key] - all_ep.loc[clean]
        for horizon, group in delta.groupby(level='horizon_s'):
            x = group.f1_24.to_numpy()
            boots = np.random.default_rng(args.seed).choice(x, (10000, len(x))).mean(1)
            report.append(dict(noise_level=level, horizon_s=horizon, episodes=len(group),
                f1_24_change=x.mean(), ci_low=np.quantile(boots, .025),
                ci_high=np.quantile(boots, .975), episodes_improved=int((x > 0).sum()),
                f1_12_change=group.f1_12.mean(),
                chamfer_change_px=group.chamfer_hd_px.mean()))
    pd.DataFrame(report).to_csv(out / 'paired_noise.csv', index=False)
    print('Means | higher F1 and lower Chamfer are better')
    print(means[['f1_24', 'f1_12', 'chamfer_hd_px', 'gap95_hd_px']].round(5).to_string())
    print('Noise effect vs clean V22D | negative F1 / positive Chamfer change means degradation')
    print(pd.DataFrame(report).round(5).to_string(index=False))
    pose_summary = pd.DataFrame(pose_rows).groupby(['noise_level', 'horizon_s'])[
        ['position_mae_cm', 'position_rmse_cm', 'yaw_mae_deg']].mean()
    print('Pose prediction error by injected noise')
    print(pose_summary.round(4).to_string())
    print('Output', out.resolve())


if __name__ == '__main__':
    main()
