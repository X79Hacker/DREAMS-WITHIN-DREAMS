"""Matched noisy-odometry evaluation of V22D and noise-trained V24.

Run after training V24. Every noise realization is shared by the two motion
models, on the same previously evaluated episodes. Noise multipliers use the audit's base
standard deviations: 0.02 m/s and 1 degree/s per historical odometry sample.

Example:
  python dwd_v24_noise_external_eval.py "C:\\world model6" --v24-run "C:\\Dreams-Within-Dreams\\v24_noise_robust_RUN"
"""
import argparse, hashlib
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

SPEED_STD = .02
YAW_RATE_STD = np.deg2rad(1.)


def seed_for(signature, level, seed):
    b = f'{seed}|{signature}|{level}'.encode()
    return int.from_bytes(hashlib.sha256(b).digest()[:8], 'little')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('external_root', type=Path)
    ap.add_argument('--v24-run', type=Path, default=Path('v24_noise_robust_20261215_154853_330717'), help='V24 output directory containing best.pt')
    ap.add_argument('--batch-size', type=int, default=2)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--noise-levels', type=float, nargs='+', default=[0, .5, 1, 2, 5])
    args = ap.parse_args()
    if args.batch_size < 1 or any(x < 0 for x in args.noise_levels):
        ap.error('batch size must be positive and noise levels nonnegative')
    if len(set(args.noise_levels)) != len(args.noise_levels):
        ap.error('noise levels must be unique')
    v24_path = args.v24_run / 'best.pt'
    if not v24_path.is_file():
        ap.error('V24 run folder must contain best.pt')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    v24_state = torch.load(v24_path, map_location='cpu', weights_only=True)
    v21_run, motion_run = Path(v24_state['v21_run']), Path(v24_state['motion_run'])
    cfg21 = motion.config(v21_run)
    v19run = Path(cfg21['v19c_run'])
    cfg19 = motion.config(v19run)
    v17run = Path(cfg19['source_run'])
    cfg17 = motion.config(v17run)
    cfg16 = motion.config(Path(cfg17['v16_run']))
    raw_meta = (Path(cfg16['v14']) / 'run_metadata.json').read_bytes()
    meta = __import__('json').loads(raw_meta)
    control = (Path(cfg16['v15_run']) / 'control.pt').read_bytes()
    if warp.digest(control) != cfg16['control_sha256']:
        raise ValueError('V15 control checkpoint changed')

    split = pd.read_csv(v17run / 'episode_split.csv')
    held_out = set(split.telemetry_sha256.astype(str))
    v19_state = torch.load(v19run / 'last.pt', map_location='cpu', weights_only=True)
    v21_state = torch.load(v21_run / 'last.pt', map_location='cpu', weights_only=True)
    original_motion = torch.load(motion_run / 'last.pt', map_location='cpu', weights_only=True)
    if Path(original_motion['source_run']).resolve() != v19run.resolve():
        raise ValueError('V22C and V24 use different V19C decoder runs')

    baseline = v19.Decoder().to(device).eval()
    baseline.load_state_dict(v19_state['models']['direct320'])
    baseline.requires_grad_(False)
    memory = v21.Memory().to(device).eval()
    memory.load_state_dict(v21_state['heads']['ordered'])
    memory.requires_grad_(False)
    old_state = original_motion['models']['odometry']
    old_net = motion.Motion(old_state['cal'].cpu().numpy()).to(device).eval()
    old_net.load_state_dict(old_state)
    new_net = motion.Motion(v24_state['odometry']['cal'].cpu().numpy()).to(device).eval()
    new_net.load_state_dict(v24_state['odometry'])
    old_net.requires_grad_(False); new_net.requires_grad_(False)

    cache_root = Path('dataset_cache/v19c_external')
    cache = cache_root / 'v19c' / hashlib.sha256(str(v17run.resolve()).encode()).hexdigest()[:12]
    jobs, seen = [], set()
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
        old_cache = cache_root / 'v16' / hashlib.sha256(name.encode()).hexdigest()
        feature_cache = cache_root / 'v17' / sig
        jobs.append((row, old_cache, feature_cache, read))
    if not jobs:
        raise ValueError('No unique episodes found')

    out = Path('v24_noise_external_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    ds = v22d.Study()
    pose_rows, manifest = [], []
    for ei, (row, old_cache, feature_cache, read) in enumerate(jobs, 1):
        print(f'Preparing {ei}/{len(jobs)} {Path(row.episode).name}', flush=True)
        if not (old_cache / 'data.npz').is_file() or not (feature_cache / 'inputs.npz').is_file():
            raise FileNotFoundError('Expected caches from the prior V22D external run are missing for '+row.episode)
        ds.add(row, old_cache, feature_cache, cache, read, meta, False)
        with np.load(old_cache/'data.npz', allow_pickle=False) as saved:
            enabled = bool(saved['enabled'])
        if not enabled:
            raise ValueError('Geometry unavailable for '+row.episode)
        d = ds.episodes[-1]
        data = audit.session(row.episode, read, row.telemetry_sha256)
        cam = warp.camera(read)
        trajectory = warp.v16.v11.estimated_trajectory(
            data, meta['calibration_forward'], meta['calibration_turn'])
        past, future = d['past'], d['future']
        examples, _ = motion.examples(data, past[:, -1], future)
        p, commands, idx, target = motion.batch(examples, device)
        active = (p[:, :, 5] > 0).unsqueeze(-1)
        for level in args.noise_levels:
            rng = np.random.default_rng(seed_for(row.telemetry_sha256, level, args.seed))
            noise = np.zeros((len(examples), p.shape[1], 2), np.float32)
            if level:
                noise[:, :, 0] = rng.normal(0, SPEED_STD*level, noise.shape[:2])
                noise[:, :, 1] = rng.normal(0, YAW_RATE_STD*level, noise.shape[:2])
            perturbation = torch.as_tensor(noise, device=device)
            p_noisy = p.clone()
            p_noisy[:, :, 3:5] += perturbation * active
            for label, net in [('v22d', old_net), ('v24', new_net)]:
                with torch.no_grad():
                    poses = net(p_noisy, commands, idx, 'odometry').cpu().numpy().astype(float)
                truth = target.cpu().numpy()
                delta = poses - truth
                yaw_error = np.arctan2(np.sin(delta[:, :, 2]), np.cos(delta[:, :, 2]))
                for k, horizon in enumerate(warp.HORIZONS):
                    pose_rows.append(dict(episode=row.episode, model=label, noise_level=level,
                        horizon_s=float(horizon), xy_rmse_cm=float(np.sqrt(np.square(delta[:, k, :2]).sum(-1).mean())*100),
                        yaw_mae_deg=float(np.abs(np.rad2deg(yaw_error[:, k])).mean())))
                packed = v22d.project(d['direct320'], past, cam, trajectory, poses)
                grid, valid = v22d.grids(poses, cam)
                d[f'{label}_{level:g}'] = (packed, grid, valid)
        manifest.append(dict(episode=row.episode, windows=len(past), geometry_enabled=enabled))

    if args.external_root.name.lower().replace(' ', '') == 'worldmodel6' and len(jobs) != 20:
        raise ValueError(f'Expected 20 unique world model6 episodes, found {len(jobs)}')
    pd.DataFrame(manifest).to_csv(out/'manifest.csv', index=False)
    pd.DataFrame(pose_rows).to_csv(out/'pose_metrics.csv', index=False)
    print('Frozen matched evaluation | episodes',len(jobs),'| windows',len(ds),'| device',device,flush=True)

    scores = {}
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    ds.mode = 'original'
    scores['v21'] = v21.score(baseline, memory, 'ordered', loader, device, out/'v21')
    for level in sorted(args.noise_levels):
        for label in ('v22d','v24'):
            mode = f'{label}_{level:g}'
            ds.mode = mode
            print('Scoring', mode, flush=True)
            scores[mode] = v21.score(baseline, memory, 'ordered', loader, device, out/mode)
            if mode == 'v22d_0' and args.external_root.name.lower() == 'world model6':
                actual = scores[mode].groupby(level='horizon_s').f1_24.mean().to_numpy()
                print('Clean V22D F1@24', actual, flush=True)
                if len(actual)!=3 or not np.allclose(actual,[.94942,.85004,.69751],atol=.0001,rtol=0):
                    raise ValueError('V22D baseline mismatch. Do not interpret this run.')
                print('Clean V22D baseline reproduced', flush=True)
    episodes = pd.concat(scores, names=['model'])
    episodes.to_csv(out/'episodes.csv')
    means = episodes.groupby(['model','horizon_s']).mean(numeric_only=True)
    means.to_csv(out/'means.csv')

    reports=[]
    for level in args.noise_levels:
        a,b=f'v24_{level:g}',f'v22d_{level:g}'
        delta=episodes.loc[a]-episodes.loc[b]
        for horizon, group in delta.groupby(level='horizon_s'):
            x=group.f1_24.to_numpy()
            boots=np.random.default_rng(args.seed).choice(x,(10000,len(x))).mean(1)
            reports.append(dict(noise_level=level,horizon_s=horizon,episodes=len(group),
                v24_f1_gain=x.mean(),ci_low=np.quantile(boots,.025),ci_high=np.quantile(boots,.975),
                episodes_v24_better=int((x>0).sum()),v24_f1_12_gain=group.f1_12.mean(),
                chamfer_reduction_px=-group.chamfer_hd_px.mean()))
    paired=pd.DataFrame(reports)
    paired.to_csv(out/'paired_v24_vs_v22d.csv',index=False)
    print('Means | higher F1, lower Chamfer are better')
    print(means[['f1_24','f1_12','chamfer_hd_px','gap95_hd_px']].round(5).to_string())
    print('Paired V24 minus V22D | positive F1 gain and Chamfer reduction favor V24')
    print(paired.round(5).to_string(index=False))
    pose=pd.DataFrame(pose_rows).groupby(['model','noise_level','horizon_s'])[['xy_rmse_cm','yaw_mae_deg']].mean()
    print('Pose prediction error')
    print(pose.round(4).to_string())
    print('Output',out.resolve())


if __name__=='__main__': main()
