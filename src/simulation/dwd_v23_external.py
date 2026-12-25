"""Frozen external comparison of V21, V22D odometry, and a trained V23 gate.

Example:
  python dwd_v23_external.py "C:\\world model6" --v23-run "C:\\Dreams-Within-Dreams\\v23_confidence_gate_RUN"

The selected V23 gate is not retrained here. The external episodes are evaluation
only and must not be used to tune the gate or its thresholds afterward.
"""
import argparse, hashlib, json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import dwd_v19a as audit
import dwd_v17_future_warp as warp
import dwd_v21 as v21
import dwd_v22c as motion
import dwd_v22d as v22d
import dwd_v23_confidence_gate as v23


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('external_root', type=Path, help='Folder containing unseen episodes, e.g. world model6')
    ap.add_argument('--v23-run', type=Path, required=True, help='V23 output folder containing best.pt')
    ap.add_argument('--batch-size', type=int, default=2)
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error('batch size must be positive')
    ckpt_path = args.v23_run / 'best.pt'
    if not ckpt_path.is_file():
        ap.error('V23 run must contain best.pt')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    gate_state = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    v21_run = Path(gate_state['v21_run'])
    motion_run = Path(gate_state['motion_run'])
    cfg21 = motion.config(v21_run)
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

    v19_state = torch.load(v19run / 'last.pt', map_location='cpu', weights_only=True)
    v21_state = torch.load(v21_run / 'last.pt', map_location='cpu', weights_only=True)
    motion_state = torch.load(motion_run / 'last.pt', map_location='cpu', weights_only=True)
    if Path(motion_state['source_run']).resolve() != v19run.resolve():
        raise ValueError('V22C and V21 use different V19C decoders')
    baseline = v23.v19.Decoder().to(device).eval()
    baseline.load_state_dict(v19_state['models']['direct320'])
    memory = v21.Memory().to(device).eval()
    memory.load_state_dict(v21_state['heads']['ordered'])
    for net in (baseline, memory):
        net.requires_grad_(False)
    motion_nets = {}
    for name in ('commands', 'odometry'):
        state = motion_state['models'][name]
        net = motion.Motion(state['cal'].numpy())
        net.load_state_dict(state)
        motion_nets[name] = net.to(device).eval()
        motion_nets[name].requires_grad_(False)
    gate = v23.ConfidenceGate().to(device).eval()
    gate.load_state_dict(gate_state['gate'])

    split = pd.read_csv(v17run / 'episode_split.csv')
    held_out = set(split.telemetry_sha256.astype(str))
    root = Path('dataset_cache/v19c_external')
    cache = root / 'v19c' / hashlib.sha256(str(v17run.resolve()).encode()).hexdigest()[:12]
    seen, jobs = set(), []
    for name, read in audit.V.discover([args.external_root]):
        ep = audit.V.load_episode(name, read)
        sig = warp.v16.exp.signature(ep)
        del ep
        if sig in held_out:
            raise ValueError('External episode overlaps the V21 development split: ' + name)
        if sig in seen:
            print('Duplicate skipped:', Path(name).name, flush=True)
            continue
        seen.add(sig)
        row = SimpleNamespace(episode=name, telemetry_sha256=sig, split='validation')
        old = root / 'v16' / hashlib.sha256(name.encode()).hexdigest()
        features = root / 'v17' / sig
        jobs.append((row, old, features, read))
    if not jobs:
        raise ValueError('No unique episodes found in ' + str(args.external_root))

    out = Path('v23_external_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    (out / 'config.json').write_text(json.dumps({
        'external_root': str(args.external_root), 'v23_run': str(args.v23_run),
        'v21_run': str(v21_run), 'motion_run': str(motion_run),
        'episodes': len(jobs), 'batch_size': args.batch_size,
    }, indent=2))
    ds = v22d.Study()
    manifest = []
    for i, (row, old, features, read) in enumerate(jobs, 1):
        print(f'Preparing unseen episode {i}/{len(jobs)} {Path(row.episode).name}', flush=True)
        if not (old / 'data.npz').is_file() or not (features / 'inputs.npz').is_file():
            raise FileNotFoundError('Expected V22D external caches are missing for ' + row.episode)
        enabled = v22d.prepare(ds, row, old, features, cache, read, meta, motion_nets, device)
        manifest.append(dict(episode=row.episode, geometry_enabled=enabled,
                             windows=len(ds.episodes[-1]['past'])))
    pd.DataFrame(manifest).to_csv(out / 'manifest.csv', index=False)
    print('Frozen evaluation | episodes', len(jobs), '| windows', len(ds),
          '| geometry enabled', sum(x['geometry_enabled'] for x in manifest), '/', len(jobs),
          '| device', device, flush=True)

    ep, means = v23.eval_split(ds, args.batch_size, gate, device, baseline, memory, out / 'scores')
    means.to_csv(out / 'means.csv')
    report = []
    for reference in ('v22d_odometry', 'v21'):
        delta = ep.loc['v23_gate'] - ep.loc[reference]
        for horizon, group in delta.groupby(level='horizon_s'):
            x = group.f1_24.to_numpy()
            boots = np.random.default_rng(42).choice(x, (10000, len(x))).mean(1)
            report.append(dict(reference=reference, horizon_s=horizon, episodes=len(group),
                               f1_24_gain=x.mean(), ci_low=np.quantile(boots, .025),
                               ci_high=np.quantile(boots, .975), wins=int((x > 0).sum()),
                               f1_12_gain=group.f1_12.mean(),
                               chamfer_reduction_px=-group.chamfer_hd_px.mean()))
    paired = pd.DataFrame(report)
    paired.to_csv(out / 'paired.csv', index=False)
    print('External means | higher F1, lower Chamfer are better')
    print(means.round(5).to_string())
    print('V23 paired gains | positive F1 / Chamfer reduction favor V23')
    print(paired.round(5).to_string(index=False))
    print('Output', out.resolve())


if __name__ == '__main__':
    main()
