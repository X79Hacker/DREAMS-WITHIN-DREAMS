"""Fine-tune V11 on a saved V14 development split. Run from the project directory."""
import argparse
import json
import random
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import dwd_v14_expanded_point_train as experiment

v10 = experiment.v10
v11 = experiment.v11
v13 = experiment.v13
geometry = experiment.eval11


def latest_run():
    required = ['episode_split.csv', 'run_metadata.json', 'training.csv', 'point_model.pt']
    for folder in sorted(Path.cwd().glob('v14_expanded_point_*'), reverse=True):
        if all((folder / name).is_file() for name in required):
            return folder
    raise SystemExit('No completed V14 training folder found. Use --v14-run with its path.')


def prepare(run, meta):
    manifest = pd.read_csv(run / 'episode_split.csv')
    if manifest.telemetry_sha256.duplicated().any() or set(manifest.split) != {'train', 'validation'}:
        raise ValueError('Invalid V14 split or duplicate telemetry')
    readers = dict(v10.discover([Path(root) for root in meta['training_roots']]))
    episodes, paths, cameras = [], {}, {}
    for i, row in enumerate(manifest.itertuples(index=False), 1):
        name = row.episode
        if name not in readers:
            raise FileNotFoundError('Restore the original episode at ' + name)
        read = readers[name]
        episode = v10.load_episode(name, read)
        episode['read'] = read
        if experiment.signature(episode) != row.telemetry_sha256:
            raise ValueError('Telemetry changed since V14: ' + name)
        episodes.append(episode)
        paths[name] = v11.estimated_trajectory(episode['data'], meta['calibration_forward'],
                                               meta['calibration_turn'])
        cameras[name], reason = geometry.track_camera(episode)
        if reason:
            print('Geometry disabled', name, reason)
        print(f'Loaded {i}/{len(manifest)}', Path(name).name, flush=True)
    datasets = []
    for role in ['train', 'validation']:
        indices = set(manifest.index[manifest.split == role])
        windows = v10.WindowSet(episodes, indices)
        if len(windows) != meta[role + '_windows'] or len(indices) != meta[role + '_episodes']:
            raise ValueError('V14 counts changed for ' + role)
        print(role, len(indices), 'episodes', len(windows), 'windows', flush=True)
        datasets.append(geometry.PlaneCalibratedHybridWindows(windows, episodes, paths, cameras))
    return datasets


@torch.no_grad()
def measure(model, loader, device, points=False):
    model.eval()
    results = []
    for batch in loader:
        rgb, outline, past, future, target, prior = [x.to(device) for x in batch[:6]]
        extra = batch[6:] if points else ()
        pred = model(rgb, outline, past, future, prior, *extra).sigmoid() > .5
        truth = target > .5
        axes = (2, 3, 4)
        iou = ((pred & truth).sum(axes).float() + 1) / ((pred | truth).sum(axes).float() + 1)
        mae = (pred != truth).float().mean(axes)
        results.append(torch.stack([iou, mae], -1).cpu().numpy())
    return np.concatenate(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v14-run', type=Path)
    parser.add_argument('--v11-run', type=Path, default=Path('v11_geometry_image_hybrid_20261213_155415'))
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    run = args.v14_run or latest_run()
    meta = json.loads((run / 'run_metadata.json').read_text())
    epochs = len(pd.read_csv(run / 'training.csv'))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('V14 reference', run.resolve(), 'epochs', epochs, 'device', device, flush=True)
    seed = meta['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Mirror V14 construction order before the first shuffled DataLoader iteration.
    reference = v13.PointHybrid()
    model = v11.HybridNet()
    model.load_state_dict(torch.load(args.v11_run / 'hybrid_model.pt', map_location='cpu', weights_only=True))
    reference.load_state_dict(torch.load(run / 'point_model.pt', map_location='cpu', weights_only=True))
    model.to(device)
    train, valid = prepare(run, meta)
    training = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    validation = DataLoader(valid, batch_size=args.batch_size)
    out = Path('v11_matched_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Saving to', out.resolve(), flush=True)
    for filename in ['episode_split.csv', 'run_metadata.json']:
        shutil.copy2(run / filename, out / ('reference_' + filename))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    history = []
    best = -1
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in training:
            rgb, outline, past, future, target, prior = [x.to(device) for x in batch]
            optimizer.zero_grad(set_to_none=True)
            loss = v11.hybrid_loss(model(rgb, outline, past, future, prior), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(loss.item())
        values = measure(model, validation, device)
        score = values[:, :, 0].astype(float).mean()
        if score > best:
            best = score
            best_epoch = epoch
            best_values = values
            torch.save(model.state_dict(), out / 'hybrid_model.pt')
        history.append(dict(epoch=epoch, train_loss=np.mean(losses), validation_macro_iou=score))
        pd.DataFrame(history).to_csv(out / 'training.csv', index=False)
        print(f'Epoch {epoch}/{epochs} train {np.mean(losses):.4f} validation_macro_iou {score:.4f} best {best:.4f}', flush=True)

    # Score both models in identical window order, avoiding a many-to-many merge.
    windows = valid.base
    episodes = windows.episodes
    ids = sorted({row[0] for row in windows.rows})
    pool = [episodes[i] for i in ids]
    paths, cameras, scenes, points = experiment.build_inputs(
        pool, meta['calibration_forward'], meta['calibration_turn'], 'validation')
    point_data = v13.PointWindows(windows, episodes, paths, cameras, points, scenes)
    loader = DataLoader(point_data, batch_size=args.batch_size, collate_fn=v13.collate)
    other = measure(reference.to(device), loader, device, points=True)
    records = []
    for i, row in enumerate(windows.rows):
        for k, horizon in enumerate(v10.HORIZONS):
            a, b = best_values[i, k], other[i, k]
            records.append(dict(episode=episodes[row[0]]['name'], window=i, horizon_s=round(float(horizon), 2),
                                v11_iou=a[0], v14_iou=b[0], gain=b[0]-a[0], v11_mae=a[1], v14_mae=b[1]))
    detail = pd.DataFrame(records)
    detail.to_csv(out / 'validation_windows.csv', index=False)
    per = detail.drop(columns='window').groupby(['episode','horizon_s'], as_index=False).mean()
    per.to_csv(out / 'validation_episodes.csv', index=False)
    summary = per.groupby('horizon_s').mean(numeric_only=True)
    summary['v14_wins'] = per.gain.gt(0).groupby(per.horizon_s).sum()
    summary.to_csv(out / 'comparison.csv')
    print('Best V11 epoch', best_epoch, '| development only | positive gain favors V14')
    print(summary.round(4).to_string())
    print('Output', out.resolve())


if __name__ == '__main__':
    main()
