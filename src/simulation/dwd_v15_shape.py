"""Compare identical V14 warm starts with and without VISOMETRA shape features."""
import argparse
import copy
import hashlib
import io
import json
import random
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.data._utils.collate import default_collate

import dwd_v11_matched as matched

experiment = matched.experiment
v10, v11, v13 = matched.v10, matched.v11, matched.v13
KEYS = ['image', 'capture_id', 'region_id', 'source', 'path_id']
HARMONICS = [-4, -3, -2, -1, 1, 2, 3, 4]
SIZE = 1 + 3 * (3 + len(HARMONICS))


def source(read, name, optional=False):
    try:
        with read(name) as file:
            return file.read()
    except (FileNotFoundError, KeyError):
        if optional:
            return b''
        raise


def table(data, columns):
    return pd.read_csv(io.BytesIO(data), usecols=columns, dtype={k: str for k in KEYS})


def descriptors(read, images, cache):
    geometry = source(read, 'visometra/geometry.csv')
    fourier = source(read, 'visometra/fourier.csv')
    edges = source(read, 'depth/image-outlines.csv', optional=True)
    digest = hashlib.sha256(json.dumps(images).encode())
    for data in (geometry, fourier, edges):
        digest.update(hashlib.sha256(data).digest())
    path = cache / ('shape_v1_' + digest.hexdigest() + '.npy')
    if path.is_file():
        return np.load(path, allow_pickle=False), True

    geom = table(geometry, KEYS + ['width', 'height', 'closed', 'method', 'length_px', 'area_px2'])
    coef = table(fourier, KEYS + ['frequency', 'amplitude'])
    coef = coef[coef.frequency.isin(HARMONICS)].pivot(index=KEYS, columns='frequency', values='amplitude')
    names = [f'amp_{h}' for h in HARMONICS]
    coef = coef.reindex(columns=HARMONICS).set_axis(names, axis=1).reset_index()
    merged = geom.merge(coef, on=KEYS, how='inner', validate='one_to_one')
    if not edges:
        # Without closure metadata retain length and Fourier features.
        merged['area_valid'] = False
    else:
        edge = table(edges, KEYS + ['camera_edge_closure'])
        edge['flag'] = edge.camera_edge_closure.astype(str).str.lower().isin(['1', '1.0', 'true'])
        flags = edge.groupby(KEYS, dropna=False).flag.max().reset_index()
        merged = merged.merge(flags, on=KEYS, how='left', validate='one_to_one')
        merged['area_valid'] = (
            merged.closed.astype(str).str.lower().isin(['true', '1', '1.0'])
            & merged.flag.eq(False)
            & ~merged.method.str.contains('window|camera.edge', case=False, na=True)
            & np.isfinite(merged.area_px2)
        )
    merged = merged[merged.image.isin(images)].copy()
    if merged.empty:
        raise ValueError('No frame-aligned matches between geometry.csv and fourier.csv')
    if (merged[['width', 'height']] <= 0).any().any():
        raise ValueError('Invalid geometry image size')
    merged['diagonal'] = np.hypot(merged.width, merged.height)
    merged['area'] = np.where(merged.area_valid, merged.area_px2.abs() / (merged.width * merged.height), 0)
    merged['length'] = merged.length_px / merged.diagonal
    merged[names] = merged[names].div(merged.diagonal, axis=0)
    by_image = dict(tuple(merged.sort_values(['length', 'region_id', 'path_id'],
                                             ascending=[False, True, True]).groupby('image', sort=False)))
    features = np.zeros((len(images), SIZE), dtype=np.float32)
    for i, image in enumerate(images):
        paths = by_image.get(image)
        if paths is not None:
            features[i, 0] = np.log1p(len(paths))
            values = paths[['length', 'area', 'area_valid', *names]].head(3).to_numpy(dtype=float)
            features[i, 1:1 + values.size] = np.where(np.isfinite(values), values, 0).ravel()
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False, suffix='.npy') as file:
        temp = Path(file.name)
        np.save(file, features, allow_pickle=False)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return features, False


class ShapeWindows(Dataset):
    def __init__(self, points, features):
        self.points, self.features = points, features

    def __len__(self):
        return len(self.points)

    def __getitem__(self, i):
        episode, past, *_ = self.points.base.rows[i]
        return (*self.points[i], torch.from_numpy(self.features[episode][past]))


def collate(batch):
    return (*v13.collate([x[:-1] for x in batch]), default_collate([x[-1] for x in batch]))


class ShapeModel(v13.PointHybrid):
    def __init__(self, reference):
        super().__init__()
        self.load_state_dict(reference.state_dict())
        old = self.temporal
        self.shape = nn.Sequential(nn.Linear(SIZE, 32), nn.ReLU(), nn.Linear(32, 16))
        self.temporal = nn.GRU(old.input_size + 16, old.hidden_size, batch_first=True)
        with torch.no_grad():
            self.temporal.weight_ih_l0.zero_()
            self.temporal.weight_ih_l0[:, :old.input_size].copy_(old.weight_ih_l0)
            for name in ('weight_hh_l0', 'bias_ih_l0', 'bias_hh_l0'):
                getattr(self.temporal, name).copy_(getattr(old, name))

    def forward(self, rgb, outline, past, future, prior, points, indices, shape):
        past = torch.cat([past, self.shape(shape.to(past.device))], dim=-1)
        return super().forward(rgb, outline, past, future, prior, points, indices)


def prepare(run, meta, cache):
    split = pd.read_csv(run / 'episode_split.csv')
    readers = dict(v10.discover([Path(root) for root in meta['training_roots']]))
    episodes, features = [], []
    for row in split.itertuples(index=False):
        read = readers[row.episode]
        episode = v10.load_episode(row.episode, read)
        episode['read'] = read
        if experiment.signature(episode) != row.telemetry_sha256:
            raise ValueError('Episode changed since V14: ' + row.episode)
        images = episode['data'].image.astype(str).tolist()
        feat, hit = descriptors(read, images, cache)
        features.append(feat)
        episodes.append(episode)
        area_frames = int((feat[:, 3::11] > 0).any(axis=1).sum())
        print(f'Episode {len(episodes)}/{len(split)} | shape cache {"hit" if hit else "built"} | area valid in {area_frames}/{len(images)} frames', flush=True)
    inputs = experiment.build_inputs(episodes, meta['calibration_forward'],
                                     meta['calibration_turn'], 'development')
    datasets = []
    for role in ('train', 'validation'):
        ids = set(split.index[split.split == role])
        base = v10.WindowSet(episodes, ids)
        if len(base) != meta[role + '_windows'] or len(ids) != meta[role + '_episodes']:
            raise ValueError('Saved split counts changed for ' + role)
        points = v13.PointWindows(base, episodes, *inputs[:2], inputs[3], inputs[2])
        datasets.append(ShapeWindows(points, features))
    return datasets


def predict(model, batch, device, shape):
    rgb, outline, past, future, target, prior = [x.to(device) for x in batch[:6]]
    extra = batch[6:] if shape else batch[6:8]
    return model(rgb, outline, past, future, prior, *extra), target


@torch.no_grad()
def evaluate(model, loader, device, shape, episode_ids):
    model.eval()
    result = []
    for batch in loader:
        logits, target = predict(model, batch, device, shape)
        pred, truth = logits > 0, target > .5
        axes = (2, 3, 4)
        iou = ((pred & truth).sum(axes) + 1) / ((pred | truth).sum(axes) + 1)
        mae = (pred != truth).float().mean(axes)
        result.append(torch.stack((iou, mae), dim=-1).cpu().numpy())
    rows = np.concatenate(result)
    return np.stack([rows[episode_ids == idx].mean(axis=0) for idx in np.unique(episode_ids)])


def train(model, train_set, valid_set, args, meta, out, label, device, shape):
    seed = meta['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, generator=order, collate_fn=collate)
    valid = DataLoader(valid_set, batch_size=args.batch_size, collate_fn=collate)
    episode_ids = np.array([row[0] for row in valid_set.points.base.rows])
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    best, history = -1., []
    for epoch in range(args.epochs + 1):
        losses = []
        if epoch:
            model.train()
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                logits, target = predict(model, batch, device, shape)
                loss = v11.hybrid_loss(logits, target)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                losses.append(loss.item())
        values = evaluate(model, valid, device, shape, episode_ids)
        score = float(values[:, -1, 0].mean())
        if score > best:
            best, best_values, best_epoch = score, values, epoch
            torch.save(model.state_dict(), out / (label + '.pt'))
        history.append({'epoch': epoch, 'loss': np.mean(losses) if losses else None, 'iou_1s': score})
        pd.DataFrame(history).to_csv(out / (label + '_training.csv'), index=False)
        print(f'{label} epoch {epoch}/{args.epochs} | validation IoU at 1 s {score:.4f}', flush=True)
    model.cpu()
    return best_values, best_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v14-run', type=Path)
    parser.add_argument('--cache', type=Path, default=Path('dataset_cache'))
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('epochs and batch-size must be positive')
    run = args.v14_run or matched.latest_run()
    meta = json.loads((run / 'run_metadata.json').read_text())
    train_set, valid_set = prepare(run, meta, args.cache)
    reference = v13.PointHybrid()
    reference.load_state_dict(torch.load(run / 'point_model.pt', weights_only=True, map_location='cpu'))
    torch.manual_seed(meta['seed'])
    shape = ShapeModel(reference)
    out = Path('v15_shape_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Device', device, '| output', out.resolve(), flush=True)
    control, epoch_a = train(copy.deepcopy(reference), train_set, valid_set, args, meta, out, 'control', device, False)
    variant, epoch_b = train(shape, train_set, valid_set, args, meta, out, 'shape', device, True)
    base = valid_set.points.base
    ids = sorted({row[0] for row in base.rows})
    records = []
    for i, idx in enumerate(ids):
        for k, h in enumerate(v10.HORIZONS):
            a, b = control[i, k], variant[i, k]
            records.append(dict(episode=base.episodes[idx]['name'], horizon_s=round(float(h), 2),
                                control_iou=a[0], shape_iou=b[0], gain=b[0]-a[0],
                                control_mae=a[1], shape_mae=b[1]))
    detail = pd.DataFrame(records)
    detail.to_csv(out / 'validation_episodes.csv', index=False)
    summary = detail.groupby('horizon_s').mean(numeric_only=True)
    summary['shape_wins'] = detail.gain.gt(0).groupby(detail.horizon_s).sum()
    summary.to_csv(out / 'comparison.csv')
    (out / 'run.json').write_text(json.dumps(dict(reference=str(run.resolve()), epochs=args.epochs,
        batch_size=args.batch_size, control_best_epoch=epoch_a, shape_best_epoch=epoch_b), indent=2))
    print(summary.round(4).to_string())
    print('Output', out.resolve())


if __name__ == '__main__':
    main()
