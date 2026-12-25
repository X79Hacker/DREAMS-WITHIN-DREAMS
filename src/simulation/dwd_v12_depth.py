"""V12 controlled ablation: V11 hybrid + historical sparse depth channels.

Inputs retain V11's five RGB/outline history frames, history actions, future
commands, and projected flat-road geometry prior. This version adds three maps
per history frame at RGB resolution: normalized camera-forward depth, a
validity mask, and a sample-count channel. Depth
is reconstructed from recorded ray-hit XYZ and pixel coordinates using
command-integrated pose aligned at the episode's known reset pose; no later
ground-truth pose or future outline is read as input.

Uses the exact train/validation/test episode split from a completed V10 run.
Initializes from a completed V11 checkpoint, selects by validation IoU, and
reports V11 vs V12 on the V10 test split. That test split has already informed
prior model work, so treat this as an engineering ablation; use a fresh locked
split for a final paper claim.

Example (Windows CMD):
  python dwd_v12_depth.py "C:\\world model" "C:\\world model1" "C:\\world models" --v10-run "C:\\Dreams-Within-Dreams\\v10_image_outline_20261212_211335" --v11-run "C:\\Dreams-Within-Dreams\\v11_geometry_image_hybrid_20261213_155415"
"""
from pathlib import Path
from datetime import datetime
import argparse, hashlib, json, random
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import dwd_v10b_image_outline as v10
import dwd_v11_geometry_image_hybrid as v11

DEPTH_MAX_M = 20.0
DEPTH_H = v10.IMG_H
DEPTH_W = v10.IMG_W


def csv_read(read, name):
    """Read a CSV through the episode's folder/ZIP reader."""
    with read(name) as f:
        return pd.read_csv(f, encoding='utf-8-sig')


def load_split_episodes(roots, split):
    required = set().union(*(set(split[k]) for k in ('train', 'validation', 'test')))
    by_name = {}
    signatures = {}
    for label, read in v10.discover(roots):
        if label not in required:
            continue
        ep = v10.load_episode(label, read)
        ep['read'] = read
        pose = ep['data'][['sim_time_s', 'gt_x_m', 'gt_y_m', 'gt_yaw_deg']].to_numpy(float)
        sig = hashlib.sha256(pose.tobytes()).hexdigest()
        if sig in signatures:
            raise ValueError(f"Duplicate telemetry in selected split: {label} and {signatures[sig]}")
        signatures[sig] = label
        by_name[label] = ep
        print(f"Loaded split episode {len(by_name)}/{len(required)}: {label}", flush=True)
    missing = required - set(by_name)
    if missing:
        raise SystemExit("Could not reload V10 split episodes: " + repr(sorted(missing)[:8]))
    return by_name


def read_camera(ep):
    d = ep['data']; read = ep['read']
    side = 'depth/frames/' + Path(str(d.image.iloc[0])).name + '.json'
    with read(side) as f:
        cam = json.loads(f.read())['camera']
    if cam.get('width') != 1920 or cam.get('height') != 1080:
        raise ValueError('Expected 1920x1080 camera metadata')
    if any(cam.get('D', [])) or any(cam.get('mount_yaw_pitch_roll_deg', [])):
        raise ValueError('Depth rasterization requires a level, undistorted camera')
    return (cam['width'], cam['height'], cam['fx'], cam['fy'], cam['cx'], cam['cy'],
            *cam['mount_body_xyz_m'])


def depth_maps_for_episode(ep, trajectory, camera):
    """Rasterize observed ray hits at their own image/frame into sparse depth maps.

    Returned depth is the forward camera-local coordinate in metres, linearly
    clipped to [0, DEPTH_MAX_M] and normalized to [0,1]. Empty pixels stay zero;
    the separate validity map distinguishes missing samples from zero depth.
    """
    d = ep['data']; read = ep['read']
    depth = csv_read(read, 'depth/image-samples.csv')
    required = {'image', 'world_x_m', 'world_z_m',
                'image_x_continuous_px', 'image_y_continuous_px'}
    missing = required - set(depth.columns)
    if missing:
        raise ValueError('depth/image-samples.csv missing columns: ' + repr(sorted(missing)))
    if depth.empty:
        raise ValueError('depth/image-samples.csv is empty')

    fw, fh, fx, fy, cx, cy, mf, ml, mount_h = camera
    pos, angle = trajectory
    # Ray hits are stored in world coordinates, while the command-integrated
    # path starts at a local origin. Align it once at the known episode reset;
    # thereafter the per-frame camera path is integrated from commands.
    yaw0 = np.deg2rad(float(d.gt_yaw_deg.iloc[0]))
    origin = float(d.gt_x_m.iloc[0]) + 1j * float(d.gt_y_m.iloc[0])
    pos = origin + pos * np.exp(1j * yaw0)
    angle = angle + yaw0
    frame_ids = pd.Index(d.image.astype(str)).get_indexer(depth.image.astype(str))
    if np.any(frame_ids < 0):
        raise ValueError('Depth sample image names do not match data.csv')

    wx = depth.world_x_m.to_numpy(float)
    wz = depth.world_z_m.to_numpy(float)
    px = depth.image_x_continuous_px.to_numpy(float)
    py = depth.image_y_continuous_px.to_numpy(float)
    finite = np.isfinite(wx) & np.isfinite(wz) & np.isfinite(px) & np.isfinite(py)
    ids = frame_ids[finite]
    wx = wx[finite]; wz = wz[finite]; px = px[finite]; py = py[finite]

    rot = np.exp(1j * angle[ids])
    cam_xy = pos[ids] + (mf + 1j * ml) * rot
    hit_xy = wx - 1j * wz
    local = (hit_xy - cam_xy) * np.conj(rot)
    z = local.real
    inside = (z > 0.05) & (z <= 100.) & (px >= 0) & (px < fw) & (py >= 0) & (py < fh)
    ids = ids[inside]; px = px[inside]; py = py[inside]; z = z[inside]

    maps = np.zeros((len(d), 3, DEPTH_H, DEPTH_W), dtype=np.float32)
    # At 160x90, each depth cell is aligned with one RGB pixel. Keep the nearest
    # ray hit in a cell, and retain collision density in a separate count map.
    ix = np.floor(px * DEPTH_W / fw).astype(int)
    iy = np.floor(py * DEPTH_H / fh).astype(int)
    flat_ids = ids * (DEPTH_H * DEPTH_W) + iy * DEPTH_W + ix
    flat_depth = np.full(len(d) * DEPTH_H * DEPTH_W, np.inf, dtype=np.float32)
    np.minimum.at(flat_depth, flat_ids, np.minimum(z, DEPTH_MAX_M) / DEPTH_MAX_M)
    flat_count = np.zeros(len(d) * DEPTH_H * DEPTH_W, dtype=np.uint16)
    np.add.at(flat_count, flat_ids, 1)
    valid_flat = np.isfinite(flat_depth)
    depth_flat = np.zeros_like(flat_depth)
    depth_flat[valid_flat] = flat_depth[valid_flat]
    maps[:, 0] = depth_flat.reshape(len(d), DEPTH_H, DEPTH_W)
    maps[:, 1] = valid_flat.reshape(len(d), DEPTH_H, DEPTH_W).astype(np.float32)
    maps[:, 2] = (np.log1p(flat_count.reshape(len(d), DEPTH_H, DEPTH_W).astype(np.float32))
                  / np.log1p(40.)).clip(0., 1.)
    return maps


class DepthHybridWindows(Dataset):
    def __init__(self, base, episodes, trajectories, depth_maps, geometry_cameras, split_name):
        self.base = base
        self.geometry = []
        self.depth_history = []
        valid_cells = 0; total_cells = 0
        for n, (ei, past, future, ha, fa) in enumerate(base.rows):
            if n % 250 == 0:
                print(f'{split_name}: depth/geometry windows {n+1}/{len(base)}', flush=True)
            ep = episodes[ei]; name = ep['name']
            geom = v11.make_geometry_prior(ep, past, future, trajectories[name], geometry_cameras[name])
            self.geometry.append(geom)
            hist = depth_maps[name][past]
            self.depth_history.append(hist)
            valid_cells += int(hist[:, 1].sum())
            total_cells += int(hist[:, 1].size)
        self.depth_coverage = valid_cells / max(total_cells, 1)
        print(f'{split_name}: depth valid-cell fraction {self.depth_coverage:.6f}', flush=True)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, n):
        rgb, outline, ha, fa, target = self.base[n]
        geom = torch.from_numpy(self.geometry[n].copy()).float()[:, None] / 255.
        depth = torch.from_numpy(self.depth_history[n].copy()).float()
        return rgb, outline, ha, fa, target, geom, depth


class DepthHybridNet(v11.HybridNet):
    """V11 with depth and validity channels in spatial and temporal encoders."""
    def __init__(self):
        super().__init__()
        self.e1 = v10.ConvBlock(8, 32, 2)  # RGB3 + outline + geometry + depth + valid + count
        self.time_enc = nn.Sequential(
            nn.Conv2d(7, 16, 5, 2, 2), nn.ReLU(),  # RGB3 + outline + depth + valid + count
            nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, rgb, outline, hist_action, future_action, geometry, depth_history):
        b, t = rgb.shape[:2]
        flat_rgb = rgb.reshape(b*t, 3, v10.IMG_H, v10.IMG_W)
        flat_outline = outline.reshape(b*t, 1, v10.MASK_H, v10.MASK_W)
        depth = depth_history[:, :, 0:1].reshape(b*t, 1, v10.IMG_H, v10.IMG_W)
        valid = depth_history[:, :, 1:2].reshape(b*t, 1, v10.IMG_H, v10.IMG_W)
        count = depth_history[:, :, 2:3].reshape(b*t, 1, v10.IMG_H, v10.IMG_W)
        up_outline = nn.functional.interpolate(flat_outline, size=(v10.IMG_H, v10.IMG_W), mode='nearest')

        temporal_input = torch.cat([flat_rgb, up_outline, depth, valid, count], dim=1)
        temporal_features = self.time_enc(temporal_input).reshape(b, t, 32)
        _, state = self.temporal(torch.cat([temporal_features, hist_action], dim=-1))
        hidden = state[-1]

        outputs = []
        for k in range(future_action.shape[1]):
            flat_geom = geometry[:, k].reshape(b, 1, v10.MASK_H, v10.MASK_W)
            up_geom = nn.functional.interpolate(flat_geom, size=(v10.IMG_H, v10.IMG_W), mode='nearest')
            # Each history frame is encoded spatially; the decoder uses current-frame skips.
            geom_frames = up_geom.repeat_interleave(t, dim=0)
            e1 = self.e1(torch.cat([flat_rgb, up_outline, geom_frames, depth, valid, count], dim=1))
            e2 = self.e2(e1); e3 = self.e3(e2); e4 = self.e4(e3)
            ctx = self.context(torch.cat([hidden, future_action[:, k]], dim=-1)).reshape(b, 128, 1, 1)
            bottleneck = e4.reshape(b, t, 128, 6, 10)[:, -1] + ctx
            u = nn.functional.interpolate(bottleneck, size=(12, 20), mode='bilinear', align_corners=False)
            u = self.d3(torch.cat([u, e3.reshape(b, t, 96, 12, 20)[:, -1]], dim=1))
            u = nn.functional.interpolate(u, size=(23, 40), mode='bilinear', align_corners=False)
            u = self.d2(torch.cat([u, e2.reshape(b, t, 64, 23, 40)[:, -1]], dim=1))
            u = nn.functional.interpolate(u, size=(45, 80), mode='bilinear', align_corners=False)
            u = self.d1(torch.cat([u, e1.reshape(b, t, 32, 45, 80)[:, -1]], dim=1))
            base_logits = torch.where(flat_geom > .5, 2., -2.)
            outputs.append(base_logits + self.out(u))
        return torch.stack(outputs, dim=1)


def initialize_from_v11(model, checkpoint):
    old = torch.load(checkpoint, map_location='cpu', weights_only=True)
    new = model.state_dict()
    for key, value in old.items():
        if key not in new:
            continue
        if value.shape == new[key].shape:
            new[key] = value
        elif key == 'e1.net.0.weight' and value.shape[1] + 3 == new[key].shape[1]:
            new[key][:, :value.shape[1]] = value
            new[key][:, value.shape[1]:].zero_()
        elif key == 'time_enc.0.weight' and value.shape[1] + 3 == new[key].shape[1]:
            new[key][:, :value.shape[1]] = value
            new[key][:, value.shape[1]:].zero_()
    model.load_state_dict(new)


def batch_metrics(model10, model12, loader, device):
    model10.eval(); model12.eval(); rows = []
    with torch.no_grad():
        for rgb, outline, ha, fa, target, geom, depth in loader:
            rgb=rgb.to(device); outline=outline.to(device); ha=ha.to(device); fa=fa.to(device)
            target=target.to(device); geom=geom.to(device); depth=depth.to(device)
            p10=model10(rgb,outline,ha,fa,geom).sigmoid() > .5
            p12=model12(rgb,outline,ha,fa,geom,depth).sigmoid() > .5
            truth=target > .5
            b=rgb.shape[0]
            for k,h in enumerate(v10.HORIZONS):
                for i in range(b):
                    inter10=(p10[i,k]&truth[i,k]).sum().float(); union10=(p10[i,k]|truth[i,k]).sum().float()
                    inter12=(p12[i,k]&truth[i,k]).sum().float(); union12=(p12[i,k]|truth[i,k]).sum().float()
                    mae10=(p10[i,k].float()-truth[i,k].float()).abs().mean().item()
                    mae12=(p12[i,k].float()-truth[i,k].float()).abs().mean().item()
                    row_index=len(rows)
                    # Episode/window IDs are attached by evaluating one episode-subset loader at a time.
                    rows.append({'horizon_s':float(h),'v11_iou':float((inter10+1)/(union10+1)),
                                 'v12_iou':float((inter12+1)/(union12+1)),
                                 'v11_pixel_mae':mae10,'v12_pixel_mae':mae12})
    return rows


def evaluate_by_episode(model11, model12, dataset, base, episodes, split_ids, batch_size, device):
    records=[]
    for name in split_ids:
        ei=next(i for i,e in enumerate(episodes) if e['name']==name)
        indices=[i for i,row in enumerate(base.rows) if row[0]==ei]
        if not indices:
            continue
        loader=DataLoader(torch.utils.data.Subset(dataset,indices),batch_size=batch_size,shuffle=False,num_workers=0)
        got=batch_metrics(model11,model12,loader,device)
        for row in got:
            row['episode']=name
            records.append(row)
        print('Evaluated',name,flush=True)
    return pd.DataFrame(records)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('roots',nargs='*',type=Path,default=[Path(r'C:\world model'),Path(r'C:\world model1'),Path(r'C:\world models')])
    ap.add_argument('--v10-run',type=Path,required=True,help='V10 run containing split.json')
    ap.add_argument('--v11-run',type=Path,required=True,help='V11 run containing hybrid_model.pt')
    ap.add_argument('--epochs',type=int,default=12); ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    split=json.loads((args.v10_run/'split.json').read_text(encoding='utf-8'))
    by_name=load_split_episodes(args.roots,split)
    episodes=list(by_name.values()); index={ep['name']:i for i,ep in enumerate(episodes)}
    train_names=split['train']; val_names=split['validation']; test_names=split['test']
    forward,turn=v11.fit_command_calibration([by_name[n] for n in train_names])
    print('Train-only command calibration',forward,turn,flush=True)

    cameras={}; geometry_cameras={}; trajectories={}; raw_depth_maps={}; coverage={}
    for name,ep in by_name.items():
        camera=read_camera(ep)
        cameras[name]=camera
        samples=csv_read(ep['read'],'depth/image-samples.csv')
        plane_values=samples.world_y_m.to_numpy(float) if 'world_y_m' in samples else np.array([])
        plane_ok=(len(plane_values)>0 and np.isfinite(plane_values).all()
                  and abs(float(np.median(plane_values))-.003)<=.0005
                  and float(np.ptp(plane_values))<=.001)
        geometry_cameras[name]=camera if plane_ok else None
        trajectories[name]=v11.estimated_trajectory(ep['data'],forward,turn)
        raw_depth_maps[name]=depth_maps_for_episode(ep,trajectories[name],camera)
        coverage[name]=float(raw_depth_maps[name][:,1].mean())
        print(f"Depth raster {name}: valid image-cell fraction {coverage[name]:.6f}; geometry prior {'enabled' if plane_ok else 'disabled'}",flush=True)

    train_ids={index[n] for n in train_names}; val_ids={index[n] for n in val_names}; test_ids={index[n] for n in test_names}
    train_base=v10.WindowSet(episodes,train_ids); val_base=v10.WindowSet(episodes,val_ids); test_base=v10.WindowSet(episodes,test_ids)
    if not len(train_base) or not len(val_base) or not len(test_base):
        raise SystemExit('No eligible windows in one or more saved split partitions.')
    train_ds=DepthHybridWindows(train_base,episodes,trajectories,raw_depth_maps,geometry_cameras,'train')
    val_ds=DepthHybridWindows(val_base,episodes,trajectories,raw_depth_maps,geometry_cameras,'validation')
    test_ds=DepthHybridWindows(test_base,episodes,trajectories,raw_depth_maps,geometry_cameras,'test')
    device='cuda' if torch.cuda.is_available() else 'cpu'; print('Device',device,flush=True)
    tr=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,num_workers=0,pin_memory=device=='cuda')
    va=DataLoader(val_ds,batch_size=args.batch_size,shuffle=False,num_workers=0)

    model11=v11.HybridNet().to(device)
    model11.load_state_dict(torch.load(args.v11_run/'hybrid_model.pt',map_location=device,weights_only=True)); model11.eval()
    model12=DepthHybridNet().to(device)
    initialize_from_v11(model12,args.v11_run/'hybrid_model.pt')
    opt=torch.optim.AdamW(model12.parameters(),lr=1e-4,weight_decay=1e-4)
    best=-float('inf'); best_state=None; history=[]
    for epoch in range(1,args.epochs+1):
        model12.train(); losses=[]
        for rgb,o,ha,fa,y,g,dpth in tr:
            rgb=rgb.to(device);o=o.to(device);ha=ha.to(device);fa=fa.to(device)
            y=y.to(device);g=g.to(device);dpth=dpth.to(device)
            opt.zero_grad(set_to_none=True)
            loss=v11.hybrid_loss(model12(rgb,o,ha,fa,g,dpth),y)
            loss.backward();nn.utils.clip_grad_norm_(model12.parameters(),1.)
            opt.step();losses.append(float(loss.detach()))
        model12.eval(); val_rows=[]
        with torch.no_grad():
            for rgb,o,ha,fa,y,g,dpth in va:
                rgb=rgb.to(device);o=o.to(device);ha=ha.to(device);fa=fa.to(device)
                y=y.to(device);g=g.to(device);dpth=dpth.to(device)
                pred=model12(rgb,o,ha,fa,g,dpth).sigmoid()>.5; truth=y>.5
                for k,h in enumerate(v10.HORIZONS):
                    inter=(pred[:,k]&truth[:,k]).sum((1,2,3)).float()
                    union=(pred[:,k]|truth[:,k]).sum((1,2,3)).float()
                    val_rows.extend([(float(h),float(x)) for x in ((inter+1)/(union+1))])
        val_score=float(pd.DataFrame(val_rows,columns=['h','iou']).groupby('h').iou.mean().mean())
        history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),'validation_macro_iou':val_score})
        print(f'Epoch {epoch}/{args.epochs} train {np.mean(losses):.4f} validation_macro_iou {val_score:.4f}',flush=True)
        if val_score>best:
            best=val_score;best_state={k:v.detach().cpu().clone() for k,v in model12.state_dict().items()}
    model12.load_state_dict(best_state); model12.eval()

    out=Path.cwd()/('v12_depth_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir()
    torch.save(best_state,out/'depth_model.pt')
    pd.DataFrame(history).to_csv(out/'training.csv',index=False)
    test_rows=evaluate_by_episode(model11,model12,test_ds,test_base,episodes,test_names,args.batch_size,device)
    test_rows.to_csv(out/'test_episode_metrics.csv',index=False)
    summary=test_rows.groupby('horizon_s')[['v11_iou','v12_iou','v11_pixel_mae','v12_pixel_mae']].mean()
    summary['iou_gain']=summary.v12_iou-summary.v11_iou
    summary['pixel_mae_gain']=summary.v11_pixel_mae-summary.v12_pixel_mae
    summary.to_csv(out/'test_summary.csv')
    result={'selected_epoch_by':'validation macro IoU','best_validation_macro_iou':best,
        'v10_split':str(args.v10_run),'v11_run':str(args.v11_run),'device':device,
        'depth_max_m':DEPTH_MAX_M,'depth_valid_cell_fraction_by_episode':coverage,
        'test_summary':summary.reset_index().to_dict('records'),
        'protocol':'V12 adds only historical/current sparse depth and validity maps to V11. The V10 episode split is reused. Simulator XYZ ray hits are converted to camera-forward depth using the command-integrated trajectory aligned once at the episode reset pose; later ground-truth poses, future depth samples, and future outlines are not model inputs. The existing test split has been inspected in earlier work and is an engineering ablation, not a fresh confirmatory test.'}
    (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('\nV11 vs V12 on saved test split')
    print(summary.to_string(float_format=lambda x:f'{x:.4f}'))
    print('Output',out.resolve())


if __name__=='__main__': main()
