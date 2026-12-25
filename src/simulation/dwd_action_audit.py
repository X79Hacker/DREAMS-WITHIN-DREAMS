"""Frozen-checkpoint action intervention audit for DWD residual pilot.
Run in the DWD project root. Never overwrites the training checkpoint.
Shuffled commands are compared to the recorded factual future, not to
simulator counterfactual ground truth. No retraining is performed.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import train_pilot as pilot
from dwd_residual_tiny_fit import ResidualDream, prepare, ORDER
from dwd_residual_pilot import evaluate


def shuffled_rows(rows, rng):
    """Replace whole command trajectories by those from another episode.
    Keep the recipient's geometry, targets and time intervals unchanged.
    Donors are sampled independently (with replacement).
    """
    out = []
    diffs = []
    for r in rows:
        eligible = [s for s in rows if s['episode'] != r['episode']
                    and s['actions'].shape == r['actions'].shape]
        if not eligible:
            raise RuntimeError('Need a compatible donor from another episode')
        donor = eligible[int(rng.integers(len(eligible)))]
        a = donor['actions']
        diffs.append(float((a-r['actions']).abs().mean()))
        out.append({**r, 'actions': a})
    return out, dict(mean_abs_command_change=float(np.mean(diffs)),
                     unchanged_windows=int(sum(d==0 for d in diffs)))


def report(label, m, reference):
    print(f"{label:25s} | Shape: {m['shape_px']:8.2f} px | "
          f"Step 10: {m['per_horizon'][str(pilot.HORIZON)]['shape_px']:8.2f} px | "
          f"Delta vs correct: {m['shape_px']-reference:+8.2f} px")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=Path('results/dwd_residual_pilot_2000w'))
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--seed', type=int, default=123)
    args=p.parse_args()
    if args.repeats<1: p.error('--repeats must be positive')
    saved=json.loads((args.run/'windows.json').read_text(encoding='utf-8'))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pilot.DEVICE=device
    pilot.seed_everything()
    dataset=pilot.PilotDataset('validation', len(saved['validation']))
    rows=prepare((dataset[i] for i in range(len(dataset))), 'cpu')
    actual_ids=[[r['episode'],r['start']] for r in rows]
    if actual_ids!=saved['validation']:
        raise RuntimeError('Validation window IDs/order differ from the saved run; aborting')
    if {r[0] for r in saved['train']} & {r[0] for r in actual_ids}:
        raise RuntimeError('Train/validation episode overlap')
    ckpt=torch.load(args.run/'best.pt',map_location='cpu',weights_only=True)
    state=ckpt['model_state_dict']
    model=ResidualDream(state['scale'].reshape(-1)).to(device)
    model.load_state_dict(state)
    recon=pilot.FourierLoss(order=ORDER,samples=256).to(device)
    correct=evaluate(model,rows,recon,device)
    if abs(correct['shape_px']-ckpt['metrics']['shape_px'])>0.1:
        raise RuntimeError('Checkpoint metric reproduction failed (tolerance 0.1 px)')
    print(f"Checkpoint epoch: {ckpt['epoch']} | Windows: {len(rows)} | Frames: {correct['frames']}")
    print(f"Persistence: {correct['persistence_px']:.4f} px")
    report('Correct commands',correct,correct['shape_px'])
    zero=evaluate(model,[{**r,'actions':torch.zeros_like(r['actions'])} for r in rows],recon,device)
    report('Zero command features',zero,correct['shape_px'])
    rng=np.random.default_rng(args.seed)
    trials=[]
    for k in range(args.repeats):
        altered, info=shuffled_rows(rows,rng)
        m=evaluate(model,altered,recon,device)
        report(f'Cross-episode shuffle {k+1}',m,correct['shape_px'])
        print('  Command change:', info)
        trials.append(dict(metrics=m,**info))
    values=[t['metrics']['shape_px'] for t in trials]
    print(f"Shuffle mean: {np.mean(values):.4f} px | SD across shuffles: {np.std(values):.4f} px")
    print(f"Shuffle mean delta vs correct: {np.mean(values)-correct['shape_px']:+.4f} px")
    out=args.run/'action_audit.json'
    if out.exists():
        i=2
        while (args.run/f'action_audit_{i}.json').exists(): i+=1
        out=args.run/f'action_audit_{i}.json'
    out.write_text(json.dumps(dict(epoch=ckpt['epoch'],seed=args.seed,correct=correct,
                                  zero=zero,shuffles=trials,shuffle_mean_px=float(np.mean(values)),
                                  shuffle_sd_px=float(np.std(values))),indent=2,allow_nan=False),encoding='utf-8')
    print('Saved to:',out.resolve())
    print('Diagnostic only: interventions are scored against factual recorded targets.')

if __name__=='__main__': main()
