"""V70B. What broke feedback? Matched development-only ablations of V70A.

Requires dwd_v70a.py and its dependencies in the project directory.
python -u dwd_v70b.py --smoke
python -u dwd_v70b.py
The observed 1024-byte packet, decoder, anchor, action plan and final pose
are identical across arms. Only the transient current-point input changes.
No training, no new dataset, no test access. Logged commands and times are
supplied plans. Historical-only support is a proxy for past observations.
"""
import argparse
from datetime import datetime
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import dwd_v70a as old

a, b, v, w, p, c = old.a, old.b, old.v, old.w, old.p, old.c
ARMS = {
    'fourier': 'Direct V70A forecast with actual anchor points',
    'packet_only': 'No current points at the final read, packet intact',
    'regrid': 'Only crop and quantize anchor points at previous predicted poses',
    'one_feedback': 'Feed just the previous direct boundary into the final read',
    'recursive': 'V70A, replace current with each preceding predicted boundary',
    'both_final': 'Restore anchor points alongside the SAME recursive prior at final read',
}
PAIRS = [('recursive','fourier'), ('packet_only','fourier'), ('regrid','fourier'),
         ('one_feedback','fourier'), ('recursive','one_feedback'),
         ('recursive','packet_only'), ('both_final','recursive'), ('both_final','fourier')]


def check(ok, what):
    if not ok:
        raise ValueError(what)


def poses(pt, pp, py, pc, dt, commands, h, cal, motion):
    # Prefix lengths match V70A exactly, even with nonuniform timestamps.
    stages = []
    for k in sorted(motion):
        if k > h:
            continue
        d, u = old.prefix(dt, commands, k/h) if k < h else (dt, commands)
        f, m, angle, plan = a.motion_input(pt, pp, py, pc, d, u, k, cal)
        q = a.predict(motion[k], f)
        center = pp[-1] + (m + complex(*q[:2])) * np.exp(1j * py[-1])
        stages.append((k, center, py[-1]+angle+q[2], plan))
    check(stages and stages[-1][0] == h, 'Missing endpoint pose')
    return stages


@torch.inference_mode()
def forecast(net, packet, observed, now, stages, device):
    # Only past packet, anchor observation and planned poses are accessible.
    def read(points, stage):
        _, center, heading, plan = stage
        x = p.retrieve(packet, points, now, center, heading)
        logits = net(torch.from_numpy(x[None]).to(device),
                     torch.from_numpy(plan[None]).to(device))[0, 0].cpu().numpy()
        check(np.isfinite(logits).all(), 'Non-finite logits')
        return logits >= 0, x[0] > 0

    rec = regrid = once = observed
    for idx, stage in enumerate(stages[:-1]):
        _, center, heading, _ = stage
        pred, _ = read(rec, stage)
        rec = old.world_points(pred, center, heading)
        row, col, _ = p.grid_indices(regrid, center, heading)
        mask = np.zeros((120,120), bool)
        mask[row, col] = True
        regrid = old.world_points(mask, center, heading)
        if idx == len(stages)-2:
            prev = pred if idx == 0 else read(observed, stage)[0]
            once = old.world_points(prev, center, heading)
    inputs = dict(fourier=observed, packet_only=np.empty(0, complex),
                  regrid=regrid, one_feedback=once, recursive=rec,
                  both_final=np.concatenate((observed,rec)) if len(stages)>1 else observed)
    pred, currents = {}, {}
    for name, points in inputs.items():
        pred[name], currents[name] = read(points, stages[-1])
    real, synthetic = currents['fourier'], currents['recursive']
    check(np.array_equal(real | synthetic, currents['both_final']), 'Union mismatch')
    if len(stages) == 1:
        for name in ('regrid','one_feedback','recursive','both_final'):
            check(np.array_equal(pred[name],pred['fourier']), 'First stage mismatch')
    if len(stages) == 2:
        check(np.array_equal(pred['recursive'],pred['one_feedback']), 'One-step mismatch')
    stats = dict(feedback_steps=len(stages)-1, anchor_cells=int(real.sum()),
                 recursive_input_cells=int(synthetic.sum()),
                 missing_anchor_cells=int((real & ~synthetic).sum()),
                 extra_input_cells=int((synthetic & ~real).sum()),
                 regrid_cells=int(currents['regrid'].sum()))
    return pred, stats


def verify_original(net, packet, obs, args, device, pred, last):
    for method in ('fourier','recursive'):
        mask, center, heading = old.forecast(net,packet,obs,*args,device,
                                             recursive=(method=='recursive'))
        check(abs(center-last[1]) < 1e-8 and abs(heading-last[2]) < 1e-8,
              'Endpoint drift vs V70A')
        check(np.array_equal(mask,pred[method]), 'Mask drift vs V70A: '+method)


def self_test():
    old.self_test()
    torch.manual_seed(56)
    net = w.Spatial().eval()
    points = np.linspace(-.6,.6,17)+.32j
    raw = c.update(p.empty(),points,0.,1024,'fourier_residual')
    check(len(raw)<=1024,'Packet too large')
    packet = c.expand(raw)
    t = np.linspace(0.,4.,41)
    past = (t, .07*t+.01j*t, .05*t, np.zeros((41,2)))
    dt = np.array([.09,.11]*25)
    cmds = np.full((50,2),.2)
    cal = np.zeros((6,2))
    cal[0,0],cal[1,1] = .6,.3
    n = len(a.motion_input(*past,dt,cmds,5.,cal)[0])
    motion = {h:(np.zeros(n),np.ones(n),np.zeros((n+1,3))) for h in a.HORIZONS}
    for h in a.HORIZONS:
        end = round(h*10)
        args = (*past,dt[:end],cmds[:end],h,cal,motion)
        steps = poses(*args)
        pred, stats = forecast(net,packet,points,t[-1],steps,'cpu')
        verify_original(net,packet,points,args,'cpu',pred,steps[-1])
        check(stats['feedback_steps']==len(steps)-1,'Stage count mismatch')
    check(packet==c.expand(raw),'Observed packet changed')
    print('V70B passed synthetic V70A mask and pose replay at all five horizons.')


def report(rows, out):
    df = pd.DataFrame(rows)
    df.to_csv(out/'windows.csv',index=False)
    ep = b.summarize(df)
    ep.to_csv(out/'seed_episodes.csv',index=False)
    cols = b.METRICS+['tp','fp','fn','pred','truth']
    avg = ep.groupby(['episode','horizon','region','method'])[cols].mean().reset_index()
    avg.to_csv(out/'episodes.csv',index=False)
    s = avg.groupby(['horizon','region','method'])[cols].mean()
    s.to_csv(out/'summary.csv')
    rng = np.random.default_rng(7002)
    paired = []
    for (h,reg), g in avg.groupby(['horizon','region']):
        table = g.pivot(index='episode',columns='method',values='dice')
        for k, ref in PAIRS:
            x = (table[k]-table[ref]).dropna().to_numpy()*100
            n = len(x)
            if not n:
                continue
            low,high = (np.percentile(x[rng.integers(n,size=(5000,n))].mean(1),
                                      [2.5,97.5]) if n>1 else (np.nan,np.nan))
            paired.append(dict(horizon=h,region=reg,method=k,reference=ref,
                               episodes=n,wins=int((x>0).sum()),gain_pp=x.mean(),
                               low_pp=low,high_pp=high))
    pp = pd.DataFrame(paired)
    pp.to_csv(out/'paired.csv',index=False)
    print('\nHistorical-only Dice, development only')
    print(s.xs('historical_only',level='region').dice.unstack().round(4).to_string())
    print('\nFull-grid Dice')
    print(s.xs('full',level='region').dice.unstack().round(4).to_string())
    if (2.,'historical_only') in s.index.droplevel('method'):
        print('\n2s historical-only, equal episode means after averaging seeds')
        print(s.loc[(2.,'historical_only')].round(4).to_string())
        if not pp.empty:
            print(pp[(pp.horizon==2)&(pp.region=='historical_only')].round(4).to_string(index=False))
    print('Descriptive episode bootstrap only. One episode cannot estimate uncertainty.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=old.g.DEFAULT,help='Original V60B folder')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--cpu',action='store_true')
    cfg = ap.parse_args()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    self_test()
    if cfg.self_test:
        return
    device = 'cpu' if cfg.cpu or not torch.cuda.is_available() else 'cuda'
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    run = cfg.run.resolve()
    train,val,seeds,_,refs,expected,hashes,cal = a.load_run(run.parent,cfg.smoke,device)
    split = pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    check(set(split.role)=={'train','val'} and not split.sha256.duplicated().any()
          and set(split[split.role=='train'].sha256)==set(train.sha256)
          and set(split[split.role=='val'].sha256)=={k[0] for k in expected}
          and not any('bev model1' in str(x).lower() for x in split.path),
          'Unexpected split')
    files = [run/f for f in ('split.csv','motion_residual.npz','motion_train_windows.csv','windows.csv')]
    check(set(pd.read_csv(files[2]).episode)==set(train.sha256),'Motion training IDs differ')
    with np.load(files[1],allow_pickle=False) as z:
        motion = {float(h):(z['means'][i],z['stds'][i],z['coefficients'][i])
                  for i,h in enumerate(z['horizons'])}
    check(set(motion)==set(a.HORIZONS),'Unexpected horizons')
    nets = {}
    for seed in seeds:
        path = run/f'seed_{seed}'/'matched.pt'
        files.append(path)
        net = w.Spatial()
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['learned_fourier_1024B'])
        nets[seed] = net.to(device).eval()
    hashes.update({str(f):a.sha(f) for f in files})
    out = run/('v70b_'+('smoke_' if cfg.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    protocol = dict(arms=ARMS,primary='recursive vs fourier, 2s historical_only Dice',
                    secondary=PAIRS[1:],smoke=cfg.smoke,device=device,seeds=list(seeds),
                    hashes=hashes,packet_cap_bytes=1024,threshold=0,
                    support='fixed historical proxy',development_only=True)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print('Output',out,'Device',device,'Seeds',seeds)
    rows, diagnostics, usage, seen = [], [], [], set()
    for r in val.itertuples(index=False):
        print('Development',r.episode,flush=True)
        d,t,pos,yaw,cmd = v.telemetry(r)
        records = {v.key(z['image']):z for z in v.load(Path(r.path)/'world_model/index.json')['records']}
        clouds = w.depth(Path(r.path),d,t,records)
        data = sorted(b.a.read(r,cal),key=lambda z:z[4][1])
        packet, cursor = p.empty(), 0
        for x,u,y,_,key in (data[:10] if cfg.smoke else data):
            sig,i,j,h = key
            check(sig==r.sha256 and key in expected and key not in seen,'Window mismatch')
            seen.add(key)
            while cursor < i:
                packet = c.update(packet,clouds[cursor],float(t[cursor]),1024,'fourier_residual')
                check(len(packet)<=1024,'Packet cap exceeded')
                usage.append(dict(episode=sig,frame=cursor,bytes=len(packet),**c.packet_stats(packet)))
                cursor += 1
            check(cursor==i,'Noncausal packet')
            expanded = c.expand(packet)
            args = (t[:i+1],pos[:i+1],yaw[:i+1],cmd[:i+1],np.diff(t[i:j+1]),cmd[i:j],h,cal,motion)
            stages = poses(*args)
            check(np.array_equal(stages[-1][-1],u),'Plan mismatch')
            truth = y[0]>0
            masks = b.region_masks(torch.from_numpy(x[None]),(y[2]>0)[None])
            for reg,mask in masks.items():
                ref = refs[seeds[0]].loc[(*key,reg)]
                check(int(ref.truth)==int((truth & mask[0]).sum()) and
                      int(ref.valid_cells)==int(mask.sum()),'Support or target mismatch')
            for seed, net in nets.items():
                pred, stats = forecast(net,expanded,clouds[i],float(t[i]),stages,device)
                if cfg.smoke or len(seen)==1:
                    verify_original(net,expanded,clouds[i],args,device,pred,stages[-1])
                base = dict(seed=seed,episode=sig,anchor=i,target=j,horizon=h)
                diagnostics.append(dict(**base,**stats))
                for name, prediction in pred.items():
                    for reg,mask in masks.items():
                        rows.append(dict(**base,task='perimeter',region=reg,method=name,
                                         **b.counts(prediction,truth,mask[0])))
            check(expanded==c.expand(packet),'Packet changed during forecast')
        print('Windows',len(seen),flush=True)
    check(seen and (cfg.smoke or seen==expected),'Incomplete validation windows')
    check(all(a.sha(f)==digest for f,digest in hashes.items()),'Source files changed')
    pd.DataFrame(usage).to_csv(out/'packet_updates.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(out/'inputs.csv',index=False)
    report(rows,out)
    print('Protected hashes and window checks passed. Development only. Saved',out)


if __name__=='__main__':
    main()
