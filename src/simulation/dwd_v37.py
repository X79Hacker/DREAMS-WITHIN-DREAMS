"""V37 adaptive boundary displacement. Run beside the v36_suite_* output folders.

python dwd_v37.py
python dwd_v37.py --run PATH_TO_V36 --clean-only
python dwd_v37.py --self-test

Dependencies: numpy, scipy, pandas, torch. No project imports or new simulator extraction.
The V36 base and guard stay frozen. Two small neural gates fit on the same development
calibration set V36 used. Reused simulator results are descriptive. Each gate uses
only forecast features at inference. Future points supervise calibration and scoring.
The primary comparison is adaptive vs guarded_half at 1 second on external_0.
"""
import argparse
import hashlib
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import expit, softmax
import torch
from torch import nn

HORIZONS = (0.5, 1.0)
STEPS = np.linspace(0., 1., 5, dtype=np.float32)
REQUIRED = ('calibration.npz', 'external_0.npz', 'postprocessor_0.5.pt', 'postprocessor_1.0.pt')

# V36 compatibility. Same raster, guard, pixel centers and empty-mask penalties.
def score(mask,ref,tree):
    pts=(np.argwhere(mask)[:,::-1]+.5)*6
    a=tree.query(pts)[0] if len(pts) else np.array([np.hypot(1920,1080)])
    b=cKDTree(pts).query(ref)[0] if len(pts) else a
    r=dict(empty=int(not len(pts)),cells=len(pts),chamfer=(a.mean()+b.mean())/2,gap95=np.quantile(b,.95))
    for t in (12,24):
        pr=(a<=t).mean()
        rec=(b<=t).mean()
        r.update({f'f1_{t}':2*pr*rec/max(pr+rec,1e-12),f'coverage_{t}':rec,f'precision_{t}':pr})
    return r

def xy(ids):
    return np.column_stack((ids%320,ids//320))

def keep(ids,risk,guard):
    ok=np.ones(len(ids),bool)
    n=int(.15*len(ids))
    if n:
        rm=np.argsort(-risk,kind='stable')[:n]
        ok[rm]=False
        if guard:
            dist=cKDTree(xy(ids[ok])).query(xy(ids[rm]))[0]
            ok[rm[dist>2]]=True
    return ok

def save_rows(path,rows):
    payload={}
    for i,(key,turn,ids,x,bad,ref,extra) in enumerate(rows):
        payload[str(i)+'x']=np.column_stack([ids,x,bad,extra]).astype('f')
        payload[str(i)+'r']=ref
    payload['index']=np.array([[*r[0],r[1],r[3].shape[1]] for r in rows],dtype=str)
    tmp=path.with_suffix('.pending.npz')
    np.savez(tmp,**payload)
    os.replace(tmp,path)

def load_rows(path):
    rows=[]
    with np.load(path,allow_pickle=False) as f:
        for i,(ep,j,h,turn,width) in enumerate(f['index']):
            p=f[str(i)+'x']; n=int(width)+1
            rows.append(((ep,int(j),float(h)),turn,p[:,0].astype(int),p[:,1:n],p[:,n].astype(bool),f[str(i)+'r'],p[:,n+1:]))
    return rows

def bound(v,limit):
    return v*np.minimum(1.,limit/np.maximum(1e-8,np.linalg.norm(v,axis=1)))[:,None]

def raster(points):
    mask=np.zeros((180,320),bool)
    p=np.rint(points).astype(int)
    mask[p[:,1].clip(0,179),p[:,0].clip(0,319)]=True
    return mask

def choose_run(path):
    options = [path] if path else sorted(Path.cwd().glob('v36_suite_*'), reverse=True)
    for run in options:
        if all((run / name).is_file() for name in REQUIRED):
            return run.resolve()
    details = ', '.join(n for n in REQUIRED if not options or not (options[0]/n).is_file())
    raise SystemExit('Missing V36 files: ' + details + '\nUse --run "C:\\path\\to\\v36_suite_..." '
                     'or finish the original V36 run. A CSV alone cannot reconstruct cell features.')


def inspect_index(path):
    with np.load(path, allow_pickle=False) as z:
        idx = z['index']
    keys = [(str(e), int(i), float(h)) for e, i, h, _, _ in idx]
    if len(set(keys)) != len(keys) or {k[2] for k in keys} != set(HORIZONS):
        raise ValueError(f'Duplicate rows or missing horizons in {path}')
    return keys


def ep_name(e):
    return e.replace(chr(92), '/').rstrip('/').split('/')[-1].casefold()


def load_base(file):
    ck = torch.load(file, map_location='cpu', weights_only=True)
    mu, sd = ck['mu'].numpy(), ck['sd'].numpy()
    net = nn.Sequential(nn.Linear(len(mu),64), nn.SiLU(), nn.Linear(64,32),
                        nn.SiLU(), nn.Linear(32,2))
    net.load_state_dict(ck['weights'])
    return tuple(t.numpy() for t in ck['logistic']), mu, sd, net.eval().requires_grad_(False)


def gate_net(width):
    net = nn.Sequential(nn.Linear(width,64), nn.SiLU(), nn.Linear(64,32),
                        nn.SiLU(), nn.Linear(32,len(STEPS)))
    # Equal mixing gives a half step before learning.
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


@torch.no_grad()
def context(ids, x, extra, base):
    """No reference, error flag, ground truth turn or future pose is accepted here."""
    (m,s,w), mu,sd, net = base
    risk = ((x-m)/s) @ w[:-1] + w[-1]
    good = keep(ids, risk, True)
    z = (np.c_[x,extra]-mu)/sd
    move = net(torch.as_tensor(z, dtype=torch.float32)).numpy()
    if not np.isfinite(move).all() or not np.isfinite(risk).all():
        raise ValueError('Nonfinite V36 features or displacement')
    p = xy(ids)[good]
    d = bound(move, 2.)[good]
    if not len(p):
        return p, d, None, None, None
    # Spatial neighbours of a retained cell. Ignore distant or opposite offsets.
    dist, jj = cKDTree(p).query(p, k=list(range(1,min(len(p),12)+1)))
    nearby = np.exp(-0.5*(dist/1.65)**2) * (dist <= 3.)
    unit = d / np.maximum(1.e-6, np.linalg.norm(d,axis=1,keepdims=True))
    agreement = np.sum(unit[:,None,:]*unit[jj],axis=2).clip(0.,1.)
    weights = nearby * agreement**2
    weights[:,0] = 1.
    weights /= weights.sum(axis=1,keepdims=True)
    neigh = nearby / nearby.sum(axis=1,keepdims=True)
    mean = (neigh[:,:,None]*d[jj]).sum(axis=1)
    length = np.linalg.norm(d,axis=1)
    support = (nearby>0).sum(axis=1)
    feat = np.c_[z[good], d, length, expit(risk[good]), mean, d-mean,
                 support, (neigh*agreement).sum(axis=1)]
    return p, d, feat.astype('f'), jj, weights


def teaching_targets(p, d, ref, select):
    """Soft labels over five move fractions. Train on rasterized outcomes.

    Penalize worsening the distance to real boundary points assigned to each
    cell in the guarded mask. This is a local proxy for preserving coverage.
    """
    trial = np.rint(p[:,None,:] + STEPS[None,:,None]*d[:,None,:])
    trial = (trial.clip([0,0],[319,179])+.5)*6
    dist = cKDTree(ref).query(trial[select])[0]
    # Smooth versions of the 12/24 HD pixel cutoffs plus a capped distance cost.
    def cost(t):
        return expit((t-24.)/4.) + .55*expit((t-12.)/3.) + .25*np.minimum(t/48.,1.)
    old, owner = cKDTree(trial[:,0]).query(ref)
    changed = np.linalg.norm(trial[owner]-ref[:,None,:], axis=2)
    harm = np.maximum(0., cost(changed)-cost(old)[:,None])
    cover = np.zeros((len(p),len(STEPS)))
    np.add.at(cover,owner,harm)
    cover /= np.maximum(1,np.bincount(owner,minlength=len(p)))[:,None]
    utility = -cost(dist) - 1.25*cover[select] - .07*(STEPS-.5)**2
    return softmax(utility/.10,axis=1).astype('f')


def fit_gate(rows, h, base, args, device, file):
    rng = np.random.default_rng(args.seed + round(h*10))
    parts = []
    for (ep,_,t),_,ids,x,_,ref,extra in rows:
        if t != h or not len(ids):
            continue
        p,d,feat,_,_ = context(ids,x,extra,base)
        take = rng.choice(len(p), size=min(384,len(p)), replace=False)
        parts.append((ep, feat[take], teaching_targets(p,d,ref,take)))
        if len(parts)%100 == 0:
            print(f'{h:g} s | prepared {len(parts)} calibration windows', flush=True)
    if not parts:
        raise ValueError(f'No usable calibration cells at {h} seconds')
    counts = Counter(ep for ep,_,_ in parts)
    X = np.concatenate([f for _,f,_ in parts])
    Y = np.concatenate([t for _,_,t in parts])
    W = np.concatenate([np.full(len(f),1./(counts[e]*len(f))) for e,f,_ in parts])
    mu = X.mean(0,dtype=float).astype('f')
    sd = X.std(0,dtype=float).clip(.001).astype('f')
    inputs = torch.tensor(((X-mu)/sd).clip(-6,6),device=device)
    targets = torch.tensor(Y,device=device)
    weight = torch.tensor(W/W.mean(),dtype=torch.float32,device=device)
    net = gate_net(X.shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01)
    for epoch in range(1,args.epochs+1):
        total = 0.
        for i in torch.randperm(len(X),device=device).split(args.batch_size):
            logp = net(inputs[i]).log_softmax(dim=1)
            loss = -((logp*targets[i]).sum(1)*weight[i]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.)
            opt.step()
            total += loss.item()*len(i)
        if not np.isfinite(total):
            raise ValueError('Nonfinite training loss')
        print(f'{h:g} s | epoch {epoch}/{args.epochs} | loss {total/len(X):.6f}',flush=True)
    torch.save(dict(weights=net.cpu().state_dict(),mu=torch.from_numpy(mu),sd=torch.from_numpy(sd),
                    steps=torch.from_numpy(STEPS), horizon=h),file)


def load_gate(file):
    ck = torch.load(file,map_location='cpu',weights_only=True)
    if not np.array_equal(ck['steps'].numpy(),STEPS):
        raise ValueError('Gate scale mismatch')
    net = gate_net(len(ck['mu']))
    net.load_state_dict(ck['weights'])
    return ck['mu'].numpy(),ck['sd'].numpy(),net.eval().requires_grad_(False)


@torch.no_grad()
def predict(ids,x,extra,base,gate):
    p,d,feat,jj,weights = context(ids,x,extra,base)
    masks = dict(v31b=raster(xy(ids)), guarded=raster(p),
                 guarded_half=raster(p+.5*d), guarded_move=raster(p+d))
    if len(p):
        mu,sd,net = gate
        z = torch.as_tensor(((feat-mu)/sd).clip(-6,6),dtype=torch.float32)
        alpha = net(z).softmax(1).numpy() @ STEPS
        if not np.isfinite(alpha).all():
            raise ValueError('Nonfinite predicted gate')
        # One local averaging step on strengths, preserving each displacement direction.
        smoothed = .5*alpha + .5*(weights*alpha[jj]).sum(1)
    else:
        alpha = smoothed = np.empty(0,dtype='f')
    masks['adaptive'] = raster(p+alpha[:,None]*d)
    masks['smooth'] = raster(p+smoothed[:,None]*d)
    return masks,alpha

def check_baselines(data, old_file):
    names = ['v31b','guarded','guarded_half','guarded_move']
    if not old_file.exists():
        print('V36 window CSV missing. Baselines recomputed, drift unverified.',flush=True)
        return None
    old = pd.read_csv(old_file,dtype={'episode':str},keep_default_na=False)
    keys = ['episode','window','horizon_s','model']
    def series(df):
        return df.loc[df.model.isin(names)].set_index(keys).f1_24.sort_index()
    a,b = series(old),series(data)
    if not a.index.is_unique or not a.index.equals(b.index):
        raise ValueError('V36 and V37 baseline window keys differ')
    diff = np.abs(a.to_numpy()-b.to_numpy())
    if not np.isfinite(diff).all():
        raise ValueError('Invalid F1 in baseline audit')
    print(f'Verified {len(diff)} V36 scores | max F1 drift {diff.max():.8f}',flush=True)
    if diff.max()>1e-4:
        raise ValueError('V36 drift above 0.0001. Check that weights, CSV and NPZ belong together.')
    return float(diff.max())


def evaluate(rows,bases,gates,out,old_file):
    out.mkdir()
    results, diagnostics = [],[]
    for n,((ep,i,h),turn,ids,x,_,ref,extra) in enumerate(rows,1):
        masks,alpha = predict(ids,x,extra,bases[h],gates[h])
        meta = dict(episode=ep,window=i,horizon_s=h,turn=turn)
        if not len(ref):
            raise ValueError('Unexpected empty reference in V36 cache')
        tree = cKDTree(ref)
        for label,mask in masks.items():
            results.append(dict(**meta,model=label,**score(mask,ref,tree)))
        diagnostics.append(dict(**meta,kept=len(alpha),
            alpha_mean=float(alpha.mean()) if len(alpha) else np.nan,
            alpha_sd=float(alpha.std()) if len(alpha) else np.nan,
            changed_cells_vs_half=int(np.count_nonzero(masks['adaptive']^masks['guarded_half']))))
        if n%100==0 or n==len(rows):
            print('Scoring',n,'/',len(rows),flush=True)
    pd.DataFrame(diagnostics).to_csv(out/'gate_windows.csv',index=False)
    data = pd.DataFrame(results)
    data.to_csv(out/'forecast_windows.csv',index=False)
    drift = check_baselines(data,old_file)
    keys = ['turn','horizon_s','model']
    ep = pd.concat([data,data.assign(turn='all')]).drop(columns='window').groupby(keys+['episode']).mean(numeric_only=True)
    ep.to_csv(out/'forecast_episodes.csv')
    means = ep.groupby(level=keys).mean()
    means.to_csv(out/'forecast_means.csv')
    print(means.loc['all'].round(5).to_string())
    pairs = [('adaptive','guarded_half'),('smooth','guarded_half'),('smooth','adaptive'),
             ('adaptive','guarded_move'),('adaptive','guarded'),('adaptive','v31b'),
             ('guarded_half','guarded'),('guarded_move','guarded_half')]
    rng = np.random.default_rng(3700)
    summary = []
    for (turn,h),g in ep.groupby(level=['turn','horizon_s']):
        for label,ref in pairs:
            d = g.xs(label,level='model')-g.xs(ref,level='model')
            v = d.f1_24.to_numpy()
            lo,hi = np.quantile(rng.choice(v,(5000,len(v))).mean(1),[.025,.975]) if len(v)>1 else (np.nan,np.nan)
            summary.append(dict(turn=turn,horizon=h,model=label,reference=ref,episodes=len(v),
                wins=int((v>0).sum()),ties=int((v==0).sum()),gain=v.mean(),low=lo,high=hi,
                strict_gain=d.f1_12.mean(),coverage_change=d.coverage_24.mean(),
                precision_change=d.precision_24.mean(),chamfer_reduction=-d.chamfer.mean(),
                gap95_reduction=-d.gap95.mean(),max_baseline_drift=drift))
    df = pd.DataFrame(summary)
    df.to_csv(out/'paired.csv',index=False)
    print('Reused simulator cohort | descriptive 95% episode bootstrap | positive gain favors model')
    print(df[(df.turn=='all') & (df.reference=='guarded_half')].round(6).to_string(index=False))
    return df


def experiment(args,root,out,device):
    paths = {0:root/'external_0.npz'}
    if not args.clean_only:
        for level in (2,5):
            p = root/f'external_{level}.npz'
            if p.is_file():
                paths[level] = p
            else:
                print('Skipping missing',p.name,flush=True)
    calibration = root/'calibration.npz'
    dev_keys = inspect_index(calibration)
    dev_ids = {ep_name(k[0]) for k in dev_keys}
    clean_keys = set(inspect_index(paths[0]))
    if dev_ids.intersection(ep_name(k[0]) for k in clean_keys):
        raise ValueError('Calibration and evaluation episode names overlap')
    for level,path in paths.items():
        if level and set(inspect_index(path)) != clean_keys:
            raise ValueError('Noise cache has different window keys. Run --clean-only or check '+str(path))
    out.mkdir()
    print('V36 input',root,'\nV37 output',out.resolve(),'\nTraining device',device,flush=True)
    print('Calibration',len(dev_ids),'episodes | external',len({k[0] for k in clean_keys}),
          'episodes | cached forecast rows',len(clean_keys),flush=True)
    weights = {h:root/f'postprocessor_{h}.pt' for h in HORIZONS}
    config = dict(args=vars(args),source=str(root),device=device,noise_levels=list(paths),
                  weights_sha256={str(h):hashlib.sha256(p.read_bytes()).hexdigest() for h,p in weights.items()},
                  primary='Clean 1 s adaptive vs guarded_half, episode mean F1@24',
                  scope='V36 calibration reused for fitting. Reused simulation cohort. Only cached nonempty references.')
    (out/'config.json').write_text(json.dumps(config,indent=2,default=str),encoding='utf-8')
    torch.manual_seed(args.seed)
    bases = {h:load_base(path) for h,path in weights.items()}
    dev = load_rows(calibration)
    gates = {}
    for h in HORIZONS:
        checkpoint = out/f'gate_{h}.pt'
        fit_gate(dev,h,bases[h],args,device,checkpoint)
        gates[h] = load_gate(checkpoint)
    del dev
    tables = []
    for level,path in paths.items():
        print('Evaluating noise level',level,flush=True)
        folder = f'scores_noise_{level}'
        table = evaluate(load_rows(path),bases,gates,out/folder,root/folder/'forecast_windows.csv')
        tables.append(table.assign(noise=level))
        pd.concat(tables,ignore_index=True).to_csv(out/'paired_all.csv',index=False)
    first = tables[0]
    print('PRIMARY | clean 1 s adaptive vs guarded_half')
    print(first[(first.turn=='all') & (first.horizon==1.) & (first.model=='adaptive') &
                (first.reference=='guarded_half')].round(6).to_string(index=False))
    print('Saved',out.resolve(),flush=True)


def self_test(args):
    # Tiny V36-format fixture, including an empty mask, sharp turns and border cells.
    torch.manual_seed(37)
    rng = np.random.default_rng(37)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)/'v36_suite_demo'
        root.mkdir()
        for h in HORIZONS:
            net = nn.Sequential(nn.Linear(34,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))
            with torch.no_grad():
                net[-1].bias.copy_(torch.tensor([.65,1.35]))
            torch.save(dict(logistic=[torch.zeros(10).double(),torch.ones(10).double(),
                                      torch.randn(11).double()],mu=torch.zeros(34),sd=torch.ones(34),
                            weights=net.state_dict()),root/f'postprocessor_{h}.pt')
        def examples(prefix):
            for e in range(4):
                for h in HORIZONS:
                    ids = np.r_[0,320*80+np.arange(48),57599][:([50,50,1,0][e])]
                    x = rng.normal(size=(len(ids),10)).astype('f')
                    extra = rng.normal(size=(len(ids),24)).astype('f')
                    ref = np.c_[np.arange(40)*6+3,np.full(40,489.)]
                    yield ((prefix+str(e),0,h),'sharp' if e%2 else 'other',ids,x,np.zeros(len(ids),bool),ref,extra)
        save_rows(root/'calibration.npz',list(examples('cal')))
        save_rows(root/'external_0.npz',list(examples('test')))
        args.epochs = 2
        args.clean_only = True
        out = Path(tmp)/'results'
        experiment(args,choose_run(root),out,'cpu')
        data = pd.read_csv(out/'scores_noise_0'/'forecast_windows.csv')
        assert len(data)==48 and data.f1_24.between(0,1).all()
        base = load_base(root/'postprocessor_1.0.pt')
        gate = load_gate(out/'gate_1.0.pt')
        for _,_,ids,x,_,ref,extra in load_rows(root/'external_0.npz'):
            masks,a = predict(ids,x,extra,base,gate)
            assert np.all((a>=0)&(a<=1))
            assert np.array_equal(masks['v31b'],raster(xy(ids)))
            assert all(m.shape==(180,320) for m in masks.values())
        print('Synthetic V37 fit, checkpoint reload, edge cases and evaluation passed.')


def main():
    ap = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run',type=Path,help='V36 directory. Default is latest complete v36_suite_* in current folder.')
    ap.add_argument('--epochs',type=int,default=8)
    ap.add_argument('--batch-size',type=int,default=2048,help='Cells per optimization step')
    ap.add_argument('--seed',type=int,default=37)
    ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    ap.add_argument('--clean-only',action='store_true',help='Skip optional cached noise levels 2 and 5')
    ap.add_argument('--self-test',action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    if args.epochs<1 or args.batch_size<1 or args.seed<0:
        ap.error('Use positive epochs and batch size, and a nonnegative seed')
    if args.self_test:
        return self_test(args)
    device = args.device if args.device!='auto' else ('cuda' if torch.cuda.is_available() else 'cpu')
    if device=='cuda' and not torch.cuda.is_available():
        ap.error('CUDA unavailable. Use --device cpu')
    out = Path('v37_adaptive_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    experiment(args,choose_run(args.run),out,device)


if __name__=='__main__':
    main()
