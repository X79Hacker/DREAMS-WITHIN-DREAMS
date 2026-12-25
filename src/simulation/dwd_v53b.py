"""V53B: controlled distance-field supervision of the V52 spatial model.

All three arms start from the same V52 checkpoint and train on the same
native training windows. Control continues the original loss; unsigned and
signed add a matched auxiliary regression head. The signed target takes its
magnitude from the labeled perimeter, and its sign from the road region.
This discrete target need not be a mathematically exact road-region SDF.
No test episodes; future masks are training targets and evaluation references.
Primary: 2 s perimeter Dice, signed direct vs continued control direct.
"""
from pathlib import Path
from datetime import datetime
import argparse, copy, json, webbrowser
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
import dwd_v52 as w

RADIUS=6.0  # cells, 30 cm
AUX_WEIGHT=.4

class DistanceHead(nn.Module):
    def __init__(self,original):
        super().__init__()
        self.original=original
        self.aux=nn.Conv2d(12,1,1)
    def forward(self,x):
        return torch.cat([self.original(x),self.aux(x)],1)

def models(run,seed,device):
    torch.manual_seed(seed)
    model=w.Spatial()
    model.load_state_dict(torch.load(run/'spatial.pt',weights_only=True,map_location='cpu'))
    model.head=DistanceHead(model.head)
    model.to(device)
    return {k:copy.deepcopy(model) for k in ('control','unsigned','signed')}

def read(row,cal):
    # In the inherited loader, role=val retains identifiers for every window.
    # Inputs still consist exclusively of past geometry and logged commands.
    out=[]
    for x,u,y,item in w.read_episode(row._replace(role='val'),cal):
        t=y[0].astype(bool)
        valid=y[2].astype(bool)
        t=t&valid
        dist=np.clip(w.dist(t)/RADIUS,0,1).astype('f')
        aux_valid=valid if t.any() else np.zeros_like(valid)
        out.append((x,u,np.concatenate([y,dist[None],aux_valid[None].astype('f')]),item[4]))
    return out

def base_loss(z,y):
    b,r,m,d=y[:,:4].unbind(1)
    p,s,dt=z[:,:3].unbind(1)
    def avg(x):return (x*m).sum()/m.sum().clamp_min(1)
    return (w.v.loss(p,b,m)+.3*avg(F.binary_cross_entropy_with_logits(s,r,reduction='none'))
            +.25*avg((dt.sigmoid()-d).abs())+.25*avg(d*p.sigmoid()))

def objective(z,y,kind):
    base=base_loss(z,y)
    if kind=='control':
        return base,base.detach()*0
    d,mask=y[:,4:6].unbind(1)
    target=d if kind=='unsigned' else d*(2*y[:,1]-1)
    # More attention to the immediate vicinity of observed target boundaries.
    weight=mask*(1+3*torch.exp(-3*d))
    err=F.smooth_l1_loss(z[:,3].tanh(),target,reduction='none',beta=.15)
    aux=(weight*err).sum()/weight.sum().clamp_min(1)
    return base+AUX_WEIGHT*aux,aux.detach()

def train(data,nets,args,device,out):
    if not data:raise ValueError('No training data')
    opts={k:torch.optim.AdamW(m.parameters(),lr=args.lr) for k,m in nets.items()}
    rng=np.random.default_rng(args.seed)
    history=[]
    for epoch in range(args.epochs):
        ids=rng.permutation(len(data))
        totals=dict.fromkeys(nets,0.)
        aux=dict.fromkeys(nets,0.)
        for start in range(0,len(ids),args.batch_size):
            x,u,y=w.pack([data[i] for i in ids[start:start+args.batch_size]],device)
            for k,m in nets.items():
                m.train()
                opt=opts[k]
                opt.zero_grad(set_to_none=True)
                z=m(x,u)
                loss,a=objective(z,y,k)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
                opt.step()
                totals[k]+=float(loss.detach())*len(x)
                aux[k]+=float(a)*len(x)
        row={'epoch':epoch+1,**{k:totals[k]/len(data) for k in nets},
             **{k+'_aux':aux[k]/len(data) for k in nets}}
        print(row,flush=True)
        history.append(row)
        pd.DataFrame(history).to_csv(out/'loss.csv',index=False)
        tmp=out/'pending.pt'
        torch.save({k:m.state_dict() for k,m in nets.items()},tmp)
        tmp.replace(out/'paired.pt')

def quality(p,t,m):
    z=w.metrics(p,t,m,m)
    return {k:z[k] for k in ('dice','f1_10cm','precision','recall','pred','truth')}

@torch.inference_mode()
def evaluate(data,nets,run,args,device,out):
    frozen=w.Spatial().to(device)
    frozen.load_state_dict(torch.load(run/'spatial.pt',weights_only=True,map_location='cpu'))
    frozen.eval()
    for m in nets.values():m.eval()
    saved=pd.read_csv(run/'windows.csv')
    saved=saved[saved.model=='V52 spatial'].set_index(['episode','anchor','target','horizon'])
    if not saved.index.is_unique or saved.empty:raise ValueError('Invalid saved scores')
    seen=set(); rows=[]; fieldrows=[]; regionrows=[]; images=[]; drift=0.
    for start in range(0,len(data),args.batch_size):
        batch=data[start:start+args.batch_size]
        x,u=[torch.from_numpy(np.stack([row[i] for row in batch])).to(device) for i in (0,1)]
        pred={k:m(x,u).cpu().numpy() for k,m in nets.items()}
        pred['frozen']=frozen(x,u).cpu().numpy()
        for i,(_,_,y,key) in enumerate(batch):
            if key not in saved.index or key in seen:raise ValueError('Window mismatch '+str(key))
            seen.add(key)
            sig,a,j,h=key
            meta=dict(episode=sig,anchor=a,target=j,horizon=h)
            t,road,valid=y[:3].astype(bool)
            masks={}
            for k,zs in pred.items():
                z=zs[i]
                if not np.isfinite(z).all():raise ValueError('Nonfinite prediction')
                direct=z[0]>=0
                masks[k+'_direct']=direct
                regionrows.append(dict(**meta,method=k,**quality(z[1]>=0,road,valid)))
                if k in ('unsigned','signed'):
                    d_pred=np.tanh(z[3])*RADIUS
                    # These two fixed decodes are secondary. No tuning on val.
                    masks[k+'_field']=np.abs(d_pred)<=.5
                    masks[k+'_guarded']=direct&(np.abs(d_pred)<=2.)
                    d_true=y[4]*RADIUS
                    if k=='signed':d_true=d_true*(2*road.astype('f')-1)
                    m=y[5]>0
                    near=m&(np.abs(d_true)<=2)
                    fieldrows.append(dict(**meta,method=k,mae_cells=float(np.abs(d_pred-d_true)[m].mean()) if m.any() else np.nan,
                        near_mae_cells=float(np.abs(d_pred-d_true)[near].mean()) if near.any() else np.nan))
            for name,p in masks.items():
                s=quality(p,t,valid)
                rows.append(dict(**meta,method=name,**s))
                if name=='frozen_direct':drift=max(drift,abs(s['dice']-float(saved.at[key,'dice'])))
            if not args.no_gallery:
                panels=[('Frozen V52',masks['frozen_direct']),('Continued control',masks['control_direct']),
                        ('Signed direct',masks['signed_direct']),('Signed field decode',masks['signed_field']),('Actual perimeter',t)]
                images.append((h,w.picture(out,len(images),f'{sig[:10]}  frame {a} to {j}  +{h:g}s',panels,t,valid)))
    if not seen or (not args.smoke and seen!=set(saved.index)):raise ValueError('Incomplete validation replay')
    print('Windows',len(seen),'frozen V52 max Dice drift',drift)
    if drift>1e-5:print('WARNING: replay drift; check historical scores before comparing.')
    (out/'replay.json').write_text(json.dumps({'windows':len(seen),'frozen_drift':drift}))
    def report(rows,name):
        df=pd.DataFrame(rows)
        df.to_csv(out/(name+'_windows.csv'),index=False)
        ep=df.drop(columns=['anchor','target']).groupby(['episode','horizon','method']).mean()
        ep.to_csv(out/(name+'_episodes.csv'))
        summary=ep.groupby(level=['horizon','method']).mean()
        summary.to_csv(out/(name+'_summary.csv'))
        print(name,summary.round(4).to_string())
        return ep
    ep=report(rows,'perimeter')
    report(regionrows,'road')
    report(fieldrows,'field')
    pairs=[('signed_direct','control_direct'),('signed_direct','unsigned_direct'),
           ('unsigned_direct','control_direct'),('control_direct','frozen_direct'),
           ('signed_direct','frozen_direct'),('signed_field','signed_direct'),
           ('signed_guarded','signed_direct'),('unsigned_field','unsigned_direct'),
           ('unsigned_guarded','unsigned_direct')]
    rng=np.random.default_rng(53)
    comps=[]
    for h,g in ep.groupby(level='horizon'):
        g=g.reset_index().set_index(['episode','method'])
        for method,ref in pairs:
            a=g.xs(method,level='method').sort_index()
            b=g.xs(ref,level='method').sort_index()
            if not a.index.equals(b.index):raise ValueError('Unpaired episodes')
            delta=a-b
            d=delta.dice.to_numpy()
            n=len(d)
            lo,hi=np.percentile(d[rng.integers(0,n,(5000,n))].mean(1),[2.5,97.5])
            comps.append(dict(horizon=h,method=method,reference=ref,episodes=n,wins=int((d>0).sum()),
                gain_pp=100*d.mean(),low_pp=100*lo,high_pp=100*hi,f1_10cm_gain_pp=100*delta.f1_10cm.mean(),
                precision_gain_pp=100*delta.precision.mean(),recall_gain_pp=100*delta.recall.mean()))
    table=pd.DataFrame(comps)
    table.to_csv(out/'paired.csv',index=False)
    print('PRIMARY: 2 s signed direct vs continued control direct. Development only.')
    print(table[table.method.eq('signed_direct')&table.reference.isin(['control_direct','unsigned_direct'])].round(4).to_string(index=False))
    if images:
        page=out/'index.html'
        hs=sorted({h for h,_ in images})
        msg=['<!doctype html><meta charset=utf-8><title>V53B</title><style>body{font:16px system-ui;margin:auto;width:96%;max-width:1280px}img{width:100%}nav{position:sticky;top:0;background:white;padding:12px}h2{scroll-margin-top:55px}</style><h1>V53B / Distance-field supervision</h1>',
              '<p>All predictions use the same past observations and logged action plans.</p>',
              '<nav>'+''.join(f'<a href="#h{h}">{h:g}s</a> &nbsp;' for h in hs)+'</nav>']
        for h in hs:
            msg.append(f'<h2 id="h{h}">{h:g} seconds</h2>')
            msg.extend(f'<img loading="lazy" src="{f}" alt="Forecast comparison">' for j,f in images if j==h)
        page.write_text('\n'.join(msg),encoding='utf-8')
        if not args.no_open:webbrowser.open(page.resolve().as_uri())

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True,help='Completed original V52 directory, not V52B or V53A')
    ap.add_argument('--epochs',type=int,default=4)
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--seed',type=int,default=53)
    ap.add_argument('--lr',type=float,default=.0003)
    ap.add_argument('--cpu',action='store_true')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--no-gallery',action='store_true')
    ap.add_argument('--no-open',action='store_true')
    args=ap.parse_args()
    if min(args.epochs,args.batch_size)<1 or not 0<args.lr<.1:ap.error('Invalid settings')
    run=args.run.resolve()
    df=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    if (df.sha256.duplicated().any() or set(df.status)!={'native_candidate'} or
        set(df.role)!={'train','val'} or df.groupby('group').role.nunique().max()>1):
        raise ValueError('Invalid V52 split')
    if args.smoke:
        args.epochs=1
        df=df.groupby('role').head(1)
    cal=np.load(run.parent/'motion.npy',allow_pickle=False)
    device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    if device=='cpu':torch.set_num_threads(min(torch.get_num_threads(),4))
    out=run/('v53b_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Device',device,'Output',out,flush=True)
    df.to_csv(out/'split.csv',index=False)
    (out/'args.json').write_text(json.dumps({**vars(args),'radius_cells':RADIUS,'aux_weight':AUX_WEIGHT},default=str,indent=2))
    data={'train':[],'val':[]}
    for r in df.itertuples(index=False):
        print(r.role,r.episode,flush=True)
        items=read(r,cal)
        if not items:raise ValueError('No valid windows '+r.path)
        data[r.role].extend(items[:16] if args.smoke else items)
    print('Windows',{k:len(v) for k,v in data.items()},flush=True)
    for name,items in data.items():
        if not any(y[5].any() for x,u,y,key in items):raise ValueError('No distance supervision '+name)
    train_keys={r[3][0] for r in data['train']}
    val_keys={r[3][0] for r in data['val']}
    if train_keys&val_keys:raise ValueError('Episode overlap')
    nets=models(run,args.seed,device)
    train(data['train'],nets,args,device,out)
    evaluate(data['val'],nets,run,args,device,out)
    print('Saved',out)

if __name__=='__main__':main()
