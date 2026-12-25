"""V54A: time-resolved, ego-aligned recurrent spatial memory.
Requires dwd_v52.py and dwd_v51_fix.py. Run on the original V52 output.
The base model already has all-history occupancy, counts and age. This test
adds ordered evidence from five age bands, including the oldest history.
Three warm-start arms: original continued V52, pooled memory, ordered memory.
The latter two have identical recurrent architectures and parameter counts.
All use past observations only, in the frame predicted using logged actions.
Primary: 2 s exact perimeter Dice, ordered vs pooled, then vs continued V52.
Development split only; no test access. No autonomous rollout in this version.
"""
import argparse, copy, json, webbrowser
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image
import dwd_v52 as w
v=w.v

# Chronological bands, oldest first. All observations are retained.
BANDS=np.array([.5,1.5,3.,6.])
STEPS=5

def features(clouds,t,a,center,heading):
    hits=np.zeros((120,120),np.float32)
    age=np.zeros_like(hits)
    bands=np.zeros((STEPS,60,60),dtype=np.uint8)
    rot=np.exp(-1j*heading)
    for i in range(a+1):
        q=w.grid((clouds[i]-center)*rot)
        hits+=q
        age[q]=np.exp(-(t[a]-t[i])/2)
        k=STEPS-1-int(np.searchsorted(BANDS,t[a]-t[i],side='right'))
        pooled=q.reshape(60,2,60,2).any(axis=(1,3))
        bands[k]=np.minimum(bands[k]+pooled,6)
    mem=hits>0
    x=np.stack([q,mem,np.minimum(hits/6,1),age,np.exp(-w.dist(mem)/3)]).astype('f')
    return x,bands

def read(r,cal):
    ep=Path(r.path)
    d,t,pos,yaw,cmd=v.telemetry(r)
    records={v.key(b['image']):b for b in v.load(ep/'world_model/index.json')['records']}
    clouds=w.depth(ep,d,t,records)
    out=[]
    for item in v.prepare(r,cal):
        if item[3] is None:continue
        sig,a,j,h=item[4]
        move,angle,u=v.plan(cmd[a:j],np.diff(t[a:j+1]),cal,h)
        center=pos[a]+move*np.exp(1j*yaw[a])
        heading=yaw[a]+angle
        x,history=features(clouds,t,a,center,heading)
        boundary,valid=np.unpackbits(item[3],axis=-1).astype(bool)
        with Image.open(ep/records[v.key(d.image.iloc[j])]['ego_prefix']/'road.pgm') as im:
            road=np.asarray(im)>0
        if road.shape!=valid.shape:raise ValueError('Invalid road shape')
        y=np.stack([boundary,road,valid,np.clip(w.dist(boundary)/6,0,1)]).astype('f')
        out.append((x,u,y,history,item[4]))
    return out

class SpatialMemory(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.encoder=nn.Sequential(nn.Conv2d(2,12,3,stride=2,padding=1),nn.GroupNorm(4,12),nn.SiLU(),
                                   nn.Conv2d(12,8,3,padding=1),nn.SiLU())
        self.gates=nn.Conv2d(16,16,3,padding=1)
        self.candidate=nn.Conv2d(16,8,3,padding=1)
        self.project=nn.Conv2d(8,5,3,padding=1)
        # The initial forward pass reproduces the original V52 forecast.
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def memory(self,hist,ordered):
        hist=hist.float()
        if not ordered:
            # Same past support pooled across age bands, repeated for matching
            # recurrent depth. The baseline age channel remains available.
            hist=hist.sum(1,keepdim=True).clamp(max=6).expand(-1,STEPS,-1,-1)
        state=hist.new_zeros((hist.shape[0],8,30,30))
        for step in range(STEPS):
            count=hist[:,step:step+1]
            occupied=(count>0).float()
            evidence=self.encoder(torch.cat([occupied,count/6],dim=1))
            reset,update=self.gates(torch.cat([evidence,state],1)).sigmoid().chunk(2,dim=1)
            candidate=self.candidate(torch.cat([evidence,reset*state],1)).tanh()
            # Preserve memory where the local neighborhood has no new samples.
            support=F.max_pool2d(F.max_pool2d(occupied,2,2),3,1,1)
            state=state+support*update*(candidate-state)
        return state

    def forward(self,x,u,hist,ordered):
        m=self.memory(hist,ordered)
        residual=F.interpolate(self.project(m),size=x.shape[-2:],mode='bilinear',align_corners=False)
        # Bounded residual keeps the original geometric features available.
        return self.base(x+.25*residual.tanh(),u)

def models(run,seed,device):
    torch.manual_seed(seed)
    base=w.Spatial()
    base.load_state_dict(torch.load(run/'spatial.pt',weights_only=True,map_location='cpu'))
    extra=SpatialMemory(copy.deepcopy(base))
    return {'control':base.to(device),'pooled':extra.to(device),'ordered':copy.deepcopy(extra).to(device)}

def forward(net,k,x,u,h):
    return net(x,u) if k in ('control','frozen') else net(x,u,h,k=='ordered')

def pack(batch,device,include_y=True):
    ids=(0,1,2,3) if include_y else (0,1,3)
    return [torch.from_numpy(np.stack([r[i] for r in batch])).to(device) for i in ids]

def objective(z,y):
    b,r,m,d=y.unbind(1)
    p,s,dt=z.unbind(1)
    def avg(x):return (x*m).sum()/m.sum().clamp_min(1)
    return (v.loss(p,b,m)+.3*avg(F.binary_cross_entropy_with_logits(s,r,reduction='none'))
            +.25*avg((dt.sigmoid()-d).abs())+.25*avg(d*p.sigmoid()))

def train(data,nets,args,device,out):
    rng=np.random.default_rng(args.seed)
    opts={k:torch.optim.AdamW(m.parameters(),lr=args.lr) for k,m in nets.items()}
    history=[]
    for epoch in range(args.epochs):
        order=rng.permutation(len(data))
        totals=dict.fromkeys(nets,0.)
        for start in range(0,len(order),args.batch_size):
            x,u,y,h=pack([data[i] for i in order[start:start+args.batch_size]],device)
            for k,m in nets.items():
                m.train()
                opt=opts[k]
                opt.zero_grad(set_to_none=True)
                loss=objective(forward(m,k,x,u,h),y)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
                opt.step()
                totals[k]+=float(loss.detach())*len(x)
        row={'epoch':epoch+1,**{k:totals[k]/len(data) for k in nets}}
        print(row,flush=True)
        history.append(row)
        pd.DataFrame(history).to_csv(out/'loss.csv',index=False)
        tmp=out/'pending.pt'
        torch.save({k:m.state_dict() for k,m in nets.items()},tmp)
        tmp.replace(out/'memory.pt')

def score(p,t,m):
    z=w.metrics(p,t,m,m)
    return {k:z[k] for k in ('dice','f1_10cm','precision','recall','pred','truth')}

@torch.inference_mode()
def evaluate(data,nets,run,args,device,out):
    frozen=w.Spatial().to(device)
    frozen.load_state_dict(torch.load(run/'spatial.pt',weights_only=True,map_location='cpu'))
    allnets={**nets,'frozen':frozen}
    for m in allnets.values():m.eval()
    saved=pd.read_csv(run/'windows.csv')
    saved=saved[saved.model=='V52 spatial'].set_index(['episode','anchor','target','horizon'])
    if saved.empty or not saved.index.is_unique:raise ValueError('Invalid saved window scores')
    rows=[]; roadrows=[]; audit=[]; seen=set(); images=[]
    for start in range(0,len(data),args.batch_size):
        batch=data[start:start+args.batch_size]
        x,u,h=pack(batch,device,include_y=False)
        zs={k:forward(m,k,x,u,h).cpu().numpy() for k,m in allnets.items()}
        # Pooled-memory input audit: keep the original five features and
        # replace only the learned time-resolved branch input with pooled data.
        zs['ordered_pooled']=nets['ordered'](x,u,h,False).cpu().numpy()
        for i,(_,_,y,history,key) in enumerate(batch):
            if key in seen or key not in saved.index:raise ValueError('Window mismatch '+str(key))
            seen.add(key)
            sig,a,j,s=key
            meta=dict(episode=sig,anchor=a,target=j,horizon=s)
            t,road,valid=y[:3].astype(bool)
            for k,z in zs.items():
                if not np.isfinite(z[i]).all():raise ValueError('Nonfinite output')
                rows.append(dict(**meta,method=k,**score(z[i,0]>=0,t,valid)))
                roadrows.append(dict(**meta,method=k,**score(z[i,1]>=0,road,valid)))
            audit.append(dict(**meta,frozen_dice=score(zs['frozen'][i,0]>=0,t,valid)['dice'],
                              stored_dice=float(saved.at[key,'dice']),
                              old_cells=int((history[0]>0).sum()),
                              bands_nonempty=int((history>0).reshape(STEPS,-1).any(1).sum())))
            if not args.no_gallery:
                panels=[(k,zs[name][i,0]>=0) for k,name in [('Frozen V52','frozen'),('Continued V52','control'),
                        ('Pooled memory','pooled'),('Ordered memory','ordered')]]+[('Actual perimeter',t)]
                images.append((s,w.picture(out,len(images),f'{sig[:10]}   frame {a} to {j}   +{s:g}s',panels,t,valid)))
    if not seen or (not args.smoke and seen!=set(saved.index)):raise ValueError('Incomplete validation replay')
    d=pd.DataFrame(audit)
    d['drift']=d.frozen_dice-d.stored_dice
    d.to_csv(out/'replay.csv',index=False)
    print('Windows',len(seen),'max absolute saved Dice drift',d.drift.abs().max(),
          'mean absolute drift',d.drift.abs().mean())
    print('Paired same-run forecasts are the primary comparison.')
    if d.drift.abs().max()>1e-5:print('WARNING: frozen replay drift; historical comparisons are descriptive.')
    print('Memory usage',d.groupby('horizon')[['old_cells','bands_nonempty']].mean().round(3).to_string())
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
    report(roadrows,'road')
    rng=np.random.default_rng(54)
    pairs=[('ordered','pooled'),('ordered','control'),('ordered','frozen'),('pooled','control'),
           ('control','frozen'),('ordered','ordered_pooled')]
    table=[]
    for s,g in ep.groupby(level='horizon'):
        g=g.reset_index().set_index(['episode','method'])
        for k,ref in pairs:
            a=g.xs(k,level='method').sort_index()
            b=g.xs(ref,level='method').sort_index()
            if not a.index.equals(b.index):raise ValueError('Unpaired scores')
            delta=a-b
            gain=delta.dice.to_numpy()
            n=len(gain)
            lo,hi=np.percentile(gain[rng.integers(0,n,(5000,n))].mean(1),[2.5,97.5])
            table.append(dict(horizon=s,model=k,reference=ref,episodes=n,wins=int((gain>0).sum()),
                gain_pp=100*gain.mean(),low_pp=100*lo,high_pp=100*hi,
                f1_10cm_gain_pp=100*delta.f1_10cm.mean(),precision_gain_pp=100*delta.precision.mean(),
                recall_gain_pp=100*delta.recall.mean()))
    paired=pd.DataFrame(table)
    paired.to_csv(out/'paired.csv',index=False)
    print('Primary 2 s ordered vs pooled. Equal episode weighting, development only.')
    print(paired[paired.model.eq('ordered')&paired.reference.isin(['pooled','control','frozen'])].round(4).to_string(index=False))
    if images:
        page=out/'index.html'
        hs=sorted({s for s,_ in images})
        msg=['<!doctype html><meta charset=utf-8><title>V54A</title><style>body{font:16px system-ui;margin:auto;width:96%;max-width:1280px}img{width:100%}nav{position:sticky;top:0;background:white;padding:12px}h2{scroll-margin-top:55px}</style><h1>V54A / Learned spatial memory</h1>',
              '<p>All forecasts use observed history and known logged action plans. No autonomous rollout.</p>',
              '<nav>'+''.join(f'<a href="#h{s}">{s:g}s</a> &nbsp;' for s in hs)+'</nav>']
        for s in hs:
            msg.append(f'<h2 id="h{s}">{s:g} seconds</h2>')
            msg.extend(f'<img loading="lazy" src="{name}" alt="Forecast comparison">' for h,name in images if h==s)
        page.write_text('\n'.join(msg),encoding='utf-8')
        if not args.no_open:webbrowser.open(page.resolve().as_uri())

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True,help='Original completed V52 directory')
    ap.add_argument('--epochs',type=int,default=4)
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--lr',type=float,default=.0003)
    ap.add_argument('--seed',type=int,default=54)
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
        raise ValueError('Invalid saved split')
    if args.smoke:
        df=df.groupby('role').head(1)
        args.epochs=1
    cal=np.load(run.parent/'motion.npy',allow_pickle=False)
    device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    if device=='cpu':torch.set_num_threads(min(torch.get_num_threads(),4))
    out=run/('v54a_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Device',device,'Output',out,flush=True)
    (out/'args.json').write_text(json.dumps({**vars(args),'age_band_edges_s':BANDS.tolist()},default=str,indent=2))
    df.to_csv(out/'split.csv',index=False)
    data={'train':[],'val':[]}
    for r in df.itertuples(index=False):
        print(r.role,r.episode,flush=True)
        items=read(r,cal)
        if not items:raise ValueError('No windows '+r.path)
        data[r.role].extend(items[:16] if args.smoke else items)
    print('Windows',{k:len(v) for k,v in data.items()},flush=True)
    if not data['train'] or not data['val']:raise ValueError('Empty split')
    if {x[4][0] for x in data['train']}&{x[4][0] for x in data['val']}:raise ValueError('Episode overlap')
    nets=models(run,args.seed,device)
    print('Parameters',{k:sum(p.numel() for p in m.parameters()) for k,m in nets.items()})
    train(data['train'],nets,args,device,out)
    evaluate(data['val'],nets,run,args,device,out)
    print('Saved',out)

if __name__=='__main__':main()
