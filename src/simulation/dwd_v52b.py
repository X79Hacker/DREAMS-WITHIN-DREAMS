"""V52B paired paint supervision experiment. Place alongside dwd_v52.py and dwd_v51_fix.py.
Uses the original V52 split, calibration and inputs. No test episodes.
Primary endpoint: 2 s exact perimeter Dice, joint minus control.
"""
import argparse, copy, json, webbrowser
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
import dwd_v52 as w
v=w.v

class Heads(nn.Module):
    def __init__(self,original):
        super().__init__()
        self.original=original
        self.paint=nn.Conv2d(12,1,1)
    def forward(self,z):
        return torch.cat([self.original(z),self.paint(z)],1)

def models(seed,device):
    torch.manual_seed(seed)
    m=w.Spatial()
    m.head=Heads(m.head)
    return {'control':m.to(device),'joint':copy.deepcopy(m)}

def read(r,cal):
    # Keep the target index for training rows, exactly as in V52 validation.
    # v.prepare uses role only for retaining the HD reference in memory.
    items=w.read_episode(r._replace(role='val'),cal)
    ep=Path(r.path)
    d=v.telemetry(r)[0]
    idx=v.load(ep/'world_model/index.json')
    records={v.key(b['image']):b for b in idx['records']}
    out=[]
    for x,u,y,item in items:
        key=item[4]
        sig,a,j,h=key
        b=records[v.key(d.image.iloc[j])]
        if b['frame_id']!=d.frame_id.iloc[j] or sig!=r.sha256 or a>=j:
            raise ValueError('Target frame mismatch')
        path=ep/b['ego_prefix']/'paint.pgm'
        with Image.open(path) as im:
            paint=np.asarray(im)>0
        if paint.shape!=(120,120): raise ValueError(str(path))
        out.append((x,u,np.concatenate([y,paint[None].astype('f')]),key))
    return out

def objective(logits,y,weight):
    b,road,mask,distance,paint=y.unbind(1)
    z,s,dt,p=logits.unbind(1)
    def avg(a): return (a*mask).sum()/mask.sum().clamp_min(1)
    base=v.loss(z,b,mask)+.3*avg(F.binary_cross_entropy_with_logits(s,road,reduction='none'))
    base=base+.25*avg(abs(dt.sigmoid()-distance))+.25*avg(distance*z.sigmoid())
    if weight: base=base+weight*v.loss(p,paint,mask)
    return base

def train(data,args,device,out):
    nets=models(args.seed,device)
    opts={k:torch.optim.AdamW(m.parameters(),lr=.0007) for k,m in nets.items()}
    rng=np.random.default_rng(args.seed)
    history=[]
    for epoch in range(args.epochs):
        ids=rng.permutation(len(data))
        totals=dict.fromkeys(nets,0.)
        for i in range(0,len(ids),args.batch_size):
            x,u,y=w.pack([data[k] for k in ids[i:i+args.batch_size]],device)
            for name,m in nets.items():
                opt=opts[name]
                opt.zero_grad(set_to_none=True)
                z=m(x,u)
                err=objective(z,y,args.weight if name=='joint' else 0)
                err.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
                opt.step()
                totals[name]+=float(err.detach())*len(x)
        row={'epoch':epoch+1,**{k:a/len(data) for k,a in totals.items()}}
        print(row,flush=True)
        history.append(row)
        pd.DataFrame(history).to_csv(out/'loss.csv',index=False)
        tmp=out/'pending.pt'
        torch.save({name:m.state_dict() for name,m in nets.items()},tmp)
        tmp.replace(out/'paired.pt')
    return nets

def show(out,n,key,pairs,valid):
    sig,a,j,h=key
    im=Image.new('RGB',(1300,336),'white')
    pen=ImageDraw.Draw(im)
    pen.text((14,6),f'{sig[:10]}   frame {a} to {j}   +{h:g} s',fill='black')
    for i,(title,p,t) in enumerate(pairs):
        c=np.array([[246,249,250],[224,87,35],[35,105,202],[10,127,87]],dtype='uint8')
        rgb=c[p.astype(int)+2*t.astype(int)]
        rgb[~valid]=[188,198,210]
        pen.text((10+i*260,30),title,fill='black')
        im.paste(Image.fromarray(rgb).resize((244,244),0),(8+i*260,53))
    pen.text((12,307),'Green match    Orange extra    Blue missed    Gray invalid     |    5 cm per cell',fill='black')
    fn=f'frame_{n:04d}.png'
    im.save(out/fn,compress_level=2)
    return fn

@torch.inference_mode()
def evaluate(data,nets,run,args,device,out):
    frozen=w.Spatial()
    frozen.load_state_dict(torch.load(run/'spatial.pt',map_location='cpu',weights_only=True))
    frozen.to(device).eval()
    for m in nets.values(): m.eval()
    old=pd.read_csv(run/'windows.csv')
    old=old[old.model=='V52 spatial'].set_index(['episode','anchor','target','horizon'])
    if not old.index.is_unique:raise ValueError('Duplicate V52 keys')
    seen=set()
    rows=[]; images=[]; drift=0
    for start in range(0,len(data),args.batch_size):
        items=data[start:start+args.batch_size]
        x,u,_=w.pack(items,device)
        pred={k:(m(x,u)>=0).cpu().numpy() for k,m in nets.items()}
        prev=(frozen(x,u)[:,0]>=0).cpu().numpy()
        for i,(f,_,y,key) in enumerate(items):
            if key not in old.index or key in seen:raise ValueError(f'Mismatched window {key}')
            seen.add(key)
            sig,a,j,h=key
            boundary,road,valid,_,paint=y.astype(bool)
            mem=f[1]>0
            control=pred['control'][i,0]
            joint=pred['joint'][i,0]
            painted=pred['joint'][i,3]
            groups={'perimeter':(boundary,{'memory':mem,'saved_v52':prev[i],'control':control,'joint':joint}),
                    'paint':(paint,{'memory':mem,'joint':painted}),
                    'road':(road,{'control':pred['control'][i,1],'joint':pred['joint'][i,1]})}
            for task,(target,variants) in groups.items():
                for method,p in variants.items():
                    metrics=w.metrics(p,target,valid,valid)
                    if method=='saved_v52':
                        drift=max(drift,abs(metrics['dice']-old.at[key,'dice']))
                    rows.append(dict(episode=sig,anchor=a,target=j,horizon=h,task=task,method=method,
                                    **{k:metrics[k] for k in ['dice','precision','recall','f1_10cm','pred','truth']}))
            if not args.no_gallery:
                pairs=[('Memory vs paint',mem,paint),('Joint vs paint',painted,paint),
                       ('Control vs perimeter',control,boundary),('Joint vs perimeter',joint,boundary),
                       ('Actual perimeter',boundary,boundary)]
                images.append((h,show(out,len(images),key,pairs,valid)))
    if not args.smoke and seen!=set(old.index):raise ValueError('Incomplete validation replay')
    print('Windows',len(seen),'Max saved V52 Dice drift',drift)
    if drift>1e-5: print('WARNING: frozen V52 drift. Check windows.csv before comparing to historical scores.')
    df=pd.DataFrame(rows)
    df.to_csv(out/'windows.csv',index=False)
    ep=df.drop(columns=['anchor','target']).groupby(['episode','task','horizon','method']).mean()
    ep.to_csv(out/'episodes.csv')
    summary=ep.groupby(['task','horizon','method']).mean()
    summary.to_csv(out/'summary.csv')
    print(summary.round(4).to_string())
    comparisons=[]
    for h,g in ep.xs('perimeter',level='task').groupby(level='horizon'):
        a=g.xs('control',level='method')
        b=g.xs('joint',level='method')
        diff=b-a
        comparisons.append(dict(horizon=h,episodes=len(diff),wins=int((diff.dice>0).sum()),
            dice_gain_pp=100*diff.dice.mean(),f1_10cm_gain_pp=100*diff.f1_10cm.mean(),
            precision_gain_pp=100*diff.precision.mean(),recall_gain_pp=100*diff.recall.mean()))
    table=pd.DataFrame(comparisons)
    table.to_csv(out/'paired.csv',index=False)
    print('Primary 2 s perimeter Dice. Joint minus control, equal episode means. Development only.')
    print(table.round(4).to_string(index=False))
    if images:
        page=out/'index.html'
        pieces=['<meta charset=utf-8><title>V52B</title><style>body{font:16px system-ui;margin:auto;width:96%;max-width:1300px}img{width:100%}nav{position:sticky;top:0;background:white;padding:10px}h2{scroll-margin-top:50px}</style><h1>V52B / Paint and perimeter</h1>',
                '<nav>'+''.join(f'<a href="#s{h}">{h:g} s</a> &nbsp; ' for h in sorted({a for a,_ in images}))+'</nav>']
        for h in sorted({a for a,_ in images}):
            pieces.append(f'<h2 id="s{h}">{h:g} seconds</h2>')
            pieces.extend(f'<img loading="lazy" src="{p}">' for hh,p in images if hh==h)
        page.write_text('\n'.join(pieces),encoding='utf-8')
        if not args.no_open:webbrowser.open(page.resolve().as_uri())

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--epochs',type=int)
    ap.add_argument('--batch-size',type=int)
    ap.add_argument('--seed',type=int)
    ap.add_argument('--weight',type=float,default=.25)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--no-gallery',action='store_true')
    ap.add_argument('--no-open',action='store_true')
    args=ap.parse_args()
    run=args.run.resolve()
    cfg=v.load(run/'args.json')
    if cfg.get('smoke'):ap.error('Use a full V52 run folder')
    for k in ['seed','epochs','batch_size']:
        if getattr(args,k) is None:setattr(args,k,cfg[k])
    if min(args.epochs,args.batch_size)<1 or not 0<args.weight<10:ap.error('Invalid settings')
    df=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    if (df.sha256.duplicated().any() or set(df.role)!={'train','val'} or
        df.groupby('group').role.nunique().max()>1 or set(df.status)!={'native_candidate'}):
        raise ValueError('Bad V52 split')
    if args.smoke:
        df=df.groupby('role').head(1)
        args.epochs=1
    device='cuda' if torch.cuda.is_available() else 'cpu'
    out=run/('v52b_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Device',device,'Output',out,flush=True)
    print(df.groupby(['role','family']).size())
    df.to_csv(out/'split.csv',index=False)
    (out/'args.json').write_text(json.dumps(vars(args),indent=2,default=str))
    cal=np.load(run.parent/'motion.npy',allow_pickle=False)
    data={'train':[],'val':[]}
    for r in df.itertuples(index=False):
        print(r.role,r.episode,flush=True)
        items=read(r,cal)
        if not items: raise ValueError('No windows in '+r.path)
        data[r.role].extend(items[:16] if args.smoke else items)
    for role,items in data.items():
        count=sum(bool((y[4]*y[2]).any()) for _,_,y,_ in items)
        print(role,'windows',len(items),'nonempty valid paint',count,flush=True)
        if not count: raise ValueError('No valid paint labels')
    nets=train(data['train'],args,device,out)
    evaluate(data['val'],nets,run,args,device,out)
    print('Saved',out)
if __name__=='__main__': main()
