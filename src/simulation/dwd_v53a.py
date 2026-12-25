"""V53A: frozen BEV region-to-boundary experiment, no training.
Run with --run pointing to the completed V52B folder under its V52 parent.
Primary: frozen V52 region edge vs frozen V52 direct boundary at 2 seconds.
Oracle rows use future road labels solely to audit the target definitions.
All comparisons use the same saved development windows.
"""
import argparse
import json
import webbrowser
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
import dwd_v52b as b
w=b.w

def edges(p, known=None):
    """4-connected transitions, no implicit padding or artificial grid rim."""
    road=np.asarray(p,dtype=bool)
    inside=np.zeros_like(road)
    outside=np.zeros_like(road)
    if known is None:
        known=np.ones_like(road)
    for left,right in [(np.s_[:-1,:],np.s_[1:,:]),(np.s_[:,:-1],np.s_[:,1:])]:
        cross=(road[left]!=road[right])&known[left]&known[right]
        inside[left]|=cross&road[left]
        inside[right]|=cross&road[right]
        outside[left]|=cross&~road[left]
        outside[right]|=cross&~road[right]
    return inside,outside

def interior(m):
    out=np.zeros_like(m)
    out[1:-1,1:-1]=(m[1:-1,1:-1]&m[:-2,1:-1]&m[2:,1:-1]&m[1:-1,:-2]&m[1:-1,2:])
    return out

def contour_variants(z):
    direct=z[0]>=0
    region=z[1]>=0
    e,outer=edges(region)
    # Fixed, causal variants. No fitting to the validation scores.
    return {'direct':direct,'edge':e,'outer':outer,
            'guarded':direct&(w.dist(e)<=2),
            'completed':direct|e}

def score(p,t,m):
    s=w.metrics(p,t,m,m)
    return {k:s[k] for k in ('dice','f1_10cm','precision','recall','pred','truth')}

def refs(path,model_col,model,task=None):
    x=pd.read_csv(path)
    x=x[x[model_col]==model]
    if task is not None:x=x[x.task==task]
    x=x.set_index(['episode','anchor','target','horizon'])
    if x.empty or not x.index.is_unique:raise ValueError('Bad saved scores '+str(path))
    return x

def gallery_image(out,i,key,region,target_region,variants,truth,valid):
    # Compare each prediction against its corresponding target.
    pairs=[('Predicted road region',region,target_region),
           ('V52 direct',variants['v52_direct'],truth),
           ('V52 extracted edge',variants['v52_edge'],truth),
           ('Joint extracted edge',variants['joint_edge'],truth),
           ('True road edge (oracle)',variants['oracle_edge'],truth),
           ('True perimeter',truth,truth)]
    im=Image.new('RGB',(1320,293),'white')
    d=ImageDraw.Draw(im)
    sig,a,j,h=key
    d.text((12,5),f'{sig[:10]}  frame {a} to {j}  +{h:g}s',fill='black')
    c=np.array([[249,250,251],[222,85,38],[39,108,203],[12,130,89]],dtype='uint8')
    for k,(name,p,t) in enumerate(pairs):
        d.text((10+220*k,26),name,fill='black')
        rgb=c[p.astype(int)+2*t.astype(int)]
        rgb[~valid]=[190,200,210]
        im.paste(Image.fromarray(rgb).resize((204,204),Image.Resampling.NEAREST),(8+220*k,46))
    d.text((12,266),'Green match | Orange extra | Blue missed | Gray invalid | 5 cm/cell | Oracle uses future truth',fill='black')
    name=f'frame_{i:04d}.png'
    im.save(out/name,compress_level=2)
    return name

@torch.inference_mode()
def evaluate(run,args,out):
    parent=run.parent
    previous=refs(parent/'windows.csv','model','V52 spatial')
    references={k:refs(run/'windows.csv','method',k,'perimeter') for k in ('control','joint')}
    roadrefs={k:refs(run/'windows.csv','method',k,'road') for k in ('control','joint')}
    if any(set(r.index)!=set(previous.index) for r in [*references.values(),*roadrefs.values()]):
        raise ValueError('V52/V52B window mismatch')
    df=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    if df.sha256.duplicated().any() or not df.role.isin(['train','val']).all():
        raise ValueError('Invalid saved development split')
    if 'group' in df and df.groupby('group').role.nunique().max()>1:
        raise ValueError('Layout overlap in saved split')
    val=df[df.role=='val']
    if set(val.sha256)!=set(previous.index.get_level_values(0)):
        raise ValueError('Saved window/split mismatch')
    if args.smoke:val=val.head(1)
    val.to_csv(out/'validation_split.csv',index=False)
    cal=np.load(parent.parent/'motion.npy',allow_pickle=False)
    device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    if device=='cpu':torch.set_num_threads(min(torch.get_num_threads(),4))
    nets=b.models(52,device)
    weights=torch.load(run/'paired.pt',map_location='cpu',weights_only=True)
    for k in nets:
        nets[k].load_state_dict(weights[k])
        nets[k].eval()
    frozen=w.Spatial().to(device)
    frozen.load_state_dict(torch.load(parent/'spatial.pt',map_location='cpu',weights_only=True))
    nets['v52']=frozen.eval()
    rows=[]; roadrows=[]; seen=set(); images=[]
    drift=dict.fromkeys(['v52','control','joint','control_road','joint_road'],0.)
    print('Device',device,'Output',out,flush=True)
    for r in val.itertuples(index=False):
        print('Validation',r.episode,flush=True)
        items=w.read_episode(r,cal)
        if args.smoke:items=items[:16]
        for start in range(0,len(items),args.batch_size):
            batch=items[start:start+args.batch_size]
            # Only observed geometry and logged action plan enter the networks.
            x,u=[torch.from_numpy(np.stack([row[i] for row in batch])).to(device) for i in (0,1)]
            logits={k:model(x,u).cpu().numpy() for k,model in nets.items()}
            for i,(_,_,y,item) in enumerate(batch):
                key=item[4]
                if key in seen or key not in previous.index:raise ValueError('Window mismatch: '+str(key))
                seen.add(key)
                sig,a,j,h=key
                meta=dict(episode=sig,anchor=a,target=j,horizon=h)
                truth,road,valid=y[:3].astype(bool)
                core=interior(valid)
                if not core.any():raise ValueError('No valid interior: '+str(key))
                e,o=edges(road,valid)
                variants={'oracle_edge':e,'oracle_outer':o,'oracle_band':e|o}
                for k,z in logits.items():
                    if not np.isfinite(z[i]).all():raise ValueError('Non-finite prediction')
                    variants.update({k+'_'+n:p for n,p in contour_variants(z[i]).items()})
                    region_score=score(z[i,1]>=0,road,valid)
                    roadrows.append(dict(**meta,model=k,**region_score))
                    saved=previous if k=='v52' else references[k]
                    drift[k]=max(drift[k],abs(score(variants[k+'_direct'],truth,valid)['dice']-float(saved.at[key,'dice'])))
                    if k!='v52':
                        drift[k+'_road']=max(drift[k+'_road'],abs(region_score['dice']-float(roadrefs[k].at[key,'dice'])))
                for domain,mask in [('full',valid),('interior',core)]:
                    for method,p in variants.items():
                        rows.append(dict(**meta,domain=domain,method=method,
                                         diagnostic=method.startswith('oracle_'),**score(p,truth,mask)))
                if not args.no_gallery:
                    images.append((h,gallery_image(out,len(images),key,logits['v52'][i,1]>=0,road,variants,truth,valid)))
    if not seen or (not args.smoke and seen!=set(previous.index)):
        raise ValueError('Incomplete replay')
    print('Windows',len(seen),'max saved score drift',drift,flush=True)
    (out/'replay.json').write_text(json.dumps({'windows':len(seen),'drift':drift},indent=2))
    if max(drift.values())>1e-5:
        print('WARNING: replay drift above 1e-5. Investigate before comparing to saved results.')
    scores=pd.DataFrame(rows)
    scores.to_csv(out/'windows.csv',index=False)
    road=pd.DataFrame(roadrows)
    road.to_csv(out/'road_windows.csv',index=False)
    road.groupby(['episode','horizon','model']).mean(numeric_only=True).drop(columns=['anchor','target']).groupby(['horizon','model']).mean().to_csv(out/'road_summary.csv')
    ep=scores.drop(columns=['anchor','target','diagnostic']).groupby(['episode','domain','horizon','method']).mean()
    ep.to_csv(out/'episodes.csv')
    summary=ep.groupby(level=['domain','horizon','method']).mean()
    summary.to_csv(out/'summary.csv')
    print('Full valid grid, equal episode means. Oracle methods use future road truth.')
    print(summary.xs('full',level='domain').round(4).to_string())
    comparisons=[]
    rng=np.random.default_rng(53)
    for (domain,h),g in ep.groupby(level=['domain','horizon']):
        g=g.reset_index().set_index(['episode','method'])
        for k in ['v52','control','joint']:
            ref=g.xs(k+'_direct',level='method').sort_index()
            for mode in ['edge','outer','guarded','completed']:
                method=k+'_'+mode
                cur=g.xs(method,level='method').sort_index()
                if not ref.index.equals(cur.index):raise ValueError('Unpaired episodes')
                delta=cur[['dice','f1_10cm','precision','recall']]-ref[['dice','f1_10cm','precision','recall']]
                n=len(delta)
                sam=delta.dice.to_numpy()
                lo,hi=np.percentile(sam[rng.integers(0,n,(5000,n))].mean(1),[2.5,97.5])
                comparisons.append(dict(domain=domain,horizon=h,method=method,reference=k+'_direct',
                    episodes=n,wins=int((sam>0).sum()),gain_pp=100*sam.mean(),low_pp=100*lo,high_pp=100*hi,
                    f1_10cm_gain_pp=100*delta.f1_10cm.mean(),precision_gain_pp=100*delta.precision.mean(),
                    recall_gain_pp=100*delta.recall.mean()))
    paired=pd.DataFrame(comparisons)
    paired.to_csv(out/'paired.csv',index=False)
    print('PRIMARY: full valid grid, frozen V52 edge vs direct at 2 s. Development only.')
    print(paired[(paired.domain=='full')&(paired.method=='v52_edge')].round(4).to_string(index=False))
    print('Secondary fixed variants at 2 s:')
    print(paired[(paired.domain=='full')&(paired.horizon==2)].round(4).to_string(index=False))
    print('Interior-only audit is saved separately in summary.csv and paired.csv; no validation threshold selection.')
    if images:
        page=out/'index.html'
        hs=sorted({h for h,_ in images})
        chunks=['<!doctype html><meta charset="utf-8"><title>V53A</title><style>body{font:16px system-ui;margin:auto;width:96%;max-width:1320px}img{width:100%}nav{position:sticky;top:0;background:white;padding:12px}h2{scroll-margin-top:60px}</style><h1>V53A / Region to outline</h1>',
                '<p>Frozen forecast comparison. Oracle edges are target diagnostics only.</p>',
                '<nav>'+''.join(f'<a href="#h{h}">{h:g} s</a> &nbsp; ' for h in hs)+'</nav>']
        for h in hs:
            chunks.append(f'<h2 id="h{h}">{h:g} seconds</h2>')
            chunks.extend(f'<img loading="lazy" src="{name}" alt="Forecast comparison">' for hh,name in images if hh==h)
        page.write_text('\n'.join(chunks),encoding='utf-8')
        if not args.no_open:webbrowser.open(page.resolve().as_uri())
    print('Saved',out,flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True,help='Completed V52B folder')
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--cpu',action='store_true')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--no-gallery',action='store_true')
    ap.add_argument('--no-open',action='store_true')
    args=ap.parse_args()
    if args.batch_size<1:ap.error('Positive batch size required')
    run=args.run.resolve()
    for f in [run/'paired.pt',run/'windows.csv',run/'split.csv',run.parent/'spatial.pt',run.parent.parent/'motion.npy']:
        if not f.is_file():ap.error('Required file missing: '+str(f))
    out=run/('v53a_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    (out/'args.json').write_text(json.dumps(vars(args),default=str,indent=2))
    evaluate(run,args,out)

if __name__=='__main__':main()
