"""Frozen V52 diagnostics. Keep beside dwd_v52.py and dwd_v51_fix.py.
Only validation episodes. Future poses and labels are diagnostic references.
"""
from pathlib import Path
from datetime import datetime
import argparse,json
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.spatial import cKDTree
import dwd_v52 as w
v=w.v

def ratio(x,y):
    return float(x)/y if y else np.nan

def mask(ep,b,layer):
    path=ep/b['ego_prefix']/(layer+'.pgm')
    with Image.open(path) as im:
        if im.size!=(120,120): raise ValueError(str(path))
        return np.asarray(im)>0

def visibility(ep,idx,records):
    path=ep/'world_model/correspondence.jsonl'
    if not path.exists(): return None,'missing correspondence'
    codes=idx['visibility_codes']
    if len({r['layout_key'] for r in records})!=1: return None,'multiple layouts'
    geom=ep/idx['layouts'][records[0]['layout_key']]['geometry_file']
    if not geom.exists(): return None,'missing geometry'
    pts=np.asarray([p['xyz_m'][:2] for p in v.load(geom)['samples']])
    if not len(pts): return None,'no samples'
    with path.open(encoding='utf-8-sig') as f:
        rows={b['frame_id']:b for b in map(json.loads,filter(str.strip,f))}
    state=[]
    for b in records:
        z=rows.get(b['frame_id'])
        if not z or z['layout_key']!=b['layout_key'] or len(z.get('states',[]))!=len(pts):
            return None,'incomplete correspondence'
        state.append(z['states'])
    states=np.asarray(state)
    visible=states==codes['visible']
    known=np.isin(states,[codes['visible'],codes['outside'],codes['occluded']])
    if not visible.any() and not known.all(): return None,'visibility unavailable'
    return (pts[:,0]+1j*pts[:,1],visible,known),'ok'

def obs(vis,a,center,angle,pred,truth,valid):
    if vis is None:return {}
    pts,seen,known=vis
    rel=(pts-center)*np.exp(-1j*angle)
    inside=(abs(rel.real)<3)&(abs(rel.imag)<3)
    now=seen[a]
    ever=seen[:a+1].any(0)
    checked=known[:a+1].all(0)
    parts={'current':now,'history':ever&~now,'unseen':~ever&checked,'unknown':~ever&~checked}
    out={}
    # Assign boundary cells to nearby sampled perimeter, with unmatched cells unknown.
    rc=np.argwhere(truth&valid)
    labels=np.full(len(rc),3)
    if inside.any() and len(rc):
        xy=np.c_[60-20*rel.real,60-20*rel.imag][inside]
        distance,inds=cKDTree(xy).query(rc+.5)
        classes=np.argmax(np.stack(list(parts.values())),axis=0)[inside]
        ok=distance<=2
        labels[ok]=classes[inds[ok]]
    hits=pred[truth&valid]
    for i,k in enumerate(parts):
        chosen=labels==i
        out[k+'_share']=ratio(chosen.sum(),len(rc))
        out[k+'_recall']=ratio(hits[chosen].sum(),chosen.sum())
        out[k+'_cells']=int(chosen.sum())
    return out

def quality(p,t,m):
    z=w.metrics(p,t,m,m)
    return {k:z[k] for k in ('dice','f1_10cm','precision','recall','pred','truth')}

def compare_layers(p,bound,paint,m):
    out={}
    p=p&m
    for key,t in [('perimeter',bound),('paint',paint)]:
        d=w.dist(t&m)[p]
        out[key+'_cells']=int((t&m).sum())
        out[key+'_hit']=ratio((d==0).sum(),len(d))
        out[key+'_10cm']=ratio((d<=2).sum(),len(d))
        out[key+'_median_cm']=5*np.median(d) if len(d) and (t&m).any() else np.nan
    return out

def edge(p,t,m,logits):
    rr,cc=np.indices(t.shape)
    band=(rr<2)|(rr>=118)|(cc<2)|(cc>=118)
    out={}
    for name,area in [('top',rr<2),('rim',band),('inside',~band)]:
        neg=m&~t&area
        out[name+'_fp_rate']=ratio((neg&p).sum(),neg.sum())
        out[name+'_negative_cells']=neg.sum()
    # Probe sensitivity to padding/context via a one-cell diagonal input shift
    # only in a separate test if desired. Edge enrichment alone is descriptive.
    out['rim_fp_share']=ratio((p&m&~t&band).sum(),(p&m&~t).sum())
    out['top_max_logit']=float(logits[:2].max())
    return out

def report(df,out,name,keys):
    df.to_csv(out/(name+'_windows.csv'),index=False)
    ep=df.groupby(['episode']+keys).mean(numeric_only=True).drop(columns=['anchor','target'],errors='ignore')
    ep.to_csv(out/(name+'_episodes.csv'))
    avg=ep.groupby(level=keys).mean()
    avg.to_csv(out/(name+'.csv'))
    return avg

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True,help='Completed v52 folder under its V51 parent')
    ap.add_argument('--cpu',action='store_true')
    args=ap.parse_args()
    run=args.run.resolve()
    df=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    if df.sha256.duplicated().any():raise ValueError('Duplicate episode')
    val=df[df.role=='val']
    if val.empty: raise ValueError('No validation episodes')
    settings=v.load(run/'args.json')
    if settings.get('smoke'): raise ValueError('Select full V52 output')
    bs=settings['batch_size']
    cal=np.load(run.parent/'motion.npy',allow_pickle=False)
    device='cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    model=w.Spatial()
    model.load_state_dict(torch.load(run/'spatial.pt',map_location='cpu',weights_only=True))
    model.to(device).eval()
    saved=pd.read_csv(run/'windows.csv')
    saved=saved[saved.model=='V52 spatial'].set_index(['episode','anchor','target','horizon'])
    if not saved.index.is_unique or set(saved.index.get_level_values(0))!=set(val.sha256):
        raise ValueError('Saved window/split mismatch')
    out=run/('audit_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Output',out,device,flush=True)
    scores=[]; sem=[]; rows=[]; drift=[]; coverage=[]
    for r in val.itertuples(index=False):
        ep=Path(r.path)
        d,t,pos,yaw,cmd=v.telemetry(r)
        idx=v.load(ep/'world_model/index.json')
        rec={v.key(b['image']):b for b in idx['records']}
        records=[rec[v.key(name)] for name in d.image]
        clouds=w.depth(ep,d,t,rec)
        vis,status=visibility(ep,idx,records)
        print(r.episode,'visibility',status,flush=True)
        coverage.append(dict(episode=r.sha256,visibility=status))
        cache={}
        def layers(i):
            if i not in cache:
                cache[i]=tuple(mask(ep,records[i],k) for k in ['boundary','paint','valid'])
            return cache[i]
        work=[]; anchors=set()
        for k in saved.index:
            sig,a,j,h=k
            if sig!=r.sha256: continue
            if not 0<=a<j<len(t) or abs(t[j]-t[a]-h)>.111: raise ValueError('Invalid window')
            if a not in anchors:
                anchors.add(a)
                b,paint,m=layers(a)
                now=w.features(clouds,t,a,pos[a],yaw[a])
                for label,p in [('current',now[0]>0),('memory',now[1]>0)]:
                    sem.append(dict(episode=sig,anchor=a,source=label,**compare_layers(p,b,paint,m)))
                    scores.append(dict(episode=sig,anchor=a,target=a,horizon=0.,model=label,**quality(p,b,m)))
            move,ang,u=v.plan(cmd[a:j],np.diff(t[a:j+1]),cal,h)
            center=pos[a]+move*np.exp(1j*yaw[a])
            heading=yaw[a]+ang
            x=w.features(clouds,t,a,center,heading)
            work.append((k,x,u,center,heading))
        for start in range(0,len(work),bs):
            batch=work[start:start+bs]
            x,u=[torch.from_numpy(np.stack([a[i] for a in batch])).to(device) for i in [1,2]]
            z=model(x,u)[:,0].cpu().numpy()
            for (k,x,u,center,heading),logits in zip(batch,z):
                sig,a,j,h=k
                meta=dict(episode=sig,anchor=a,target=j,horizon=h)
                truth,paint,m=layers(j)
                pred=logits>=0
                mem=x[1]>0
                masks={'memory':mem,'V52':pred}
                for name,c,q in [('oracle_xy',pos[j],heading),('oracle_yaw',center,yaw[j]),('oracle_both',pos[j],yaw[j])]:
                    masks[name]=w.features(clouds,t,a,c,q)[1]>0
                sc={name:quality(p,truth,m) for name,p in masks.items()}
                for name,s in sc.items(): scores.append(dict(**meta,model=name,**s))
                drift.append(abs(sc['V52']['dice']-saved.at[k,'dice']))
                correct=mem&truth&m
                added=pred&~mem&m
                lost=correct&~pred
                arow=dict(**meta,xy_cm=100*abs(center-pos[j]),
                    yaw_deg=abs(np.angle(np.exp(1j*(heading-yaw[j])),deg=True)),
                    mem_correct=correct.sum(),lost_correct=lost.sum(),
                    kept_fraction=ratio((correct&pred).sum(),correct.sum()),
                    added_correct=(added&truth).sum(),added_extra=(added&~truth).sum(),
                    removed_extra=(mem&m&~truth&~pred).sum(),
                    **edge(pred,truth,m,logits),**obs(vis,a,pos[j],yaw[j],pred,truth,m))
                for label in ['oracle_xy','oracle_yaw','oracle_both','V52']:
                    for metric in ['dice','f1_10cm']:
                        arow[label+'_'+metric+'_gain_pp']=100*(sc[label][metric]-sc['memory'][metric])
                rows.append(arow)
    if len(rows)!=len(saved) or not rows: raise ValueError('Incomplete replay')
    pd.DataFrame(coverage).to_csv(out/'visibility_status.csv',index=False)
    a=report(pd.DataFrame(scores),out,'alignment',['horizon','model'])
    b=report(pd.DataFrame(sem),out,'layers',['source'])
    c=report(pd.DataFrame(rows),out,'diagnostics',['horizon'])
    print('Validation windows',len(rows),'max saved Dice drift',max(drift))
    if max(drift)>1e-5: print('WARNING: replay differs from saved results')
    print('Geometry only at 0 s. Oracle rows use future pose for diagnosis only.')
    print(a.round(4).to_string())
    print('Anchor observations compared to simulator layers')
    print(b.round(4).to_string())
    print('Motion error and memory F1@10cm change in percentage points')
    print(c[['xy_cm','yaw_deg','oracle_xy_f1_10cm_gain_pp','oracle_yaw_f1_10cm_gain_pp','oracle_both_f1_10cm_gain_pp','V52_f1_10cm_gain_pp']].round(3).to_string())
    print('Decoder edits and false positives per valid negative cell')
    print(c[['mem_correct','lost_correct','kept_fraction','added_correct','added_extra','removed_extra','top_fp_rate','rim_fp_rate','inside_fp_rate']].round(4).to_string())
    print('Visibility proxy from nearest simulator sample within 10 cm, through anchor only')
    cols=[s for s in c if s.endswith(('_share','_recall')) and s!='rim_fp_share']
    print(c[cols].round(4).to_string() if cols else 'Unavailable. See visibility_status.csv')
    print('Saved',out)
if __name__=='__main__':main()
