"""V67A: historical information / geometric registration audit.

Run beside V65A, V60A and their original dependencies.
Development X only. No training, no checkpoint writes, no held-out access.
Privileged past perimeter samples are NOT ordinary sensor inputs.
Future pose is used only in explicitly named oracle rows.
The fixed V60B historical-only support is a proxy, not verified occlusion.
"""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter, distance_transform_edt
from PIL import Image, ImageDraw

BASE = Path('v51fix_paired_20261217_165636_126531') / 'v52_20261217_184848_958087' / 'v56a_v52_20261217_202624_872099'
DEFAULT = BASE / 'v60b_20261217_224130_099634'
AUDIT = 'v65a_20261218_003819_134327'
HORIZONS = (.5, 1., 2., 3., 5.)
STEP = .0125  # Approximate straight segments between co-visible sample pairs.

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def raster(points, center, heading):
    p = (np.asarray(points, dtype=complex) - center) * np.exp(-1j * heading)
    r = np.floor(60 - 20*p.real).astype(int)
    c = np.floor(60 - 20*p.imag).astype(int)
    good = (r>=0)&(r<120)&(c>=0)&(c<120)
    m = np.zeros((120,120), bool)
    m[r[good], c[good]] = True
    return m

def edge_pairs(geometry):
    """Stable geometry ordering; no connections across different components."""
    samples = geometry['samples']
    result = []
    for boundary in geometry['boundaries']:
        start, n = int(boundary['sample_start']), int(boundary['sample_count'])
        if start < 0 or n < 0 or start+n > len(samples):
            raise ValueError('Bad boundary sample range')
        ids = np.arange(start, start+n)
        if any(samples[k]['boundary_id'] != boundary['boundary_id'] for k in ids):
            raise ValueError('Boundary sample order mismatch')
        result.extend(zip(ids[:-1], ids[1:]))
        if boundary['closed'] and n > 2:
            result.append((ids[-1], ids[0]))
    return np.array(result, dtype=int).reshape(-1,2)

def visible_memory(points, edges, visible_prefix):
    """Past-only GT point and edge observations. No future states accepted.

    An edge can be approximated only if both adjacent samples were visible
    in at least one SAME past frame. No joining unrelated visible fragments.
    """
    if visible_prefix.ndim != 2 or visible_prefix.shape[1] != len(points) or not len(visible_prefix):
        raise ValueError('Bad visible history')
    now = visible_prefix[-1]
    ever = visible_prefix.any(0)
    keep_edge = (visible_prefix[:,edges[:,0]] & visible_prefix[:,edges[:,1]]).any(0)
    runs = [points[ever]]
    for u,v in edges[keep_edge]:
        n = max(1, int(np.ceil(abs(points[u]-points[v])/STEP)))
        runs.append(np.linspace(points[u],points[v],n+1))
    return points[now], points[ever], np.concatenate(runs), int(keep_edge.sum())

def load_visibility(ep, index, records):
    if len({r['layout_key'] for r in records}) != 1:
        raise ValueError('Expected one static road layout')
    key = records[0]['layout_key']
    g = read_json(ep/index['layouts'][key]['geometry_file'])
    points = np.array([complex(*p['xyz_m'][:2]) for p in g['samples']])
    if not len(points) or not np.isfinite(points).all():
        raise ValueError('Invalid simulator samples')
    if len({p['point_id'] for p in g['samples']}) != len(points):
        raise ValueError('Duplicate geometry IDs')
    edges = edge_pairs(g)
    # Guard against accidental long bridges or malformed sample ordering.
    spacing = float(g['sample_spacing_max_m'])
    if len(edges) and np.max(abs(points[edges[:,0]]-points[edges[:,1]])) > spacing + 1e-4:
        raise ValueError('Adjacent samples exceed declared spacing')
    rows = {}
    with (ep/'world_model/correspondence.jsonl').open(encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip(): continue
            row = json.loads(line)
            if row['frame_id'] in rows: raise ValueError('Duplicate correspondence frame')
            rows[row['frame_id']] = row
    codes = index['visibility_codes']
    states = []
    for r in records:
        z = rows[r['frame_id']]
        if z['layout_key'] != key or z.get('sample_set_id') != r.get('sample_set_id') or abs(float(z['capture_sim_s'])-float(r['capture_sim_s']))>1e-5:
            raise ValueError('Correspondence synchronization mismatch')
        state = np.asarray(z['states'])
        if state.shape != (len(points),) or not np.isin(state,list(codes.values())).all():
            raise ValueError('Invalid visibility states')
        states.append(state)
    states = np.stack(states)
    # Unknown and occluded samples are NEVER admitted to memory.
    visible = states == codes['visible']
    if not visible.any():
        raise ValueError('No verified visible samples; check simulator export')
    known = np.isin(states,[codes['visible'],codes['outside'],codes['occluded']])
    return g, points, edges, visible, known

def sample_polyline(poly, spacing, closed):
    """Reproduce simulator arc-length sampling for grid registration check."""
    p = np.asarray(poly,dtype=float)
    if closed and np.linalg.norm(p[0]-p[-1])>1e-7:
        p=np.concatenate([p,p[:1]])
    lengths=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    if lengths[-1]<1e-8: return np.empty(0,complex)
    n=int(np.ceil(lengths[-1]/spacing))
    s=np.arange(n if closed else n+1)*lengths[-1]/n
    q=np.column_stack([np.interp(s,lengths,p[:,i]) for i in range(3)])
    q=np.round(q,6)
    return q[:,0]+1j*q[:,1]

class WorldGrid:
    """Optional simulator-grid quantization control, not the true target."""
    def __init__(self, meta):
        self.res=float(meta['resolution_m'])
        self.w=int(meta['width']);self.h=int(meta['height'])
        self.ox,self.oy=map(float,meta['origin_xy_m'])
        if not 0<self.res<=.1 or not 0<self.w*self.h<=4_000_000:
            raise ValueError('Unexpected world grid')
        r,c=np.indices((120,120))
        self.local=(60-r-.5)*.05+1j*(60-c-.5)*.05

    def indices(self,p):
        c=np.floor((p.real-self.ox)/self.res).astype(int)
        r=self.h-1-np.floor((p.imag-self.oy)/self.res).astype(int)
        valid=(c>=0)&(c<self.w)&(r>=0)&(r<self.h)
        return r,c,valid

    def render(self, points, center, heading):
        r,c,ok=self.indices(points)
        cells=np.unique(r[ok]*self.w+c[ok])
        x=center+self.local*np.exp(1j*heading)
        r,c,valid=self.indices(x)
        return np.isin(r*self.w+c,cells)&valid

def unit_tests():
    p=np.array([0j,.1+0j,.2+0j,1j,1.1j])
    edges=np.array([[0,1],[1,2],[3,4]])
    states=np.array([[1,0,0,1,0],[0,1,1,0,0],[0,0,0,0,1]],bool)
    now,ever,runs,n=visible_memory(p,edges,states[:2])
    assert np.array_equal(now,p[[1,2]]) and np.array_equal(ever,p[:4])
    assert n==1 and not np.any(runs.imag>1)
    assert n==visible_memory(p,edges,states.copy()[:2])[3]
    # Samples 0 and 1 were visible at DIFFERENT times: no interpolated bridge.
    assert not np.any((runs.real>.001)&(runs.real<.099))
    assert raster(np.array([.025+.025j]),0j,0)[59,59]
    assert raster(np.array([2+.025j+.025]),2+0j,0)[59,59]
    w=WorldGrid(dict(resolution_m=.025,width=240,height=240,origin_xy_m=[-3,-3]))
    assert w.render(np.array([.025+.025j]),0j,0)[59,59]
    assert len(sample_polyline([[0,0,0],[1,0,0]],.1,False))==11
    print('V67A past-only, disconnected-run, ego-grid and world-grid tests passed',flush=True)

def paired(ep, out):
    pairs=[('learned_corrected','learned_raw'),
           ('priv_past_points_learned','learned_corrected'),
           ('priv_past_runs_learned','priv_past_points_learned'),
           ('priv_past_runs_learned','priv_current_points_learned'),
           ('priv_past_runs_oracle','priv_past_runs_learned'),
           ('oracle_corrected','learned_corrected'),
           ('priv_past_runs_oracle','oracle_corrected'),
           ('priv_past_runs_grid_oracle','priv_past_runs_oracle'),
           ('priv_past_runs_grid_learned','priv_past_runs_grid_oracle')]
    rng=np.random.default_rng(6701)
    rows=[]
    for (h,reg),g in ep.groupby(['horizon','region']):
        for metric in ['dice','recall','precision','f1_10cm']:
            piv=g.pivot(index='episode',columns='method',values=metric)
            for method,ref in pairs:
                if method not in piv or ref not in piv:continue
                delta=100*(piv[method]-piv[ref]).dropna().to_numpy()
                n=len(delta)
                if not n:continue
                ci=np.percentile(delta[rng.integers(0,n,size=(5000,n))].mean(1),[2.5,97.5])
                rows.append(dict(horizon=h,region=reg,metric=metric,method=method,reference=ref,
                    episodes=n,wins=int((delta>0).sum()),gain_pp=delta.mean(),low_pp=ci[0],high_pp=ci[1]))
    contrasts=pd.DataFrame(rows);contrasts.to_csv(out/'paired.csv',index=False)
    return contrasts

def picture(out,case,panels,target,valid):
    size=180; gap=10; width=len(panels)*(size+gap)+gap
    img=Image.new('RGB',(width,size+70),'white'); draw=ImageDraw.Draw(img)
    draw.text((gap,8),case,fill='black')
    colors=np.array([[250,250,250],[221,90,36],[48,114,209],[13,132,92]],np.uint8)
    for k,(name,pred) in enumerate(panels):
        x=gap+k*(size+gap)
        rgb=colors[pred.astype(int)+2*target.astype(int)];rgb[~valid]=[190,199,209]
        img.paste(Image.fromarray(rgb).resize((size,size),Image.Resampling.NEAREST),(x,40))
        draw.text((x,25),name,fill='black')
    draw.text((gap,size+47),'Green hit | Orange extra | Blue missed | Gray invalid. Privileged arms are diagnostics only.',fill='black')
    path=out/(case.replace(' ','_').replace(':','_')+'.png')
    img.save(path)
    return path.name

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=DEFAULT)
    parser.add_argument('--audit',type=Path,help='Completed V65A output, default known run under V60B')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    unit_tests()
    if args.self_test:return
    import dwd_v60a as a
    import dwd_v65a as geom
    v,w,b=a.v,a.w,a.b
    run=args.run.resolve()
    audit=(args.audit or run/AUDIT).resolve()
    cfg=read_json(run/'protocol.json')
    if cfg['args'].get('smoke') or cfg.get('budget')!=1024:
        raise ValueError('Use completed V60B run')
    acfg=read_json(audit/'protocol.json')
    if acfg.get('smoke') is not False or 'offset_cm' not in acfg:
        raise ValueError('Use full V65A train-selected offset')
    if audit.parent!=run:
        raise ValueError('V65A must belong to the selected V60B run')
    cm=int(acfg['offset_cm'])
    if cm not in geom.OFFSETS:raise ValueError('Unexpected train-selected offset')
    split=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    train=split[split.role=='train'];val=split[split.role=='val']
    if (set(split.role)!={'train','val'} or split.sha256.duplicated().any()
        or set(split.status)!={'native_candidate'} or split.groupby('group').role.nunique().max()>1
        or set(train.family.str.lower())!={'bypass','doubles','tree'}
        or set(val.family.str.lower())!={'x'} or len(train)!=23 or len(val)!=5):
        raise ValueError('Unexpected original native split; refusing to change it')
    if any('bev model1' in str(p).lower().replace('\\','/').split('/') for p in split.path):
        raise ValueError('BEV model1 is excluded')
    lineage=pd.read_csv(run/'motion_train_windows.csv')
    if set(lineage.episode)!=set(train.sha256):
        raise ValueError('Motion training lineage mismatch')
    calfile=run.parent.parent.parent/'motion.npy'
    files=[run/f for f in ['split.csv','protocol.json','motion_train_windows.csv','motion_residual.npz','windows.csv']]+[calfile,audit/'protocol.json']
    hashes={str(p):a.sha(p) for p in files}
    cal=np.load(calfile,allow_pickle=False)
    with np.load(run/'motion_residual.npz',allow_pickle=False) as z:
        motion={float(h):(z['means'][i],z['stds'][i],z['coefficients'][i]) for i,h in enumerate(z['horizons'])}
    if set(motion)!=set(HORIZONS):raise ValueError('Motion horizon mismatch')
    if args.smoke:val=val.iloc[:1]
    ref=pd.read_csv(run/'windows.csv')
    ref=ref[(ref.seed==56)&(ref.task=='perimeter')&(ref.method=='learned_fourier_1024B')&ref.episode.isin(val.sha256)]
    idx=ref.set_index(['episode','anchor','target','horizon','region'])
    if not idx.index.is_unique or set(ref.episode)!=set(val.sha256):
        raise ValueError('Reference window mismatch')
    out=run/('v67a_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    (out/'protocol.json').write_text(json.dumps(dict(smoke=args.smoke,offset_cm=cm,
        sources=hashes,primary='2s historical-only, privileged past runs learned vs corrected learned',
        remarks='No training. No test. Privileged past GT geometry and future pose oracle are diagnostics only.'),indent=2))
    print('Output',out,'train-selected offset',cm,'cm',flush=True)
    rows=[];coverage=[];gallery=[];seen=set();grid_status=[]
    for epnum,r in enumerate(val.itertuples(index=False),1):
        print('Development',epnum,'/',len(val),r.episode,flush=True)
        ep=Path(r.path)
        data,t,pos,yaw,cmd=v.telemetry(r)
        # Geometry and sensor depth are synchronized by V65A.
        t2,pos2,yaw2,cmd2,clouds,layers,history=geom.load_episode(r,v,w)
        if not np.array_equal(t,t2):raise ValueError('Telemetry replay changed')
        index=read_json(ep/'world_model/index.json')
        rec={v.key(q['image']):q for q in index['records']}
        records=[rec[v.key(s)] for s in data.image]
        g,points,edges,visible,known=load_visibility(ep,index,records)
        meta_path=ep/index['layouts'][records[0]['layout_key']]['bev_prefix']/'grid.json'
        wg=WorldGrid(read_json(meta_path)) if meta_path.is_file() else None
        grid_status.append(dict(episode=r.sha256,source='world-grid metadata' if wg else 'unavailable'))
        dense_all=None
        if wg is not None:
            dense_all=np.concatenate([sample_polyline(x['polyline_xyz_m'],wg.res/3,x['closed']) for x in g['boundaries']])
        cases=ref[(ref.episode==r.sha256)&(ref.region=='full')].sort_values(['anchor','horizon'])
        if args.smoke:cases=cases[cases.horizon==2].head(3)
        for i,group in cases.groupby('anchor'):
            i=int(i)
            p,n=history(i)
            now,past,runs,nedges=visible_memory(points,edges,visible[:i+1])
            coverage.append(dict(episode=r.sha256,anchor=i,layout_samples=len(points),
                visible_now=len(now),visible_ever=len(past),run_edges=nedges,known_rate=float(known[:i+1].mean())))
            for row in group.itertuples(index=False):
                j=int(row.target);h=float(row.horizon)
                key=(r.sha256,i,j,h)
                if not 0<=i<j<len(t) or key in seen or abs(t[j]-t[i]-h)>.111:
                    raise ValueError('Invalid evaluation window')
                seen.add(key)
                f,move,angle,_=a.get_input(t,pos,yaw,cmd,i,j,h,cal)
                q=a.predict(motion[h],f)
                rot=np.exp(1j*yaw[i])
                poses={'base':(pos[i]+move*rot,yaw[i]+angle),
                       'learned':(pos[i]+(move+complex(*q[:2]))*rot,yaw[i]+angle+q[2]),
                       'oracle':(pos[j],yaw[j])}
                c,y=poses['base']
                mraw=raster(p,c,y)
                cur=raster(clouds[i],c,y)
                hist=maximum_filter(mraw,size=5,mode='constant')&~maximum_filter(cur,size=5,mode='constant')
                target,_,valid=layers(j)
                regions={'full':valid,'historical_only':hist&valid}
                pred={}
                for mode,(c,y) in poses.items():
                    pred[mode+'_raw']=raster(p,c,y)
                    pred[mode+'_corrected']=raster(p+n*cm/100.,c,y)
                    pred['priv_current_points_'+mode]=raster(now,c,y)
                    pred['priv_past_points_'+mode]=raster(past,c,y)
                    pred['priv_past_runs_'+mode]=raster(runs,c,y)
                    if wg is not None:
                        pred['priv_past_runs_grid_'+mode]=wg.render(runs,c,y)
                if wg is not None:
                    # All-layout geometry (INCLUDING never observed points).
                    # Registration check ONLY. Not a causal memory prediction.
                    pred['priv_all_map_grid_oracle']=wg.render(dense_all,pos[j],yaw[j])
                for reg,m in regions.items():
                    old=idx.loc[(*key,reg)]
                    if int(old.valid_cells)!=int(m.sum()) or int(old.truth)!=int((m&target).sum()):
                        raise ValueError('Fixed V60B mask/target count drift '+str(key))
                    for method,mask in pred.items():
                        rows.append(dict(seed=56,episode=r.sha256,anchor=i,target=j,horizon=h,
                            task='perimeter',region=reg,method=method,**b.counts(mask,target,m)))
                if h==2 and sum(p.startswith(f'E{epnum:02d}_') for p in gallery)<3:
                    panels=[('Raw projected',pred['learned_raw']),('Corrected',pred['learned_corrected']),
                            ('Priv past points',pred['priv_past_points_learned']),('Priv past runs',pred['priv_past_runs_learned']),
                            ('Priv pose oracle',pred['priv_past_runs_oracle']),('Future reference',target)]
                    gallery.append(picture(out,f'E{epnum:02d}_anchor{i}_target{j}',panels,target,valid))
        print('Windows',len(seen),flush=True)
    expected=set(zip(ref[ref.region=='full'].episode,ref[ref.region=='full'].anchor,ref[ref.region=='full'].target,ref[ref.region=='full'].horizon))
    if not seen or (not args.smoke and seen!=expected):
        raise ValueError('Incomplete original validation window coverage')
    if any(a.sha(p)!=h for p,h in hashes.items()):
        raise ValueError('Protected sources changed during audit')
    df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False)
    ep=b.summarize(df);ep.to_csv(out/'episodes.csv',index=False)
    result=ep.groupby(['horizon','region','method'])[b.METRICS+['fp','pred','truth']].mean()
    result.to_csv(out/'summary.csv')
    pd.DataFrame(coverage).to_csv(out/'visibility_coverage.csv',index=False)
    pd.DataFrame(grid_status).to_csv(out/'grid_status.csv',index=False)
    contrasts=paired(ep,out)
    focus=contrasts[(contrasts.horizon==2)&(contrasts.region=='historical_only')&(contrasts.metric=='dice')]
    lines=['V67A | No neural training. Development only.',
           'Privileged past geometry and actual future pose are diagnostics, not deployable forecasts.',
           '2s historical-only (fixed original support), equal episode means:',
           result.loc[(2.,'historical_only')].round(4).to_string(),
           'Full-grid perimeter Dice by horizon:',
           result.xs('full',level='region').dice.unstack().round(4).to_string(),
           '2s paired diagnostic contrasts (episode bootstrap, descriptive):',
           focus.round(4).to_string(index=False),
           'World-grid rows are optional; all-map oracle checks raster registration, not forecast ability.',
           'Past runs interpolate only adjacent co-visible sample pairs; interpolation is approximate.',
           'Fixed historical support is not verified occlusion. Logged planned controls and past simulator pose supplied.',
           'Protected file hashes and split/window integrity passed. Saved '+str(out)]
    report='\n'.join(lines);(out/'READ_ME.txt').write_text(report,encoding='utf-8');print(report)
    (out/'index.html').write_text('<!doctype html><meta charset=utf-8><title>V67A geometry diagnostics</title><style>body{font:16px system-ui;max-width:1250px;margin:30px auto}img{width:100%}</style><h1>V67A | Geometry diagnostics</h1><p>Privileged past geometry and future pose are diagnostic only. Fixed 2-second examples, not selected by accuracy.</p>'+''.join('<img src="'+p+'">' for p in gallery),encoding='utf-8')

if __name__=='__main__':
    main()
