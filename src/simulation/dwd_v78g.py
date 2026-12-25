"""Frozen development-only clearance fusion audit; no fitted policy."""
import argparse, hashlib, json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def fuse(f,l):
    valid=np.isfinite(f)&np.isfinite(l)
    return { 'fixed':f,'learned':l,'minimum':np.where(valid,np.minimum(f,l),np.nan),'mean':np.where(valid,(f+l)/2,np.nan),'disagreement_025':np.where(valid,(f+l)/2-.25*abs(f-l),np.nan),'disagreement_100':np.where(valid,(f+l)/2-abs(f-l),np.nan)}
def score(t,e,r,m):
    hazard=t<=r; go=np.isfinite(e)&(e>r+m); miss=int((go&hazard).sum()); false=int((~go&~hazard).sum())
    rate=lambda a,b:a/b if b else np.nan
    return dict(n=len(t),hazards=int(hazard.sum()),missed=miss,false_stops=false,go=int(go.sum()),unknown=int((~np.isfinite(e)).sum()),recall=rate(hazard.sum()-miss,hazard.sum()),false_alarm=rate(false,(~hazard).sum()),go_rate=go.mean(),unsafe_go=rate(miss,go.sum()),unsafe_all=miss/len(t))
def self_test():
    f=np.array([.1,.3,np.nan]); l=np.array([.3,.5,.4]); z=fuse(f,l)
    assert np.allclose(z['minimum'][:2],[.1,.3]); assert np.isnan(z['mean'][2]); assert np.allclose(z['disagreement_100'][:2],[0,.2]); s=score(np.array([.1,.4,.4]),z['minimum'],.2,0); assert s['missed']==0 and s['false_stops']==1 and s['go']==1
    print('Fusion, unknown and decision tests passed')
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference-v78e',type=Path);p.add_argument('--self-test',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args();self_test()
    if a.self_test:return
    if a.reference_v78e is None:p.error('Supply --reference-v78e')
    paths=[a.reference_v78e/k for k in ('protocol.json','exact_replay.json','reverse_candidates.csv')]; hashes={str(x):sha(x) for x in paths}; proto=json.loads(paths[0].read_text()); replay=json.loads(paths[1].read_text()); assert proto['status']=='complete' and not proto['smoke'] and proto['packet_limit_bytes']==1024 and replay['max_abs_diff']<=1e-8
    d=pd.read_csv(paths[2]); keys=['episode','anchor','target','distance_m','offset_deg']; assert not d.duplicated(keys+['arm']).any(); assert set(d.arm)=={'fixed','learned','coarse','detail','one_frame'}; assert (d.groupby(keys).arm.nunique()==5).all(); assert (d.groupby(keys).reference_clearance_m.nunique()==1).all(); assert np.isfinite(d.reference_clearance_m).all(); assert len(d[keys[:3]].drop_duplicates())==proto['development_windows']; r=float(proto['robot_radius_m']); assert np.isfinite(r) and r>0
    w=d.pivot(index=keys,columns='arm',values='estimated_clearance_m'); w['truth']=d.groupby(keys).reference_clearance_m.first(); w=w.reset_index();
    if a.smoke:w=w[w.episode==w.episode.iloc[0]]
    rows=[]
    for ep,g in w.groupby('episode'):
        methods=fuse(g.fixed.to_numpy(),g.learned.to_numpy()); methods.update({k:g[k].to_numpy() for k in ('coarse','detail','one_frame')})
        for name,e in methods.items():
            for cm in np.arange(0,10.01,.5):rows.append(dict(episode=ep,arm=name,margin_cm=cm,**score(g.truth.to_numpy(),e,r,cm/100)))
    e=pd.DataFrame(rows); metrics=['recall','false_alarm','go_rate','unsafe_go','unsafe_all']; s=e.groupby(['arm','margin_cm'])[metrics].mean().reset_index(); counts=e.groupby(['arm','margin_cm'])[['n','hazards','missed','false_stops','go','unknown']].sum().reset_index(); s=s.merge(counts); out=Path('v78g_'+('smoke_' if a.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(); e.to_csv(out/'fusion_episodes.csv',index=False);s.to_csv(out/'fusion_summary.csv',index=False)
    # Descriptive development frontier, not a fitted or independently validated policy.
    frontier=[]
    for arm,g in s.groupby('arm'):
        for target in (.99,1.):
            q=g[(g.recall>=target-1e-12)&(g.go>0)].sort_values(['false_alarm','margin_cm']);
            if len(q):frontier.append(dict(target_recall=target,**q.iloc[0].to_dict()))
    pd.DataFrame(frontier).to_csv(out/'matched_recall.csv',index=False)
    pairs=[]
    for cm,g in e.groupby('margin_cm'):
        for metric in metrics:
            v=g.pivot(index='episode',columns='arm',values=metric)
            for arm in v.columns:
                if arm=='fixed':continue
                z=(v[arm]-v.fixed).dropna().to_numpy()*100
                if len(z):
                    lo,hi=np.quantile(np.random.default_rng(78).choice(z,(10000,len(z))).mean(1),[.025,.975]) if len(z)>1 else (np.nan,np.nan);pairs.append(dict(arm=arm,margin_cm=cm,metric=metric,n=len(z),delta_pp=z.mean(),lo=lo,hi=hi))
    pd.DataFrame(pairs).to_csv(out/'fusion_paired.csv',index=False);assert all(sha(Path(k))==v for k,v in hashes.items());(out/'protocol.json').write_text(json.dumps(dict(reference=str(a.reference_v78e.resolve()),hashes=hashes,smoke=a.smoke,radius_m=r,n_episodes=int(w.episode.nunique()),note='Development only; no training or test access. Fusion of two clearance estimates from same packet, not calibrated uncertainty. No extra packet bytes assumed; computation overhead unmeasured. Matched recall is post hoc descriptive. Unknown stops.'),indent=2));print('Saved',out.resolve())
if __name__=='__main__':main()
