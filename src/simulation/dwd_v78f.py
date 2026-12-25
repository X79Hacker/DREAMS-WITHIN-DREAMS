"""Frozen V78e candidate decision sensitivity audit; no fitting or driving."""
import argparse,json,hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def decisions(est,radius,margin):
    return np.where(~np.isfinite(est),'unknown',np.where(est<=radius+margin,'stop','provisional_go'))
def self_test():
    assert decisions(np.array([.1,.2,.3,np.nan]),.2,0).tolist()==['stop','stop','provisional_go','unknown']
    assert decisions(np.array([.25]),.2,.1)[0]=='stop'
    print('Decision threshold and unknown tests passed')
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference-v78e',type=Path);p.add_argument('--self-test',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args();self_test()
    if a.self_test:return
    if a.reference_v78e is None:p.error('Supply --reference-v78e')
    ref=a.reference_v78e; paths=[ref/k for k in ('protocol.json','exact_replay.json','reverse_candidates.csv')]; hashes={str(x):sha(x) for x in paths}
    protocol=json.loads(paths[0].read_text()); replay=json.loads(paths[1].read_text()); assert protocol['status']=='complete' and not protocol['smoke'] and protocol['packet_limit_bytes']==1024 and replay['max_abs_diff']<=1e-8
    d=pd.read_csv(paths[2]); keys=['episode','anchor','target','distance_m','offset_deg']; arms=['one_frame','coarse','detail','fixed','learned']; assert set(d.arm)==set(arms) and not d.duplicated(keys+['arm']).any(); assert (d.groupby(keys).arm.nunique()==5).all(); assert (d.groupby(keys).reference_clearance_m.nunique()==1).all(); assert np.isfinite(d.reference_clearance_m).all(); assert d[keys[:3]].drop_duplicates().shape[0]==protocol['development_windows']
    radius=float(protocol['robot_radius_m']); assert np.isfinite(radius) and radius>0
    if a.smoke:d=d[d.episode==d.episode.iloc[0]].copy()
    rows=[]
    for margin in (-.05,-.025,0,.025,.05,.075,.10,.15,.20):
        for (ep,arm),g in d.groupby(['episode','arm']):
            truth=g.reference_clearance_m.to_numpy()<=radius; dec=decisions(g.estimated_clearance_m.to_numpy(),radius,margin); go=dec=='provisional_go'; stop=~go
            def rate(n,k):return n/k if k else np.nan
            rows.append(dict(episode=ep,arm=arm,margin_cm=round(margin*100,3),candidates=len(g),hazards=int(truth.sum()),missed_hazards=int((go&truth).sum()),unnecessary_stops=int((stop&~truth).sum()),unknown=int((dec=='unknown').sum()),hazard_recall=rate((stop&truth).sum(),truth.sum()),false_alarm_rate=rate((stop&~truth).sum(),(~truth).sum()),go_rate=go.mean(),unsafe_go_rate=rate((go&truth).sum(),go.sum())))
    e=pd.DataFrame(rows); out=Path('v78f_'+('smoke_' if a.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir();e.to_csv(out/'decision_episodes.csv',index=False)
    metrics=['hazard_recall','false_alarm_rate','go_rate','unsafe_go_rate'];e.groupby(['margin_cm','arm'])[metrics].agg(['mean','count']).to_csv(out/'decision_summary.csv')
    pairs=[]
    for margin,g in e.groupby('margin_cm'):
        for metric in metrics:
            w=g.pivot(index='episode',columns='arm',values=metric)
            for arm,base in [('learned','fixed'),('learned','one_frame'),('fixed','one_frame')]:
                z=(w[arm]-w[base]).dropna().to_numpy()*100
                if len(z):
                    lo,hi=np.quantile(np.random.default_rng(78).choice(z,(10000,len(z))).mean(1),[.025,.975]) if len(z)>1 else (np.nan,np.nan)
                    pairs.append(dict(margin_cm=margin,metric=metric,arm=arm,baseline=base,n=len(z),delta_pp=z.mean(),lo=lo,hi=hi))
    pd.DataFrame(pairs).to_csv(out/'decision_paired.csv',index=False)
    assert all(sha(Path(k))==v for k,v in hashes.items());(out/'protocol.json').write_text(json.dumps(dict(reference=str(ref.resolve()),hashes=hashes,radius_m=radius,smoke=a.smoke,n_episodes=int(d.episode.nunique()),note='Development sensitivity only. Finite clearance does not certify free space; provisional go is hypothetical. Unknown stops. Negative margins diagnostic only. No calibrated uncertainty, no threshold selection, no test access.'),indent=2));print('Saved',out.resolve())
if __name__=='__main__':main()
