"""Read-only V87a result audit. No fitting, no dataset access, no new test claims."""
import argparse, hashlib, json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

KEY=['layout','episode','anchor','target','region','target_kind','arm','pose']
PK=['layout','episode','anchor','target']
MET=['F1.25','F2.5','F5','F10','pred_to_ref_cm20','ref_to_pred_cm20']

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def paired(d,seed=87):
    d=np.asarray(d,float); require(len(d)>0 and np.isfinite(d).all(),'Invalid paired data')
    rng=np.random.default_rng(seed); b=d[rng.integers(0,len(d),(10000,len(d)))].mean(axis=1)
    return dict(n=len(d),delta=d.mean(),ci_low=np.quantile(b,.025),ci_high=np.quantile(b,.975),wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference-v87',type=Path);p.add_argument('--reference-v86f',type=Path);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:
        r=paired([1,1,1]);assert r['delta']==r['ci_low']==r['ci_high']==1 and r['wins']==3
        assert paired([-1,0,1])['ties']==1
        print('Paired bootstrap synthetic tests passed');return
    require(a.reference_v87 and a.reference_v86f,'Supply both reference folders')
    r=a.reference_v87.resolve();s=a.reference_v86f.resolve(); names=['audit_windows.csv','audit_episodes.csv','packet_bytes.csv','protocol.json','encoding_timing.csv']; paths=[x/n for x in (r,s) for n in names if (x/n).is_file()]; hashes={str(x):digest(x) for x in paths}
    for x in (r,s):
        proto=json.loads((x/'protocol.json').read_text());require(proto.get('status')=='complete' and not proto.get('smoke') and proto.get('packet_limit_bytes')==256,'Need completed full 256-byte runs')
    w=pd.read_csv(r/'audit_windows.csv').set_index(KEY).sort_index();old=pd.read_csv(s/'audit_windows.csv').set_index(KEY).sort_index();require(w.index.is_unique and old.index.is_unique,'Duplicate window keys')
    new=w[~w.index.get_level_values('arm').str.startswith('stable')];pd.testing.assert_frame_equal(new[old.columns],old,check_dtype=False,rtol=1e-10,atol=1e-10)
    b=pd.read_csv(r/'packet_bytes.csv').set_index(PK).sort_index();ob=pd.read_csv(s/'packet_bytes.csv').set_index(PK).sort_index();require(b.index.is_unique and ob.index.is_unique,'Duplicate packet keys');pd.testing.assert_frame_equal(b[ob.columns],ob,check_dtype=False)
    require(set(w.index.droplevel(['region','target_kind','arm','pose']).unique())==set(b.index),'Window/packet mismatch')
    cols=[c for c in b if c.endswith('_bytes')];require((b[cols].notna() & (b[cols]>=0) & (b[cols]<=256) & (b[cols]%1==0)).all().all(),'Invalid byte count')
    e=pd.read_csv(r/'audit_episodes.csv'); require(set(MET)<=set(e),'Missing metrics'); rows=[]
    comparisons=[('stable_fixed',x) for x in ['combined_fixed','spectral_fixed','polyline','distance','action','point','fourier']]+[('stable','combined'),('stable_frozen','combined_frozen'),('stable_learned','combined_learned')]
    for (pose,region),g in e.groupby(['pose','region']):
        for layout,gg in [('ALL',g),*list(g.groupby('layout'))]:
            for metric in MET:
                wide=gg.pivot(index=['layout','episode'],columns='arm',values=metric)
                for arm,ref in comparisons:
                    require(wide[[arm,ref]].notna().all().all(),'Missing paired episode')
                    sign=-1 if metric.endswith('cm20') else 1;scale=1 if sign==-1 else 100
                    d=sign*scale*(wide[arm]-wide[ref]);rows.append(dict(pose=pose,region=region,layout=layout,metric=metric,arm=arm,reference=ref,arm_mean=wide[arm].mean()*scale,reference_mean=wide[ref].mean()*scale,unit='cm' if sign==-1 else 'pp',**paired(d)))
    result=pd.DataFrame(rows); sizes=b[cols].agg(['mean','median','min','max']).T; sizes['mean_unused']=256-sizes['mean']; sizes['at_cap_fraction']=(b[cols]==256).mean()
    require(all(digest(Path(x))==v for x,v in hashes.items()),'Source results changed')
    out=Path.cwd()/('v87b_audit_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir();result.to_csv(out/'paired_audit.csv',index=False);sizes.to_csv(out/'storage_audit.csv');
    t=r/'encoding_timing.csv'
    if t.exists():
        timing=pd.read_csv(t); timing.describe(include='all').to_csv(out/'timing_descriptive.csv')
    (out/'protocol.json').write_text(json.dumps(dict(reference=str(r),baseline=str(s),hashes=hashes,windows=len(b),episodes=int(e.episode.nunique()),note='Positive delta favors stable; bootstrap conditional on sampled episodes/layouts. Saved-result audit only; no record preservation or drift instrumentation.'),indent=2))
    print('Exact saved baseline metrics and packet lengths passed');print(result.query("pose=='learned' and region=='historical_only' and layout=='ALL' and metric=='F2.5'").to_string(index=False));print(sizes.to_string());print('Saved',out)
if __name__=='__main__':main()
