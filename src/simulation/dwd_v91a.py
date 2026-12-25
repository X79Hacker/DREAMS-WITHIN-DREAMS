"""V91a: frozen V90b controlled pose audit. Run beside dwd_v90b.py."""
from pathlib import Path
import sys
import hashlib

def main():
    parent=Path(__file__).resolve().with_name("dwd_v90b.py")
    source=parent.read_text(encoding="utf-8-sig")
    digest=hashlib.sha256(parent.read_bytes()).hexdigest()
    hook="                for reg in h.REGIONS:"
    finish="    check(bool(rows),'No eligible evaluation windows')"
    output="    meta.update(status='complete',windows=len(pk),episodes=df.episode.nunique(),"
    for marker in (hook,finish,output):
        if source.count(marker)!=1:
            raise RuntimeError("Unsupported V90b source: "+marker)
    source=source.replace(hook, AUDIT+hook)
    source=source.replace(finish, SUMMARY+finish)
    source=source.replace(output, "    check(hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==PARENT_HASH,'Parent changed')\n"+output)
    source=source.replace("v90b_b{args.budget}_","v91a_b{args.budget}_")
    namespace={"__name__":"__main__","__file__":str(parent),"PARENT_HASH":digest}
    exec(compile(source,str(parent),"exec"),namespace)

AUDIT = """
                if 'pose_audit_rows' not in locals():
                    pose_audit_rows=[]
                scenarios=[('zero',0.,0.,0.)]
                for magnitude in (1.,2.,3.,4.,5.):
                    for sign in (-1,1):
                        scenarios.append(('yaw_deg',sign*magnitude,0.,np.deg2rad(sign*magnitude)))
                for magnitude in (1.,2.5,5.,10.):
                    for sign in (-1,1):
                        scenarios.extend([('long_cm',sign*magnitude,sign*magnitude/100,0.),
                                          ('lat_cm',sign*magnitude,1j*sign*magnitude/100,0.)])
                mask=masks['historical_only']
                for target_name,truth,representations in (
                    ('asphalt',road,{k:arms[k] for k in ('adaptive','progressive','hierarchical','stable_fixed','distance','polyline')}),
                    ('paint',paint,{k:probes[k][0] for k in ('adaptive','progressive','hierarchical','stable','distance','polyline')})):
                    ref_a=h.restrict(h.local(truth,tc,th),mask)
                    for axis,amount,shift,rotation in scenarios:
                        center=tc+shift*np.exp(1j*th)
                        angle=th+rotation
                        for method,geometry in representations.items():
                            pred_a=h.restrict(h.local(geometry,center,angle),mask)
                            pose_audit_rows.append(dict(**info,region='historical_only',target_kind=target_name,
                                arm=method,pose='controlled',axis=axis,amount=amount,
                                **h.continuous(pred_a,ref_a)))
"""
SUMMARY = """
    audit=pd.DataFrame(pose_audit_rows)
    audit.to_csv(out/'pose_audit_windows.csv',index=False)
    afields=['episode','region','arm','pose','target_kind','nx','ny','d20_sum','e20_sum']+[p+str(tol) for tol in h.TOLS for p in ('px','ry')]
    aggregated=[]
    for (layout,axis,amount),g in audit.groupby(['layout','axis','amount']):
        aggregated.append(h.aggregate(g[afields]).assign(layout=layout,axis=axis,amount=amount))
    ae=pd.concat(aggregated,ignore_index=True)
    ae.to_csv(out/'pose_audit_episodes.csv',index=False)
    report=[]
    for (target,axis,amount),g in ae.groupby(['target_kind','axis','amount']):
        wide=g.pivot(index=['layout','episode'],columns='arm',values='F2.5')*100
        zero=ae[(ae.target_kind==target)&(ae.axis=='zero')].pivot(index=['layout','episode'],columns='arm',values='F2.5')*100
        check(wide.index.equals(zero.index) and not wide.isna().any().any(),'Audit pairing drift')
        for method in wide:
            report.append(dict(target=target,axis=axis,amount=amount,arm=method,
                F2p5_pct=wide[method].mean(),**paired(wide[method]-zero[method],args.smoke)))
    report=pd.DataFrame(report)
    report.to_csv(out/'pose_audit_sensitivity.csv',index=False)
    print('Controlled pose audit (delta_pp relative to own oracle)')
    print(report.round(3).to_string(index=False))
"""
if __name__=="__main__":
    main()
