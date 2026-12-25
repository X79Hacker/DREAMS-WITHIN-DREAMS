"""Frozen V60B visual audit: 4 evenly spaced 2s windows per development episode."""
import argparse,json
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import numpy as np

def overlay(pred,truth,mask):
    p=np.asarray(pred,bool)&mask;t=np.asarray(truth,bool)&mask
    rgb=np.full((*p.shape,3),.12);rgb[~mask]=.04
    rgb[p&~t]=[.95,.3,.25];rgb[t&~p]=[.25,.65,1];rgb[p&t]=[.2,.9,.45]
    return rgb

def self_test():
    p=np.array([[1,1],[0,0]],bool);t=np.array([[1,0],[1,0]],bool)
    z=overlay(p,t,np.ones_like(p));assert np.allclose(z[0,0],[.2,.9,.45]) and np.allclose(z[0,1],[.95,.3,.25]) and np.allclose(z[1,0],[.25,.65,1]);print('Overlay self-test passed')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path);ap.add_argument('--self-test',action='store_true');ap.add_argument('--smoke',action='store_true');ap.add_argument('--cpu',action='store_true');args=ap.parse_args();self_test()
    if args.self_test:return
    import torch,pandas as pd
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import dwd_v61a as s
    import dwd_v67a as g
    a,b=s.a,s.b;v,w=a.v,a.w;p=a.persistent
    run=(args.run or g.DEFAULT).resolve();device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    tr,va,seeds,motion,cal,expected,ref,hashes=s.load_source(run,SimpleNamespace(smoke=False),device)
    assert not any('bev model1' in x.lower() for x in list(tr.path)+list(va.path))
    seed=56 if 56 in seeds else seeds[0];net=b.models(seed,'v52',device)['history'];net.load_state_dict(torch.load(run/f'seed_{seed}'/'matched.pt',map_location='cpu',weights_only=True)['learned_fourier_1024B'],strict=True);net.eval()
    out=run/('geometry_audit_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir();rows=[];drift=0
    for r in (va.iloc[:1] if args.smoke else va).itertuples(index=False):
        d,t,pos,yaw,cmd=v.telemetry(r);records={v.key(z['image']):z for z in v.load(Path(r.path)/'world_model/index.json')['records']};clouds=w.depth(Path(r.path),d,t,records)
        data=sorted([z for z in b.a.read(r,cal) if z[4][3]==2.],key=lambda z:z[4][1]);assert data
        ids=np.unique(np.linspace(0,len(data)-1,min(len(data),1 if args.smoke else 4),dtype=int));packet=p.empty();cursor=0
        for idx in ids:
            x,u,y,_,key=data[idx];sig,i,j,h=key;assert key in expected
            while cursor<i:
                packet=a.codec.update(packet,clouds[cursor],float(t[cursor]),1024,'fourier_residual');assert len(packet)<=1024;cursor+=1
            expanded=a.codec.expand(packet);f,move,angle,plan=a.get_input(t,pos,yaw,cmd,i,j,h,cal);assert np.array_equal(u,plan);q=a.predict(motion[h],f)
            bc=pos[i]+move*np.exp(1j*yaw[i]);bh=yaw[i]+angle;lc=bc+complex(*q[:2])*np.exp(1j*yaw[i]);lh=bh+q[2]
            truth=y[0]>0;masks=b.region_masks(torch.from_numpy(x[None]),(y[2]>0)[None]);m=masks['historical_only'][0]
            panels={};before=packet
            for name,c,heading in [('command',bc,bh),('learned',lc,lh),('oracle_pose',pos[j],yaw[j])]:
                feat=p.retrieve(expanded,clouds[i],float(t[i]),c,heading)
                with torch.inference_mode():z=net(torch.from_numpy(feat[None]).to(device),torch.from_numpy(plan[None]).to(device)).cpu().numpy()[0,0]
                assert np.isfinite(z).all()
                if name=='learned':
                    ct=b.counts(z>=0,truth,m);rr=ref.loc[(seed,*key,'historical_only')];assert ct['truth']==int(rr.truth);drift=max(drift,abs(ct['tp']-int(rr.tp)),abs(ct['pred']-int(rr.pred)))
                for kind,pred in [('current',feat[0]>0),('retrieved',feat[1]>0),('network',z>=.5)]:
                    panels[name+' / '+kind]=pred
                    for region,mask in masks.items():
                        rows.append(dict(episode=sig,anchor=i,target=j,horizon=h,seed=seed,pose=name,stage=kind,region=region,packet_bytes=len(packet),position_error_cm=100*abs(c-pos[j]),yaw_error_deg=abs(np.degrees(np.angle(np.exp(1j*(heading-yaw[j]))))),**b.counts(pred,truth,mask[0])))
            assert packet==before
            fig,axs=plt.subplots(3,3,figsize=(12,12));
            for ax,(name,pred) in zip(axs.flat,panels.items()):
                ax.imshow(overlay(pred,truth,m),interpolation='nearest');ax.set_title(name);ax.axis('off')
            fig.suptitle(f'{r.episode} | {i} → {j} | 2s historical-only\nGreen: overlap | red: false positive | blue: missed truth');fig.tight_layout();fig.savefig(out/f'{sig[:12]}_{i}_{j}.png',dpi=140);plt.close(fig)
            print('Audited',r.episode,i,j,flush=True)
    assert rows and all(a.sha(f)==h for f,h in hashes.items());df=pd.DataFrame(rows);df.to_csv(out/'windows.csv',index=False)
    # Micro Dice within each episode, then equal episode mean.
    ep=df.groupby(['episode','pose','stage','region'])[['tp','pred','truth']].sum().reset_index();ep['dice']=2*ep.tp/(ep.pred+ep.truth).replace(0,np.nan);ep['precision']=ep.tp/ep.pred.replace(0,np.nan);ep['recall']=ep.tp/ep.truth.replace(0,np.nan);ep.to_csv(out/'episodes.csv',index=False)
    summary=ep.groupby(['pose','stage','region'])[['dice','precision','recall']].mean();summary.to_csv(out/'summary.csv');print(summary.xs('historical_only',level='region').round(4));print('Replay max count drift',drift,'Protected hashes passed. Saved',out)
    (out/'protocol.json').write_text(json.dumps(dict(seed=int(seed),threshold=.5,selection='evenly spaced 2s development windows, up to four per episode',oracle='diagnostic only',replay_max_count_drift=int(drift),smoke=args.smoke,limitations='BEV audit only; raw image/depth association not audited; single seed; no tuning or test evaluation'),indent=2))
if __name__=='__main__':main()
