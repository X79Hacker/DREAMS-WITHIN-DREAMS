"""V55: inference-only memory intervention audit on V54a development split."""
import argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import dwd_v54a as a

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True,help='Completed V54a directory')
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--cpu',action='store_true')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if args.batch_size<1:p.error('batch size must be positive')
    run=args.run.resolve(); base=run.parent
    df=pd.read_csv(base/'split.csv',dtype=str,keep_default_na=False)
    if set(df.role)!={'train','val'} or df.sha256.duplicated().any() or df.groupby('group').role.nunique().max()>1:raise ValueError('Invalid split')
    df=df[df.role=='val']
    if args.smoke:df=df.head(1)
    device='cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    nets=a.models(base,54,device)
    state=torch.load(run/'memory.pt',map_location='cpu',weights_only=True)
    for k,m in nets.items():m.load_state_dict(state[k]);m.eval()
    frozen=a.w.Spatial().to(device).eval()
    frozen.load_state_dict(torch.load(base/'spatial.pt',map_location='cpu',weights_only=True))
    cal=np.load(base.parent/'motion.npy',allow_pickle=False)
    out=run/('v55_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    rows=[]; usage=[]; rng=np.random.default_rng(55)
    for r in df.itertuples(index=False):
        data=a.read(r,cal)
        if args.smoke:data=data[:8]
        print(r.episode,len(data),flush=True)
        for start in range(0,len(data),args.batch_size):
            batch=data[start:start+args.batch_size];x,u,h=a.pack(batch,device,False)
            current=x[:,0]>0; past=x[:,1]>0
            # Current-only features reconstructed from the original feature definition.
            xc=x.clone();xc[:,1]=current;xc[:,2]=current.float()/6;xc[:,3]=current
            for i,q in enumerate(current.cpu().numpy()):xc[i,4]=torch.as_tensor(np.exp(-a.w.dist(q)/3),device=device)
            hc=torch.zeros_like(h);hc[:,-1]=F.max_pool2d(current[:,None].float(),2,2)[:,0].to(h.dtype)
            shuffled=torch.stack([h[i,rng.permutation(a.STEPS).tolist()] for i in range(len(h))])
            m=nets['ordered']
            zs={'frozen':frozen(x,u),'frozen_current':frozen(xc,u),'control':nets['control'](x,u),'pooled':nets['pooled'](x,u,h,False),'ordered':m(x,u,h,True),'ordered_shuffled':m(x,u,shuffled,True),'ordered_branch_zero':m(x,u,torch.zeros_like(h),True),'ordered_base_only':m.base(x,u),'ordered_current':m(xc,u,hc,True)}
            zs={k:z[:,0].cpu().numpy()>=0 for k,z in zs.items()}
            cur=F.max_pool2d(current[:,None].float(),5,1,2)[:,0].cpu().numpy()>0
            hist=F.max_pool2d(past[:,None].float(),5,1,2)[:,0].cpu().numpy()>0
            for i,(_,_,y,_,key) in enumerate(batch):
                ep,anchor,target,horizon=key;t,_,valid=y[:3].astype(bool)
                regions={'full':valid,'current_support':valid&cur[i],'historical_only':valid&hist[i]&~cur[i],'unsupported':valid&~hist[i]&~cur[i]}
                for region,mask in regions.items():
                    truth=t&mask
                    if not truth.any():continue
                    for k,z in zs.items():
                        pred=z[i]&mask;tp=int((pred&truth).sum());npred=int(pred.sum());nt=int(truth.sum())
                        rows.append(dict(episode=ep,anchor=anchor,target=target,horizon=horizon,region=region,method=k,dice=2*tp/(npred+nt),recall=tp/nt,precision=tp/max(npred,1),truth=nt,pred=npred,fn=nt-tp,fp=npred-tp))
                for k in ('ordered_shuffled','ordered_branch_zero','ordered_base_only','ordered_current'):
                    usage.append(dict(episode=ep,horizon=horizon,method=k,changed_fraction=float((zs[k][i]!=zs['ordered'][i])[valid].mean()) if valid.any() else np.nan))
    d=pd.DataFrame(rows)
    if d.empty:raise ValueError('No scored windows')
    d.to_csv(out/'windows.csv',index=False)
    ep=d.groupby(['episode','horizon','region','method'])[['dice','recall','precision','truth','pred','fn','fp']].mean()
    ep.to_csv(out/'episodes.csv');summary=ep.groupby(level=['horizon','region','method']).mean();summary.to_csv(out/'summary.csv')
    pd.DataFrame(usage).to_csv(out/'interventions.csv',index=False)
    pairs=[('ordered','pooled'),('ordered','ordered_shuffled'),('ordered','ordered_branch_zero'),('ordered','ordered_base_only'),('ordered','ordered_current'),('frozen','frozen_current'),('ordered','frozen')]
    results=[]
    for (h,region),g in ep.reset_index().groupby(['horizon','region']):
        for k,ref in pairs:
            z=g[g.method==k].set_index('episode').join(g[g.method==ref].set_index('episode'),lsuffix='_a',rsuffix='_b',how='inner');delta=(z.dice_a-z.dice_b).to_numpy()*100;n=len(delta)
            if not n:continue
            lo,hi=np.percentile(delta[rng.integers(0,n,(5000,n))].mean(1),[2.5,97.5])
            results.append(dict(horizon=h,region=region,model=k,reference=ref,episodes=n,wins=int((delta>0).sum()),gain_pp=delta.mean(),low_pp=lo,high_pp=hi,recall_gain_pp=100*(z.recall_a-z.recall_b).mean()))
    paired=pd.DataFrame(results);paired.to_csv(out/'paired.csv',index=False)
    print('2s primary diagnostic (historical support is a proxy, not true occlusion):')
    print(paired[(paired.horizon==2)&(paired.region=='historical_only')].round(4).to_string(index=False))
    print('Saved',out)
if __name__=='__main__':main()
