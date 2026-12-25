"""V71D: matched train-only loss diagnostic, using exact V71B/C preparation."""
import inspect
import hashlib
import dwd_v71b as source
import dwd_v71c as previous
import torch
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt

ARMS=('original','balanced','balanced_distance')

def distance_target(y,sigma=2.):
    valid=y[:,2]>0; target=(y[:,0]>0)&valid
    maps=[]
    for t in target.detach().cpu().numpy():
        if not t.any(): raise ValueError('Empty boundary target')
        d=distance_transform_edt(~t)
        maps.append(np.exp(-.5*(d/sigma)**2))
    return torch.as_tensor(np.stack(maps),device=y.device,dtype=y.dtype)

def balanced_loss(pred,y):
    valid=y[:,2]>0; t=(y[:,0]>0)[valid].float(); z=pred[:,0][valid]
    if not t.numel() or not t.any() or not (t==0).any(): raise ValueError('Need both classes')
    ce=F.binary_cross_entropy_with_logits(z,t,reduction='none')
    p=z.sigmoid(); dice=1-(2*(p*t).sum()+1e-6)/(p.sum()+t.sum()+1e-6)
    return .5*(ce[t==1].mean()+ce[t==0].mean())+dice

def auxiliary(pred,y,soft):
    # Channel 1 is used as a distance-field head in this arm only.
    valid=y[:,2]>0
    return F.binary_cross_entropy_with_logits(pred[:,1][valid],soft[valid])

def test_losses():
    y=torch.zeros(1,3,120,120);y[:,2]=1;y[:,0,30:90,60]=1
    soft=distance_target(y);assert soft[0,40,60]==1 and soft[0,40,61]<1
    z=torch.zeros_like(y,requires_grad=True)
    loss=balanced_loss(z,y)+.5*auxiliary(z,y,soft);loss.backward()
    assert torch.isfinite(z.grad).all() and z.grad[0,0,40,60]<0 and z.grad[0,0,40,10]>0
    assert z.grad[0,1].abs().sum()>0
    print('V71D balanced and distance loss gradient tests passed')

DIAGNOSTIC=r'''
    r=train.iloc[0]
    data=prepare(next(train.iloc[:1].itertuples(index=False)))
    candidates=[z for z in data if abs(float(z[4][3])-2)<1e-6 and ((z[3][0]>0)&(z[3][2]>0)).sum()>0]
    if not candidates: raise RuntimeError('No nonempty 2s training window')
    item=candidates[0]
    x,u,tf,y=[torch.from_numpy(item[k][None]).to(device,dtype=torch.float32) for k in range(4)]
    valid=y[:,2]>0; target=y[:,0]>0; soft=distance_target(y,args.sigma)
    print('Fixed training window',item[4],flush=True)
    torch.manual_seed(56); init=Latent().to(device)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[]; grads=[]; final=[]
    (out/'diagnostic_protocol.json').write_text(json.dumps(dict(window=item[4],steps=args.steps,seed=56,arms=LOSS_ARMS,lr=args.lr,consistency=args.consistency,sigma=args.sigma,distance_weight=args.distance_weight,parameters=sum(p.numel() for p in init.parameters()),latent_bytes=28800,source_hashes={str(f):a.sha(f) for f in (Path(source.__file__),Path(previous.__file__))}),default=str,indent=2))
    for arm in LOSS_ARMS:
        m=copy.deepcopy(init); opt=torch.optim.AdamW(m.parameters(),lr=args.lr)
        for step in range(args.steps+1):
            opt.zero_grad(set_to_none=True)
            pred,states=m(x,u,tf,'aligned_latent',True)
            assert states[-1].shape[-2:]==(30,30)
            reg=args.consistency*consistency(states,x,tf)
            base=b.a.objective(pred,y) if arm=='original' else balanced_loss(pred,y)
            aux=auxiliary(pred,y,soft) if arm=='balanced_distance' else pred.sum()*0
            loss=base+reg+args.distance_weight*aux
            assert torch.isfinite(loss)
            loss.backward() # also at final evaluation, but no optimizer update then
            for name,param in m.named_parameters():
                if param.grad is not None: assert torch.isfinite(param.grad).all(),name
                grads.append(dict(arm=arm,step=step,name=name,has_gradient=param.grad is not None,norm=float(param.grad.norm()) if param.grad is not None else None))
            norm=float(nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True))
            with torch.no_grad():
                logits=pred[:,0][valid]; truth=target[valid].float(); prob=logits.sigmoid()
                def dice(th):
                    hard=prob>=th
                    return float(2*(hard*truth).sum()/(hard.sum()+truth.sum()).clamp_min(1))
                row=dict(arm=arm,step=step,loss=float(loss),base=float(base),aux=float(aux),consistency=float(reg),soft_dice=float(2*(prob*truth).sum()/(prob.sum()+truth.sum()).clamp_min(1e-8)),dice_05=dice(.5),dice_025=dice(.25),dice_01=dice(.1),positive_fraction=float((prob>=.5).float().mean()),truth_fraction=float(truth.mean()),logit_min=float(logits.min()),logit_max=float(logits.max()),logit_mean=float(logits.mean()),gradient_norm=norm)
                rows.append(row)
                if step%100==0 or step==args.steps: print(row,flush=True)
                if step==args.steps: final.append((arm,pred[0,0].sigmoid().cpu().numpy()))
            if step<args.steps: opt.step()
        torch.save(m.state_dict(),out/f'{arm}.pt')
        pd.DataFrame(rows).to_csv(out/'diagnostics.csv',index=False);pd.DataFrame(grads).to_csv(out/'gradients.csv',index=False)
    fig,ax=plt.subplots(1,4,figsize=(16,4));mask=valid[0].cpu().numpy()
    ax[0].imshow(np.where(mask,target[0].cpu().numpy(),np.nan),vmin=0,vmax=1);ax[0].set_title('Training target')
    for axis,(arm,prob) in zip(ax[1:],final):axis.imshow(np.where(mask,prob,np.nan),vmin=0,vmax=1);axis.set_title(arm)
    for axis in ax:axis.axis('off')
    fig.tight_layout();fig.savefig(out/'predictions.png',dpi=150);plt.close(fig)
    assert all(a.sha(f)==h for f,h in hashes.items())
    print(pd.DataFrame(rows).groupby('arm').tail(1).to_string(index=False));print('Protected hashes passed. Training-only diagnostic saved',out)
'''

def main():
    test_losses()
    code=inspect.getsource(source.main)
    marker='    datasets={}'
    assert code.count(marker)==1
    # Require the same window selection as V71C, not a guessed loader.
    assert "candidates=[z for z in data if abs(float(z[4][3])-2)<1e-6" in previous.DIAGNOSTIC
    code=code.split(marker)[0]+DIAGNOSTIC
    old='args=ap.parse_args();self_test()'
    assert code.count(old)==1
    code=code.replace(old,"ap.add_argument('--steps',type=int,default=1000);ap.add_argument('--sigma',type=float,default=2.);ap.add_argument('--distance-weight',type=float,default=.5);args=ap.parse_args();assert args.steps>0 and args.sigma>0 and args.distance_weight>=0;assert not args.smoke, 'Use --steps 2 for a quick check';self_test()")
    code=code.replace("'v71b_'+","'v71d_loss_'+").replace('pd.concat([train,val]).to_csv','train.iloc[:1].to_csv').replace("primary='aligned_latent vs direct_latent 2s historical_only'","primary='training-only matched loss diagnostic'").replace("arms=ARMS,","arms=LOSS_ARMS,").replace("supervision='endpoint loss through rollout plus aligned observed-support latent consistency'","supervision='matched loss arms; same latent consistency in all arms'")
    env=dict(vars(source));env.update(distance_target=distance_target,balanced_loss=balanced_loss,auxiliary=auxiliary,LOSS_ARMS=ARMS,source=source,previous=previous)
    exec(compile(code,'v71d_generated','exec'),env);env['main']()

if __name__=='__main__':main()
