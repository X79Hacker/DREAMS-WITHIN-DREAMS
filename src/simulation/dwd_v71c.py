"""V71C: train-only single-window diagnostic using the unchanged V71B loader.
Requires dwd_v71b.py beside this file. No development or test geometry is loaded.
"""
import inspect
import dwd_v71b as source

DIAGNOSTIC = r'''
    # Deliberately use only one training episode and one fixed 2s window.
    r=train.iloc[0]
    print('Training-only diagnostic:',r.episode,flush=True)
    data=prepare(next(train.iloc[:1].itertuples(index=False)))
    candidates=[z for z in data if abs(float(z[4][3])-2)<1e-6 and ((z[3][0]>0)&(z[3][2]>0)).sum()>0]
    if not candidates: raise RuntimeError('No nonempty 2s training window in first episode')
    item=candidates[0]
    x,u,tf,y=[torch.from_numpy(item[k][None]).to(device,dtype=torch.float32) for k in range(4)]
    valid=y[:,2]>0; target=y[:,0]>0
    assert valid.any() and (target&valid).any()
    print('Fixed window',item[4], 'positive fraction',float(target[valid].float().mean()),flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[];grads=[]; final=[]
    for resolution in (30,60):
        torch.manual_seed(56)
        m=Latent().to(device)
        # Only encoder stride changes; kernel, channels and parameter count stay fixed.
        m.enc[0].stride=(120//resolution,)*2
        opt=torch.optim.AdamW(m.parameters(),lr=args.lr)
        for step in range(args.steps+1):
            opt.zero_grad(set_to_none=True)
            pred,states=m(x,u,tf,'aligned_latent',True)
            assert states[-1].shape[-2:]==(resolution,resolution)
            loss=b.a.objective(pred,y)+args.consistency*consistency(states,x,tf)
            assert torch.isfinite(loss)
            if step<args.steps:
                loss.backward()
                for name,param in m.named_parameters():
                    grads.append(dict(resolution=resolution,step=step,name=name,norm=float(param.grad.norm()) if param.grad is not None else float('nan')))
                norm=float(nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True))
            else: norm=float('nan')
            with torch.no_grad():
                logits=pred[:,0][valid]; truth=target[valid].float(); prob=logits.sigmoid()
                soft=float(2*(prob*truth).sum()/(prob.sum()+truth.sum()).clamp_min(1e-8))
                def dice(th):
                    hard=prob>=th
                    return float(2*(hard*truth).sum()/(hard.sum()+truth.sum()).clamp_min(1))
                row=dict(resolution=resolution,step=step,loss=float(loss),soft_dice=soft,dice_05=dice(.5),dice_025=dice(.25),dice_01=dice(.1),positive_fraction=float((prob>=.5).float().mean()),truth_fraction=float(truth.mean()),logit_min=float(logits.min()),logit_max=float(logits.max()),logit_mean=float(logits.mean()),gradient_norm=norm)
                rows.append(row)
                if step%25==0 or step==args.steps: print(row,flush=True)
                if step==args.steps: final.append((resolution,pred[0,0].sigmoid().cpu().numpy()))
            if step<args.steps:opt.step()
        torch.save(m.state_dict(),out/f'overfit_{resolution}.pt')
        pd.DataFrame(rows).to_csv(out/'diagnostics.csv',index=False)
        pd.DataFrame(grads).to_csv(out/'gradients.csv',index=False)
    fig,ax=plt.subplots(1,3,figsize=(12,4))
    ax[0].imshow(np.where(valid[0].cpu().numpy(),target[0].cpu().numpy(),np.nan),vmin=0,vmax=1);ax[0].set_title('Training target')
    for axis,(res,prob) in zip(ax[1:],final):
        axis.imshow(np.where(valid[0].cpu().numpy(),prob,np.nan),vmin=0,vmax=1);axis.set_title(f'{res}x{res} probability')
    for axis in ax:axis.axis('off')
    fig.tight_layout();fig.savefig(out/'predictions.png',dpi=150);plt.close(fig)
    assert all(a.sha(f)==h for f,h in hashes.items())
    print(pd.DataFrame(rows).groupby('resolution').tail(1).to_string(index=False))
    print('Protected hashes passed. Training-only diagnostic saved',out)
'''

def main():
    code=inspect.getsource(source.main)
    # Reuse exact data preparation; do not execute the original train/dev loops.
    marker='    datasets={}'
    assert code.count(marker)==1, 'Unexpected V71B source version'
    code=code.split(marker)[0]+DIAGNOSTIC
    code=code.replace("args=ap.parse_args();self_test()", "ap.add_argument('--steps',type=int,default=300);args=ap.parse_args();assert args.steps>0;self_test()")
    code=code.replace("'v71b_'+", "'v71c_overfit_'+")
    code=code.replace("pd.concat([train,val]).to_csv", "train.iloc[:1].to_csv")
    code=code.replace("primary='aligned_latent vs direct_latent 2s historical_only'", "primary='single training window overfit; 30 vs 60 resolution'")
    code=code.replace('latent_bytes_fp32=C*30*30*4','latent_bytes_fp32=[C*30*30*4,C*60*60*4]')
    env=dict(vars(source));exec(compile(code,'v71c_generated','exec'),env);env['main']()

if __name__=='__main__':main()
