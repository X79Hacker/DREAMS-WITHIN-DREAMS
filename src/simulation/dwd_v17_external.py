"""Frozen V17 comparison on the previously evaluated V16 external cohort.
Run from C:\\Dreams-Within-Dreams. No fitting or threshold selection.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from PIL import Image, ImageDraw, ImageFont
import dwd_v17_future_warp as v17

v16 = v17.v16
digest = v17.digest
load = lambda path: json.loads(path.read_text(encoding='utf-8-sig'))


def frozen(model,path,device):
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return model.requires_grad_(False).eval().to(device)


def find_cache(root,name,sig):
    # The two V16 evaluators used different cache keys.
    for key in (sig,name):
        folder = root/digest(key.encode())
        if all((folder/p).is_file() for p in ('data.npz','rgb.npy')):
            if key==name and (not (folder/'episode.json').is_file() or
                            load(folder/'episode.json')['signature']!=sig):
                continue
            return folder


def signature(name,read):
    mod = getattr(v16.v10,'motion',v16.v10)
    if hasattr(mod,'episode_data'):
        return v16.exp.signature({'data':mod.episode_data(read,name)})
    return v16.exp.signature(v16.v10.load_episode(name,read))


def font(size,bold=False):
    for face in (('segoeuib.ttf','DejaVuSans-Bold.ttf') if bold else ('segoeui.ttf','DejaVuSans.ttf')):
        try:
            return ImageFont.truetype(face,size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def gallery(path,name,old,pred,truth,rank,mean_gain):
    # Same chronological middle window for each selected episode.
    j = len(truth)//2
    rgb = np.load(old/'rgb.npy',mmap_mode='r')
    with np.load(old/'data.npz') as a:
        anchor = int(a['past'][j,-1])
        future = a['future'][j]
    canvas = Image.new('RGB',(2030,1210),'#f2f6fb')
    d = ImageDraw.Draw(canvas)
    def label(x,y,s,size=22,bold=False,color='#16324a'):
        d.text((x,y),s,font=font(size,bold),fill=color)
    label(32,15,'Road boundary forecast   /   '+rank+' episode gain vs V16',32,True)
    label(32,65,Path(name).name+'    |    mean gain %+.4f    |    middle window %d'%(mean_gain,j+1),22)
    label(32,115,'Current view',21,True)
    canvas.paste(Image.fromarray(np.asarray(rgb[anchor])).resize((320,180)),(32,151))
    label(385,145,'Overlay key',24,True)
    for i,(color,title) in enumerate([('#65edb6','Overlap'),('#ffae52','Prediction only'),('#5abbff','Truth only')]):
        x=385+i*370
        d.rectangle((x,202,x+32,234),fill=color)
        label(x+46,200,title,22)
    label(385,263,'Future images are shown for evaluation only. All masks use the same 80 x 45 grid.',22)
    for k,h in enumerate(v17.HORIZONS):
        y=350+k*285
        frame=np.asarray(rgb[future[k]])
        for col,key in enumerate(['truth','v16','unwarped','v17']):
            x=30+col*498
            target=truth[j,k]
            if key=='truth':
                title='%.1f s   /   Ground truth'%h
                mask=target.astype('uint8')*2
            else:
                pr=pred[key][j,k]
                score=((pr&target).sum()+1)/((pr|target).sum()+1)
                title={'v16':'V16','unwarped':'Unwarped','v17':'V17'}[key]+'    IoU %.3f'%score
                mask=pr.astype('uint8')+2*target.astype('uint8')
            label(x,y,title,22,True)
            base=Image.fromarray(frame).resize((448,252))
            pixels=np.asarray(base).copy()
            overlay=np.asarray(Image.fromarray(mask).resize(base.size,Image.Resampling.NEAREST))
            for code,color in enumerate([(255,174,82),(90,187,255),(101,237,182)],1):
                pixels[overlay==code]=color
            canvas.paste(Image.fromarray(pixels),(x,y+29))
    canvas.save(path)


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('v17_future_warp_20261214_232312_632935'))
    parser.add_argument('--previous',type=Path,default=Path('v16_new_track_20261214_225125'))
    parser.add_argument('--cache',type=Path,default=Path('dataset_cache/v16_external'))
    parser.add_argument('--batch-size',type=int,default=2)
    args=parser.parse_args()
    if args.batch_size<1:
        parser.error('Batch size must be positive')
    cfg=load(args.run/'config.json')
    run=Path(cfg['v16_run'])
    cfg16=load(run/'config.json')
    prior=load(args.previous/'protocol.json')
    root=Path(prior['new_root'])
    if Path(prior['v16_run']).resolve()!=run.resolve():
        raise ValueError('Previous comparison used a different V16 run')
    v14=Path(cfg16['v14'])
    meta=load(v14/'run_metadata.json')
    dev=pd.read_csv(args.run/'episode_split.csv')
    excluded=set(dev.telemetry_sha256)
    ref=pd.read_csv(args.previous/'episodes.csv')
    names=ref.episode.unique().tolist()
    if (len(names)!=prior['episodes'] or ref.duplicated(['episode','horizon_s']).any()
            or any(set(g.horizon_s)!=set(v17.HORIZONS) for _,g in ref.groupby('episode'))):
        raise ValueError('Incomplete previous episode table')
    readers=dict(v16.v10.discover([root]))
    missing=set(names)-readers.keys()
    if missing:
        raise FileNotFoundError('Restore the original episode paths: '+str(sorted(missing)[:3]))
    paths={'v16':run/'spatial.pt','control':Path(cfg16['v15_run'])/'control.pt',
           'unwarped':args.run/'unwarped.pt','v17':args.run/'v17.pt'}
    hashes={key:digest(p.read_bytes()) for key,p in paths.items()}
    if hashes['v16']!=cfg['v16_sha256'] or hashes['control']!=cfg16['control_sha256']:
        raise ValueError('Changed V16 or control checkpoint')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    spatial=frozen(v16.Spatial(cfg16['width'],not cfg16['no_align']),paths['v16'],device)
    heads={key:frozen(v17.Correction(),paths[key],device) for key in ('unwarped','v17')}
    epochs=load(args.run/'best.json')['epochs']
    print('Frozen evaluation |',device,'| selected epochs',epochs,'| episodes',len(names),flush=True)
    cache=Path('dataset_cache/v17_external')/cfg['feature_key']
    out=Path('v17_external_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print('Output',out.resolve(),flush=True)
    seen,rows,files={},[],{}
    control=None
    coverage=0
    for n,name in enumerate(names,1):
        read=readers[name]
        sig=signature(name,read)
        if sig in excluded or name in set(dev.episode) or sig in seen:
            raise ValueError('Development overlap or duplicate: '+name)
        seen[sig]=name
        old=find_cache(args.cache,name,sig)
        folder=cache/sig
        if old is None:
            old=folder/'control'
            if not all((old/p).exists() for p in ['data.npz','rgb.npy']):
                print('Rebuilding missing V16 external cache:',name,flush=True)
                if control is None:
                    control=frozen(v16.v13.PointHybrid(),paths['control'],device)
                v16.build(old,name,read,meta,control,device,args.batch_size,sig)
        key=digest((old/'data.npz').read_bytes())
        f=folder/key
        if not all((f/p).is_file() for p in ('memory.npy','inputs.npz')):
            v17.prepare(f,old,name,read,spatial,meta,device,args.batch_size)
        dataset=v17.Features()
        coverage+=dataset.add(f,name)
        pred={key:[] for key in ['v16','unwarped','v17']}
        for batch in DataLoader(dataset,batch_size=args.batch_size,shuffle=False):
            inputs,y,_=v17.unpack(batch,device)
            logits={'v16':inputs[-1]}
            for key,model in heads.items():
                logits[key]=model(*inputs,warp=(key=='v17'))
            for key,z in logits.items():
                if not torch.isfinite(z).all():
                    raise ValueError('Nonfinite predictions for '+name)
                pred[key].append((z[:,:,0]>0).cpu().numpy())
        pred={k:np.concatenate(v) for k,v in pred.items()}
        truth=dataset.data[0]['target']>127
        for k,h in enumerate(v17.HORIZONS):
            row=dict(episode=name,horizon_s=h,windows=len(dataset),telemetry_sha256=sig,
                     valid_fraction=float(dataset.data[0]['valid'][:,k].mean()))
            gt=truth[:,k]
            for key,values in pred.items():
                p=values[:,k]
                intersection = (p & gt).sum((1,2))
                union = (p | gt).sum((1,2))
                row[key+'_iou']=float(((intersection+1)/(union+1)).mean())
                row[key+'_mae']=float((p!=gt).mean())
            previous=ref.loc[(ref.episode==name)&(ref.horizon_s==h)].iloc[0]
            if any(not np.isclose(row[key],previous[key],rtol=0,atol=.0005) for key in ('v16_iou','v16_mae')):
                raise ValueError('V16 drift for '+name+' at '+str(h)+'s. Check the saved run and cache.')
            rows.append(row)
        saved=out/('masks_%02d.npz'%n)
        np.savez_compressed(saved,episode=name,truth=truth,**pred)
        files[name]=(old,saved)
        print(f'Scored {n}/{len(names)} | {len(dataset)} windows | {Path(name).name}',flush=True)
    if coverage!=prior['geometry_enabled']:
        raise ValueError('Geometry coverage differs from prior evaluation')
    table=pd.DataFrame(rows)
    table.to_csv(out/'episodes.csv',index=False)
    cols=['v16_iou','unwarped_iou','v17_iou','v16_mae','unwarped_mae','v17_mae','valid_fraction']
    summary=v17.compare(table[['episode','horizon_s']+cols])
    summary.to_csv(out/'by_horizon.csv',index=False)
    avg=table.groupby('episode')[cols].mean()
    macro={}
    for key in ('v16','unwarped'):
        gain=avg.v17_iou-avg[key+'_iou']
        ci=v16.exp.eval11.paired_bootstrap(gain.to_numpy(),seed=117)
        macro[key]=dict(gain=float(gain.mean()),wins=int((gain>0).sum()),ci95=list(map(float,ci)))
    report=dict(episodes=len(names),geometry_enabled=coverage,selected_epochs=epochs,hashes=hashes,
                run=str(args.run.resolve()),previous=str(args.previous.resolve()),macro_vs=macro,
                protocol='Previously evaluated V16 external cohort. Paired episode bootstrap, 10000 draws. No training.',
                gallery='Rank by mean V17 minus V16 IoU across horizons. Middle window per episode.')
    (out/'protocol.json').write_text(json.dumps(report,indent=2))
    print('\nExternal comparison on previously evaluated V16 cohort')
    print(summary[['horizon_s','v16_iou','unwarped_iou','v17_iou','gain_vs_v16','wins_vs_v16',
                   'gain_vs_unwarped','wins_vs_unwarped']].round(4).to_string(index=False))
    for key,m in macro.items():
        lo,hi=m['ci95']
        print(f"V17 vs {key} | macro {m['gain']:+.4f} | 95% CI [{lo:+.4f}, {hi:+.4f}] | wins {m['wins']}/{len(names)}")
    print('Geometry enabled',coverage,'/',len(names),'| V16 scores reproduced')
    ranked=(avg.v17_iou-avg.v16_iou).sort_values()
    for rank,i in [('lowest',0),('median',len(ranked)//2),('highest',-1)]:
        name=ranked.index[i]
        old,path=files[name]
        with np.load(path) as arrays:
            gallery(out/(rank+'.png'),name,old,arrays,arrays['truth'],rank,ranked.iloc[i])
    print('Output',out.resolve())

if __name__=='__main__':
    main()
