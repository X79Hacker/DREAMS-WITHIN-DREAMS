"""Create side-by-side V10/V11 RGB overlays for representative held-out episodes.

Uses the V10 test split, the paired episode audit CSV, and saved V10/V11 models.
Selects the lowest-, median-, and highest-gain test episodes; samples three
forecast starts in each. No training or checkpoint selection is performed.

Example (Windows):
  python dwd_v11_visualize_test.py "C:\\world model" "C:\\world model1" "C:\\world models" --v10-run "C:\\Dreams-Within-Dreams\\v10_image_outline_20261212_211335" --v11-run "C:\\Dreams-Within-Dreams\\v11_geometry_image_hybrid_20261213_155415" --audit "C:\\Dreams-Within-Dreams\\v11_episode_audit_20261213_163841"
"""
from pathlib import Path
from datetime import datetime
import argparse
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import torch
import dwd_v10b_image_outline as v10
import dwd_v11_geometry_image_hybrid as v11
import dwd_v11_episode_audit as audit


SCALE=4
PANEL_W=v10.IMG_W*SCALE
PANEL_H=v10.IMG_H*SCALE
HEADER=30
ROW_H=PANEL_H+HEADER
GAP=8


def overlay_rgb(image,truth,pred,pred_color):
    base=Image.fromarray(image).resize((PANEL_W,PANEL_H),Image.Resampling.BILINEAR)
    truth=np.asarray(Image.fromarray((truth.astype(np.uint8)*255)).resize((PANEL_W,PANEL_H),Image.Resampling.NEAREST))>0
    pred=np.asarray(Image.fromarray((pred.astype(np.uint8)*255)).resize((PANEL_W,PANEL_H),Image.Resampling.NEAREST))>0
    arr=np.asarray(base).astype(np.float32)
    color=np.zeros_like(arr);color[truth]=[35,245,70];color[pred]=pred_color
    both=truth&pred;color[both]=[255,255,255]
    active=truth|pred
    arr[active]=.28*arr[active]+.72*color[active]
    return Image.fromarray(np.uint8(np.clip(arr,0,255)))


def get_input(base_ds,hybrid_ds,index):
    a=base_ds[index];b=hybrid_ds[index]
    return a,b


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('roots',nargs='*',type=Path,default=[Path(r'C:\world model'),Path(r'C:\world model1'),Path(r'C:\world models')])
    ap.add_argument('--v10-run',type=Path,required=True)
    ap.add_argument('--v11-run',type=Path,required=True)
    ap.add_argument('--audit',type=Path,required=True)
    args=ap.parse_args()

    import json
    split=json.loads((args.v10_run/'split.json').read_text(encoding='utf-8'))
    loaded,by_name=audit.load_split(args.roots,split)
    train_eps=[by_name[n] for n in split['train']]
    forward,turn=v11.fit_command_calibration(train_eps)
    cameras={};trajectories={}
    for name in split['test']:
        ep=by_name[name]
        cam,reason=audit.camera_for(ep)
        cameras[name]=cam
        trajectories[name]=v11.estimated_trajectory(ep['data'],forward,turn)
        if reason: print('Geometry prior disabled for',Path(name).name,reason,flush=True)
    index={e['name']:i for i,e in enumerate(loaded)}
    test_base=v10.WindowSet(loaded,{index[n] for n in split['test']})
    test_hybrid=v11.HybridWindows(test_base,loaded,trajectories,cameras,'test')

    device='cuda' if torch.cuda.is_available() else 'cpu';print('Device',device,flush=True)
    model10=v10.ImageOutlineNet(False).to(device)
    model10.load_state_dict(torch.load(args.v10_run/'concat_model.pt',map_location=device,weights_only=True));model10.eval()
    model11=v11.HybridNet().to(device)
    model11.load_state_dict(torch.load(args.v11_run/'hybrid_model.pt',map_location=device,weights_only=True));model11.eval()

    detail=pd.read_csv(args.audit/'episode_horizon_metrics.csv')
    score=detail.groupby('episode').gain.mean().sort_values()
    picks=[('lowest',score.index[0]),('median',score.index[len(score)//2]),('highest',score.index[-1])]
    print('Selected episodes by mean paired IoU gain:')
    for rank,name in picks:print(f'  {rank}: {Path(name).name} ({score.loc[name]:+.4f})')
    rows_by_episode={}
    for row_id,row in enumerate(test_base.rows):
        name=loaded[row[0]]['name'];rows_by_episode.setdefault(name,[]).append(row_id)

    out=Path.cwd()/('v11_visual_gallery_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir()
    font=ImageFont.load_default()
    columns=['Current input','Future frame + truth','V10 prediction (red) + truth (green)','V11 prediction (blue) + truth (green)']
    for rank,name in picks:
        ids=rows_by_episode.get(name,[])
        if not ids:continue
        # Three evenly spaced starts avoid selecting only a single local moment.
        chosen=[ids[int(round(q*(len(ids)-1)))] for q in (.2,.5,.8)] if len(ids)>1 else [ids[0]]
        canvas=Image.new('RGB',(4*PANEL_W+5*GAP,HEADER+len(chosen)*len(v10.HORIZONS)*ROW_H+GAP),'white')
        draw=ImageDraw.Draw(canvas)
        for ci,title in enumerate(columns):draw.text((GAP+ci*(PANEL_W+GAP),4),title,fill='black',font=font)
        y=HEADER
        for start_number,wi in enumerate(chosen,1):
            base_item,hybrid_item=get_input(test_base,test_hybrid,wi)
            rgb,outline,ha,fa,target=base_item
            hrgb,ho,hha,hfa,htarget,geom=hybrid_item
            with torch.no_grad():
                l10=model10(rgb[None].to(device),outline[None].to(device),ha[None].to(device),fa[None].to(device)).sigmoid()[0,:,0].cpu().numpy()>.5
                l11=model11(hrgb[None].to(device),ho[None].to(device),hha[None].to(device),hfa[None].to(device),geom[None].to(device)).sigmoid()[0,:,0].cpu().numpy()>.5
            row=test_base.rows[wi];ei,past,future,_,_=row;ep=loaded[ei]
            for k,h in enumerate(v10.HORIZONS):
                truth=target[k,0].numpy()>.5
                current=Image.fromarray(ep['rgb'][past[-1]]).resize((PANEL_W,PANEL_H),Image.Resampling.BILINEAR)
                future_rgb=ep['rgb'][future[k]]
                target_panel=overlay_rgb(future_rgb,truth,np.zeros_like(truth),[0,0,0])
                v10_panel=overlay_rgb(future_rgb,truth,l10[k],[255,55,55])
                v11_panel=overlay_rgb(future_rgb,truth,l11[k],[55,105,255])
                panels=[current,target_panel,v10_panel,v11_panel]
                label=f'{rank} gain {score.loc[name]:+.3f} | start {start_number} | horizon {float(h):.1f}s'
                draw.text((GAP,y+4),label,fill='black',font=font)
                for ci,panel in enumerate(panels):canvas.paste(panel,(GAP+ci*(PANEL_W+GAP),y+HEADER))
                y+=ROW_H
        filename=f'{rank}_{Path(name).name}.png'.replace(' ','_').replace(':','_')
        canvas.save(out/filename)
        print('Saved',out/filename,flush=True)
    pd.DataFrame([{'rank':r,'episode':n,'mean_iou_gain':float(score.loc[n])} for r,n in picks]).to_csv(out/'selected_episodes.csv',index=False)
    print('Output',out.resolve())


if __name__=='__main__':main()
