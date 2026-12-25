"""Export visual examples from the saved V10b held-out test split.

Example:
  python dwd_v10_visualize.py "C:\\world model" "C:\\world model1" "C:\\world models" --run "C:\\Dreams-Within-Dreams\\v10_image_outline_YYYYMMDD_HHMMSS"
"""
from pathlib import Path
import argparse,json,zipfile
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
import dwd_v10b_image_outline as v10


def overlay(image,truth,pred=None,baseline=None):
    base=image.resize((480,270),Image.Resampling.BILINEAR).convert('RGB')
    arr=np.asarray(base,dtype=np.float32).copy()
    def color_mask(mask,color,alpha=.55):
        nonlocal arr
        m=Image.fromarray((mask.astype(np.uint8)*255)).resize((480,270),Image.Resampling.NEAREST)
        m=np.asarray(m)>0
        c=np.asarray(color,dtype=np.float32)
        arr[m]=arr[m]*(1-alpha)+c*alpha
    if baseline is not None: color_mask(baseline,(0,120,255))
    if truth is not None: color_mask(truth,(0,230,40))
    if pred is not None: color_mask(pred,(255,30,30))
    return Image.fromarray(np.uint8(np.clip(arr,0,255)))


def mask_panel(mask):
    m=Image.fromarray(np.uint8(mask)*255).resize((480,270),Image.Resampling.NEAREST)
    canvas=Image.new('RGB',(480,270),(22,22,22))
    canvas.paste((245,245,245),mask=m)
    return canvas


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('roots',nargs='*',type=Path,default=[Path(r'C:\world model'),Path(r'C:\world model1'),Path(r'C:\world models')])
    ap.add_argument('--run',required=True,type=Path)
    ap.add_argument('--examples',type=int,default=4)
    args=ap.parse_args()
    split=json.loads((args.run/'split.json').read_text())
    result=json.loads((args.run/'results.json').read_text())
    test_names=split['test']
    selected=result['selected']
    attention=selected=='cross_attention'
    model=v10.ImageOutlineNet(attention)
    state=torch.load(args.run/(selected+'_model.pt'),map_location='cpu',weights_only=True)
    model.load_state_dict(state);model.eval()
    torch.set_num_threads(1)

    discovered=v10.discover(args.roots)
    by_name={name:read for name,read in discovered}
    missing=[n for n in test_names if n not in by_name]
    if missing:raise SystemExit('Could not find test episodes: '+str(missing[:3]))
    picks=np.linspace(0,len(test_names)-1,min(args.examples,len(test_names))).round().astype(int)
    out=args.run/'visual_examples';out.mkdir(exist_ok=True)
    sheets=[]
    for n in picks:
        name=test_names[int(n)];read=by_name[name]
        print('Rendering',name,flush=True)
        ep=v10.load_episode(name,read)
        windows=v10.WindowSet([ep],{0})
        if not len(windows): print('  no valid forecast windows');continue
        wi=len(windows)//2
        batch=windows[wi]
        rgb,outline,hist_action,future_action,target=batch
        with torch.no_grad():
            logits=model(rgb[None],outline[None],hist_action[None],future_action[None])[0]
            prob=logits.sigmoid().numpy()
        _,past,future,_,_=windows.rows[wi]
        current_i=past[-1]
        current_outline=outline[-1,0].numpy()>.5
        cells=[]
        with read(str(ep['data'].image.iloc[current_i])) as f:
            current=Image.open(f).convert('RGB')
        cells.append(current.resize((480,270),Image.Resampling.BILINEAR))
        ious=[]
        for h,j in enumerate(future):
            truth=target[h,0].numpy()>.5
            pred=prob[h,0]>.5
            base_mask=current_outline
            inter=np.logical_and(pred,truth).sum();union=np.logical_or(pred,truth).sum()
            pi=np.logical_and(base_mask,truth).sum();pu=np.logical_or(base_mask,truth).sum()
            ious.append((inter+1)/(union+1))
            with read(str(ep['data'].image.iloc[j])) as f:
                future_image=Image.open(f).convert('RGB')
            cells.append(overlay(future_image,truth,pred))
        bottom=[mask_panel(current_outline)]
        for h,j in enumerate(future):
            truth=target[h,0].numpy()>.5
            with read(str(ep['data'].image.iloc[j])) as f:
                future_image=Image.open(f).convert('RGB')
            bottom.append(overlay(future_image,truth,baseline=current_outline))
        sheet=Image.new('RGB',(1920,620),'white');draw=ImageDraw.Draw(sheet);font=ImageFont.load_default()
        labels=['Current RGB input','0.2 s  green=true red=prediction',
                '0.5 s  green=true red=prediction','1.0 s  green=true red=prediction']
        low=['Current outline','0.2 s  green=true blue=persistence',
             '0.5 s  green=true blue=persistence','1.0 s  green=true blue=persistence']
        for col in range(4):
            x=col*480
            draw.text((x+8,6),labels[col],fill='black',font=font)
            sheet.paste(cells[col],(x,26))
            draw.text((x+8,302),low[col],fill='black',font=font)
            sheet.paste(bottom[col],(x,322))
        draw.text((10,600),name+' | model IoU by horizon: '+', '.join(f'{v:.3f}' for v in ious),fill='black',font=font)
        safe=''.join(ch if ch.isalnum() else '_' for ch in name.split('/')[-1].split('\\')[-1])[:48]
        sheet.save(out/(safe+'.png'))
        sheets.append(sheet)
    if not sheets:raise SystemExit('No visual examples produced')
    cols=2;rows=(len(sheets)+cols-1)//cols
    gallery=Image.new('RGB',(cols*1920,rows*620),'white')
    for i,sheet in enumerate(sheets):gallery.paste(sheet,((i%cols)*1920,(i//cols)*620))
    gallery.save(out/'gallery.png')
    print('Selected model',selected,'| visual examples',len(sheets))
    print('Saved',out.resolve())


if __name__=='__main__':main()
