"""Read-only V51 validation viewer. Keep beside dwd_v51_fix.py."""
import argparse, json, webbrowser
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
import dwd_v51_fix as v

def font(size):
    for f in ('segoeui.ttf','DejaVuSans.ttf','arial.ttf'):
        try: return ImageFont.truetype(f,size)
        except OSError: pass
    return ImageFont.load_default()

def panel(x,y,pa,pb,prob,t,valid,row):
    bg='#eff3f7'
    im=Image.new('RGB',(1520,822),bg)
    d=ImageDraw.Draw(im)
    def text(x,y,s,n=20,c='#162e43'):
        d.text((x,y),s,font=font(n),fill=c)
    text(24,15,f"Episode {row['id']}    /    Frame {row['anchor']} to {row['target']}    /    +{row['horizon']:g} s",27)
    text(1090,20,f"F1@24 change   {row['delta_pp']:+.2f} pp",22)
    def put(a,i,top=False):
        pic=Image.fromarray(a).convert('RGB')
        if top: im.paste(pic.resize((356,200),0),(24+372*i,104))
        else: im.paste(pic.resize((356,356),0),(24+372*i,390))
    for i,(label,a) in enumerate(zip(['Current outline',f"V51A   F1  {row['a']:.3f}",f"V51B   F1  {row['b']:.3f}",'Actual future outline'],[x,pa,pb,y])):
        text(24+372*i,67,label)
        put(np.where(a,15,255).astype('uint8'),i,True)
    for i,label in enumerate(['V51B probability','Predicted boundary >= 0.5','Actual future boundary','Overlap at 0.5']):
        text(24+372*i,350,label)
    pred=prob>=.5
    lut=np.array([[10,19,53],[35,77,133],[25,161,161],[250,216,83],[255,251,215]])
    heat=np.stack([np.interp(prob,np.linspace(0,1,5),c) for c in lut.T],-1).astype('uint8')
    colors=np.array([[255,255,255],[219,79,39],[36,110,206],[11,129,93]],'uint8')
    for i,a in enumerate([heat,colors[pred.astype(int)*3],colors[t.astype(int)*3],colors[pred.astype(int)+2*t.astype(int)]]):
        a[~valid]=[196,205,215]
        put(a,i)
    text(24,757,'0',16)
    for i in range(285):
        d.line((45+i,762,45+i,777),fill=tuple(int(np.interp(i/284,np.linspace(0,1,5),c)) for c in lut.T))
    text(339,757,'1',16)
    text(396,756,"BEV Dice   %.3f"%row['dice'],19)
    text(768,756,'Forward up   /   5 cm per cell',17)
    for i,(s,c) in enumerate([('Hit','#0b815d'),('Extra','#db4f27'),('Miss','#246ece'),('Invalid','#667788')]):
        text(1140+88*i,756,s,17,c)
    text(24,790,'Outline masks at 320 x 180. F1 uses HD reference points. BEV shows the future robot frame. Gray cells are excluded.',16)
    return im

HTML="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Dreams Within Dreams | V51C</title>
<style>body{font:16px system-ui;color:#162e43;background:#eff3f7;margin:16px auto;width:min(97%,1520px)}
h2{margin:5px 0}button,select{padding:7px;border:1px solid #a6b9c9;border-radius:6px;background:white;color:inherit;font:inherit}
nav{display:flex;gap:8px;flex-wrap:wrap;align-items:center}input{flex:1;min-width:100px}img{width:100%}p{margin:8px 0}small{color:#465d74}</style>
<h2>Dreams Within Dreams &nbsp; / &nbsp; V51C</h2>
<p id=check></p><nav>Episode <select id=ep></select> Horizon <select id=hz></select>
<button id=prev>Previous</button><button id=play>Play</button><button id=next>Next</button>
<input id=slider type=range min=0 value=0><span id=counter></span><a id=save download>Save PNG</a></nav>
<p id=stats></p><img id=pic alt="Outline and bird's-eye boundary comparisons">
<small>Playback advances the observation frame at a fixed forecast horizon. Each forecast uses updated history and logged commands. This is not an autonomous rollout. Arrow keys step through frames.</small>
<script>
const data=DATAHERE, $=id=>document.getElementById(id);
$('check').textContent=CHECKHERE;
let timer=null,rows=[];
function options(el,arr){el.replaceChildren(...arr.map(x=>new Option(x,x)))}
options($('ep'),[...new Set(data.map(r=>r.id))]);
function show(i){i=(i+rows.length)%rows.length;let r=rows[i];$('slider').value=i;$('counter').textContent=(i+1)+' / '+rows.length;
$('pic').src=$('save').href=r.png;$('stats').textContent='BEV precision '+r.prec.toFixed(3)+'   |   recall '+r.rec.toFixed(3)+'   |   predicted cells '+r.pred+'   |   actual cells '+r.truth+'   |   mean probability '+r.mean.toFixed(3)}
function refresh(){rows=data.filter(r=>r.id==$('ep').value&&r.horizon==$('hz').value);$('slider').max=rows.length-1;show(0)}
function episode(){let old=$('hz').value||'3',hs=[...new Set(data.filter(r=>r.id==$('ep').value).map(r=>r.horizon))].sort((a,b)=>a-b);options($('hz'),hs);if(hs.includes(+old))$('hz').value=old;refresh()}
$('ep').onchange=episode;$('hz').onchange=refresh;$('slider').oninput=e=>show(+e.target.value);
$('prev').onclick=()=>show(+$('slider').value-1);$('next').onclick=()=>show(+$('slider').value+1);
$('play').onclick=()=>{if(timer){clearInterval(timer);timer=null}else timer=setInterval($('next').onclick,650);$('play').textContent=timer?'Pause':'Play'};
document.onkeydown=e=>{if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();show(+$('slider').value+(e.key==='ArrowRight'?1:-1))}};episode()
</script>"""

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path)
    ap.add_argument('--batch-size',type=int)
    ap.add_argument('--no-open',action='store_true')
    args=ap.parse_args()
    runs=sorted(p.parent for p in Path.cwd().glob('v51fix_paired_*/windows.csv'))
    if not args.run and not runs: ap.error('Use --run PATH_TO_COMPLETED_V51_FOLDER')
    run=args.run or runs[-1]
    print('Reading',run.resolve(),flush=True)
    split=pd.read_csv(run/'split.csv',dtype=str,keep_default_na=False)
    val=split[split.role=='val']
    if val.empty or val.sha256.duplicated().any() or set(val.sha256)&set(split[split.role!='val'].sha256):
        raise ValueError('Invalid validation split')
    old=pd.read_csv(run/'windows.csv',dtype={'episode':str})
    cols=['episode','anchor','target','horizon','model']
    old=old.set_index(cols)
    if not old.index.is_unique: raise ValueError('Duplicate saved window')
    bs=args.batch_size or v.load(run/'args.json')['batch_size']
    if bs<1: ap.error('Positive batch size needed')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    state=torch.load(run/'models.pt',map_location='cpu',weights_only=True)
    nets=[]
    for k in ['v51a','v51b']:
        m=v.Outline()
        m.load_state_dict(state[k],strict=True)
        nets.append(m.to(device).eval())
    cal=np.load(run/'motion.npy',allow_pickle=False)
    out=run/('v51c_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    (out/'frames').mkdir(parents=True)
    print('Saving',out.resolve(),device,flush=True)
    data=[]; checked=set(); missing=0; drift=0.; bd=0.
    for eid,r in enumerate(val.itertuples(index=False),1):
        print('Validation',eid,'/',len(val),r.episode,flush=True)
        samples=v.prepare(r,cal)
        for i in range(0,len(samples),bs):
            items=samples[i:i+bs]
            x,u,y,ids,bev=v.batch(items,device)
            pa=(nets[0](x,u)[0]>=0).cpu().numpy()
            logits,z=nets[1](x,u,True)
            pb=(logits>=0).cpu().numpy()
            probs=z.sigmoid().cpu().numpy()
            for n,item in enumerate(items):
                ep,a,j,h=item[4]
                tree=cKDTree(item[5])
                scores=[]
                for label,p in zip(['v51a','v51b'],[pa[n],pb[n]]):
                    k=(ep,a,j,h,label)
                    if k in checked or k not in old.index: raise ValueError(f'Window mismatch {k}')
                    checked.add(k)
                    s=v.score(p,item[5],tree)
                    scores.append(float(s['f1_24']))
                    for metric in ['f1_24','f1_12']:
                        drift=max(drift,abs(s[metric]-old.at[k,metric]))
                if n not in ids:
                    missing+=1
                    continue
                t,valid=bev[ids.index(n)].cpu().numpy().astype(bool)
                p=probs[n]
                pred=(p>=.5)&valid
                truth=t&valid
                hit=int((pred&truth).sum()); npred=int(pred.sum()); nt=int(truth.sum())
                dice=(2*hit+1)/(npred+nt+1)
                saved=old.at[k,'bev_dice']
                if not np.isfinite(saved): raise ValueError('Missing reference Dice')
                bd=max(bd,abs(dice-saved))
                row=dict(id=eid,episode=ep,anchor=int(a),target=int(j),horizon=float(h),
                         a=scores[0],b=scores[1],delta_pp=100*(scores[1]-scores[0]),
                         prec=hit/max(npred,1),rec=hit/max(nt,1),dice=dice,
                         pred=npred,truth=nt,mean=float(p[valid].mean()),
                         png=f'frames/E{eid:02d}_a{a:05d}_t{j:05d}_h{h:g}.png')
                panel(x[n,6].cpu().numpy(),y[n].cpu().numpy(),pa[n],pb[n],p,t,valid,row).save(out/row['png'],compress_level=2)
                data.append(row)
    if checked!=set(old.index) or not data: raise ValueError('Saved window coverage mismatch or no BEV labels')
    df=pd.DataFrame(data)
    df.to_csv(out/'diagnostics.csv',index=False)
    summary=df.groupby(['id','horizon']).mean(numeric_only=True).groupby('horizon').mean()[['a','b','delta_pp','dice','prec','rec','pred','truth']]
    summary.to_csv(out/'summary.csv')
    msg=f'{len(data)} BEV comparisons | {missing} missing BEV targets | Max absolute F1 drift {drift:.8f} | Dice drift {bd:.8f}'
    if drift>1e-5 or bd>1e-5: msg='WARNING: scores differ from saved run. '+msg
    print(msg);print(summary.round(5).to_string())
    page=out/'index.html'
    page.write_text(HTML.replace('DATAHERE',json.dumps(data,allow_nan=False)).replace('CHECKHERE',json.dumps(msg)),encoding='utf-8')
    print('Open',page.resolve())
    if not args.no_open: webbrowser.open(page.resolve().as_uri())
if __name__=='__main__':main()
