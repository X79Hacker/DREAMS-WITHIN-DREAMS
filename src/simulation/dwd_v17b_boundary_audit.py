"""V17B. Read V17 external masks, no model, CUDA or original recordings needed."""
from pathlib import Path
import argparse
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import maximum_bipartite_matching

MODELS = ('v16','unwarped','v17')
TIMES = (.2,.5,1.0)


def score(pred, truth):
    p, t = np.argwhere(pred), np.argwhere(truth)
    n, m = len(p), len(t)
    hits = int(np.count_nonzero(pred & truth))
    result = dict(pred_cells=n,true_cells=m,fp=n-hits,fn=m-hits,
                  saved_iou=(hits+1)/(n+m-hits+1),
                  empty_pred=int(not n),empty_truth=int(not m))
    if n and m:
        a,b = cKDTree(p),cKDTree(t)
        dp,dt = b.query(p)[0],a.query(t)[0]
        result['chamfer_cells'] = .5*(dp.mean()+dt.mean())
        # Require one-to-one matches so a thick stripe cannot score as a thin line.
        graph = a.sparse_distance_matrix(b,2.,output_type='coo_matrix')
        distances = graph.data.copy()
        for r in (1,2):
            graph.data = (distances<=r).astype(np.int8)
            sparse = graph.tocsr()
            sparse.eliminate_zeros()
            pairs = maximum_bipartite_matching(sparse,perm_type='column')
            result[f'f1_{r}'] = 2*np.count_nonzero(pairs>=0)/(n+m)
    else:
        result.update(chamfer_cells=np.nan,f1_1=0.,f1_2=0.)
        dp,dt = np.full(n,np.inf),np.full(m,np.inf)
    result.update(extra_far=int((dp>2).sum()),miss_far=int((dt>2).sum()),
                  extra_near=int(((dp>0)&(dp<=2)).sum()),
                  miss_near=int(((dt>0)&(dt<=2)).sum()))
    if n+m:
        result.update(precision=hits/max(1,n),recall=hits/max(1,m),f1_0=2*hits/(n+m))
    else:
        for k in ('precision','recall','f1_0','f1_1','f1_2'):
            result[k]=np.nan
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',nargs='?',type=Path,default=Path('v17_external_20261214_232933_856180'))
    root=parser.parse_args().run
    files=sorted(root.glob('masks_*.npz'))
    if not files or not (root/'episodes.csv').is_file():
        parser.error('Expected episodes.csv and masks_*.npz in '+str(root.resolve()))
    prior=pd.read_csv(root/'episodes.csv')
    if prior.duplicated(['episode','horizon_s']).any():
        raise ValueError('Duplicate episode rows in episodes.csv')
    seen=set()
    records=[]
    for ix,path in enumerate(files,1):
        with np.load(path,allow_pickle=False) as data:
            name=str(data['episode'].item())
            if name in seen:
                raise ValueError('Duplicate episode '+name)
            seen.add(name)
            masks={k:data[k] for k in ('truth',*MODELS)}
        truth=masks['truth']
        if truth.ndim!=4 or truth.shape[1:]!=(3,45,80) or not len(truth):
            raise ValueError(f'Expected [windows,3,45,80] in {path}, got {truth.shape}')
        if any(v.shape!=truth.shape or v.dtype!=np.bool_ for v in masks.values()):
            raise ValueError('Expected matched Boolean masks in '+str(path))
        print(f'Analyzing {ix}/{len(files)} | {len(truth)} windows | {path.name}',flush=True)
        for k,h in enumerate(TIMES):
            ref=prior[(prior.episode==name)&(prior.horizon_s==h)]
            if len(ref)!=1 or int(ref.windows.iloc[0])!=len(truth):
                raise ValueError('Episode/window mismatch for '+name)
            for model in MODELS:
                group=[dict(episode=name,window=j+1,horizon_s=h,model=model,
                            **score(mask,gt)) for j,(mask,gt) in
                       enumerate(zip(masks[model][:,k],truth[:,k]))]
                if not np.isclose(np.mean([r['saved_iou'] for r in group]),
                                  ref[model+'_iou'].iloc[0],rtol=0,atol=1e-6):
                    raise ValueError('Could not reproduce saved IoU for '+name+' '+model)
                records.extend(group)
    if seen!=set(prior.episode) or len(prior)!=3*len(seen):
        raise ValueError('Missing episode masks or unexpected episode rows')
    windows=pd.DataFrame(records)
    keys=['episode','horizon_s','model']
    per=windows.drop(columns='window').groupby(keys).mean(numeric_only=True)
    per['area_ratio']=per.pred_cells/per.true_cells.replace(0,np.nan)
    per['far_fp_share']=per.extra_far/per.fp.replace(0,np.nan)
    per['far_fn_share']=per.miss_far/per.fn.replace(0,np.nan)
    per=per.reset_index()
    summary=per.groupby(['horizon_s','model']).mean(numeric_only=True).reset_index()
    out=root.parent/('v17b_audit_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    windows.to_csv(out/'windows.csv',index=False)
    per.to_csv(out/'episodes.csv',index=False)
    summary.to_csv(out/'summary.csv',index=False)
    print(f'Original IoUs reproduced for {len(seen)} episodes. Descriptive external audit.')
    cols=['horizon_s','model','saved_iou','precision','recall','f1_0','f1_1','f1_2','chamfer_cells']
    print(summary[cols].round(4).to_string(index=False))
    print('V17 error breakdown | counts per frame, averaged within episode first')
    cols=['horizon_s','area_ratio','extra_near','extra_far','miss_near','miss_far','far_fp_share','far_fn_share']
    print(summary.loc[summary.model=='v17',cols].round(4).to_string(index=False))
    print('Output',out.resolve())
    (out/'metrics.txt').write_text("""Each episode has equal weight. Within each episode, average over forecast windows.
Masks are the saved 80 x 45 outline cells. No resizing, thinning or threshold tuning.
saved_iou reproduces the earlier (intersection + 1)/(union + 1) score.
Precision and recall use exact overlap. F1 uses maximum one-to-one matching at
Euclidean radii 0, 1 and 2 cells. Both-empty frames are excluded from these
metrics. One-empty frames score zero. Empty fractions are in summary.csv.
chamfer_cells is the average of two directed mean nearest distances, in grid
cells, only when both masks contain points. This is not a physical distance.
area_ratio is total predicted cells / total truth cells within each episode.
A high ratio can reflect wide predictions or extra disconnected segments.
Near errors are unmatched exact cells with a nearest opposite cell within 2 cells.
Far errors exceed 2 cells or have no opposite mask. Counts use nearest distance,
not one-to-one matching. Shares omit episodes with zero corresponding errors.
Use these as descriptive diagnostics on the previously evaluated cohort.
Choose any training or threshold changes on development data.
""",encoding='utf-8')

if __name__=='__main__':
    main()
