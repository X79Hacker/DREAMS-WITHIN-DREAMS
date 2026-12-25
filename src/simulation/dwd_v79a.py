"""Read-only candidate layout inventory. Does not score or train a model."""
import argparse, csv, hashlib, json
from pathlib import Path
from datetime import datetime
from collections import Counter

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def road(p):
    return p.stem.split('_s100_')[0]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('C:/BEV model2'))
    ap.add_argument('--project',type=Path,default=Path('.'))
    ap.add_argument('--reference-v78',type=Path,required=True)
    a=ap.parse_args(); ref=a.reference_v78.resolve(); proto=json.loads((ref/'protocol.json').read_text())
    if proto.get('status')!='complete' or proto.get('smoke'): raise RuntimeError('Require completed V78 reference')
    split=Path(proto['run'])/'split.csv'
    known=list(csv.DictReader(split.open(encoding='utf-8-sig',newline='')))
    history={}; known_roads=set(); known_hashes=set(); errors=[]
    for s in sorted(a.project.rglob('split.csv')):
        try:
            with s.open(encoding='utf-8-sig',newline='') as f:
                for r in csv.DictReader(f):
                    if r.get('path') and r.get('role'):
                        p=Path(r['path']); history.setdefault(p.name,set()).add(r['role'])
                        for g in p.glob('world_model/geometry/road_*.json'):
                            known_roads.add(road(g)); known_hashes.add(digest(g))
        except Exception as e: errors.append(str(s)+': '+str(e))
    for r in known:
        p=Path(r['path']); history.setdefault(p.name,set()).add(r['role'])
        for g in p.glob('world_model/geometry/road_*.json'):
            known_roads.add(road(g)); known_hashes.add(digest(g))
    rows=[]
    for p in sorted(a.root.glob('robot_dataset_*')):
        if not p.is_dir(): continue
        gs=sorted(p.glob('world_model/geometry/road_*.json')); ids=sorted({road(g) for g in gs})
        missing=[x for x in ('world_model/index.json','visometra/fourier.csv','metadata.json') if not (p/x).is_file()]
        roles=sorted(history.get(p.name,set())); overlap=bool(set(ids)&known_roads or any(digest(g) in known_hashes for g in gs))
        status='review_candidate' if len(ids)==1 and not missing and not roles and not overlap else 'review_blocked'
        rows.append(dict(episode=p.name,path=str(p.resolve()),road=';'.join(ids),geometry_files=len(gs),geometry_sha256=';'.join(digest(g) for g in gs),prior_roles=';'.join(roles),known_road_or_hash_overlap=overlap,missing=';'.join(missing),status=status))
    if not rows: raise RuntimeError('No episodes found')
    out=Path('v79a_inventory_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    with (out/'inventory.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=Counter((r['road'],r['status']) for r in rows)
    for (rid,status),n in sorted(summary.items()): print(rid,status,n)
    print('Known roads:',sorted(known_roads));print('History read errors:',len(errors))
    (out/'protocol.json').write_text(json.dumps(dict(reference=str(ref),split_sha256=digest(split),known_roads=sorted(known_roads),history_errors=errors,note='Inventory only. Road IDs and exact file hashes do not prove geometric independence; split history may be incomplete. No model scoring or fitting.'),indent=2))
    print('Saved',out.resolve())
if __name__=='__main__': main()
