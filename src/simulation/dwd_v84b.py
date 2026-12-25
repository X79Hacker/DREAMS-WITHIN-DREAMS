"""Read-only raw episode inventory; no training or scoring. Standard library only."""
import argparse,csv,hashlib,json,tempfile
from pathlib import Path
from collections import Counter
from datetime import datetime

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def geometry(p):
    return sorted(p.glob('world_model/geometry/road_*.json'))
def rid(p): return p.stem.split('_s100_')[0]
def roots(p):
    return sorted({f.parent for f in p.rglob('data.csv') if (f.parent/'metadata.json').is_file()})
def audit(p):
    g=geometry(p); counts=Counter(); frames=set(); sample=p/'depth/image-samples.csv'
    if sample.is_file():
        with sample.open(encoding='utf-8-sig',newline='') as f:
            r=csv.DictReader(f)
            required={'region_label','image','world_x_m','world_y_m','world_z_m','range_m','mesh_id'}
            if not required.issubset(r.fieldnames or []): raise ValueError('Missing depth columns: '+str(required-set(r.fieldnames or [])))
            for row in r:
                counts[row['region_label']]+=1; frames.add(row['image'])
    missing=[x for x in ('metadata.json','data.csv','depth/image-samples.csv','depth/image-outlines.csv','image_frames.csv','world_model/index.json') if not (p/x).is_file()]
    return dict(episode=p.name,path=str(p.resolve()),telemetry_sha256=sha(p/'data.csv'),road=';'.join(sorted({rid(x) for x in g})),geometry_files=len(g),geometry_sha256=';'.join(sha(x) for x in g),depth_rows=sum(counts.values()),depth_frames=len(frames),regions=json.dumps(dict(counts)),obstacle_rows=sum(v for k,v in counts.items() if any(s in k.lower() for s in ('cone','barricade','tire','tyre','obstacle','box','barrel'))),missing_raw=';'.join(missing),fourier_present=(p/'visometra/fourier.csv').is_file())

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path('C:/BEV model1'));ap.add_argument('--project',type=Path,default=Path('.'));ap.add_argument('--reference-v78',type=Path);ap.add_argument('--known-root',type=Path,action='append');ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    if a.self_test:
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);(p/'metadata.json').write_text('{}');(p/'data.csv').write_text('x\n1\n');(p/'depth').mkdir();(p/'depth/image-samples.csv').write_text('region_label,image,world_x_m,world_y_m,world_z_m,range_m,mesh_id\ncone,a,0,0,0,1,m\n');r=audit(p);assert r['obstacle_rows']==1 and r['depth_frames']==1 and not r['fourier_present'];assert roots(p)==[p]
        print('Synthetic inventory self-test passed');return
    if not a.reference_v78: ap.error('--reference-v78 required')
    ref=a.reference_v78.resolve();proto=json.loads((ref/'protocol.json').read_text());
    if proto.get('status')!='complete' or proto.get('smoke'): raise ValueError('Require completed V78 reference')
    split=Path(proto['run'])/'split.csv'; history={}; known_ids=set(); known_geo=set(); known_data=set(); errors=[]
    paths=set()
    for s in set(a.project.rglob('split.csv'))|{split}:
        try:
            with s.open(encoding='utf-8-sig',newline='') as f:
                for r in csv.DictReader(f):
                    if r.get('path') and r.get('role'):
                        p=Path(r['path']);history.setdefault(p.name,set()).add(r['role']);paths.add(p)
        except Exception as e: errors.append(str(s)+': '+str(e))
    for k in a.known_root or [Path('C:/BEV model'),Path('C:/BEV model2')]:
        if not k.is_dir(): errors.append('Missing known root: '+str(k))
        else: paths.update(roots(k))
    for p in sorted(paths):
        if not p.is_dir(): errors.append('Unavailable historical path: '+str(p));continue
        for g in geometry(p): known_ids.add(rid(g));known_geo.add(sha(g))
        if (p/'data.csv').is_file(): known_data.add(sha(p/'data.csv'))
    rows=[];seen=set(); episodes=roots(a.root)
    if not episodes: raise ValueError('No episode roots found')
    for i,p in enumerate(episodes,1):
        r=audit(p);r['prior_roles']=';'.join(sorted(history.get(p.name,[])));r['known_overlap']=bool(r['prior_roles'] or r['telemetry_sha256'] in known_data or set(r['road'].split(';'))&known_ids or set(r['geometry_sha256'].split(';'))&known_geo);r['duplicate_telemetry']=r['telemetry_sha256'] in seen;seen.add(r['telemetry_sha256']);r['status']='blocked' if r['missing_raw'] or r['geometry_files']!=1 or r['known_overlap'] or r['duplicate_telemetry'] else ('review_candidate' if r['fourier_present'] else 'needs_visometra');rows.append(r);print(f'[{i}/{len(episodes)}] {p.name} {r["road"]} {r["status"]} obstacles={r["obstacle_rows"]}',flush=True)
    out=a.project/('v84b_inventory_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    with (out/'inventory.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=Counter((r['road'],r['status']) for r in rows)
    for k,n in sorted(summary.items()): print(*k,n)
    (out/'protocol.json').write_text(json.dumps(dict(reference=str(ref),split_sha256=sha(split),known_roads=sorted(known_ids),history_errors=errors,note='Inventory only; exact hashes and road IDs cannot certify geometric independence. Obstacle counts are name-based. No split assigned.'),indent=2))
    print('History warnings:',len(errors));print('Saved',out.resolve())
if __name__=='__main__': main()
