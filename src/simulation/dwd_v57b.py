"""V57B: observation-only predictive-priority and hybrid codec pilot.
Uses V57A's unchanged frozen-model development evaluation. No training.
Priority is a heuristic, not learned future utility. Run with --self-test first.
"""
import struct
import time
import numpy as np
from scipy.ndimage import maximum_filter
import dwd_v57a as a

OLD_RECON = a.reconstruct
OLD_ENCODE = a.encode
OLD_DECODE = a.decode
NEW = {'priority_sparse': 7, 'hybrid_25': 8, 'hybrid_50': 9, 'hybrid_75': 10}
HY = struct.Struct('<BH')  # codec, length of sparse subpacket

def priority(current, past, age):
    # Prefer historically observed cells near the edge of current coverage,
    # with repeated evidence and spatially distributed sampling.
    d = a.distance(current)
    novelty = 1 - np.exp(-d / 3)
    proximity = np.exp(-d / 30)
    return (0.25 + novelty * (0.5 + proximity)) * (0.5 + past / 6) * (0.75 + 0.25 * age)

def sparse_packet(current, past, age, budget):
    ids = np.flatnonzero(past)
    k = min(len(ids), (budget-a.HEADER.size)//a.DT.itemsize)
    if k < 0: raise ValueError('Insufficient budget')
    if k < len(ids):
        # Stratified Morton bins prevent all points concentrating in one area.
        ids = ids[np.argsort(a.morton()[ids], kind='stable')]
        scores = priority(current,past,age).ravel()
        edges = np.linspace(0,len(ids),k+1,dtype=int)
        ids = np.array([ids[l+np.argmax(scores[ids[l:r]])] for l,r in zip(edges[:-1],edges[1:])],dtype=int)
    ids = np.sort(ids)
    rec = np.empty(len(ids),dtype=a.DT)
    rec['index']=ids; rec['hits']=past.ravel()[ids]
    rec['age']=np.rint(age.ravel()[ids]*255).astype('u1')
    # Standard sparse wire format, so existing decoder can read it.
    return a.make_header('sparse',int(np.count_nonzero(past)),len(ids))+rec.tobytes()

def encode_new(current,past,age,codec,budget):
    if codec=='priority_sparse': return sparse_packet(current,past,age,budget)
    fraction=int(codec.split('_')[1])/100
    available=budget-HY.size
    sb=max(9,min(available-13,int(available*fraction)))
    sp=sparse_packet(current,past,age,sb)
    ph,pa=OLD_DECODE(sp)
    residual=past.copy(); residual[ph>0]=0
    ra=np.where(residual>0,age,0)
    dp=OLD_ENCODE(residual,ra,'patch_dct',available-len(sp))
    packet=HY.pack(NEW[codec],len(sp))+sp+dp
    assert len(packet)<=budget
    return packet

def decode_new(packet,codec):
    if codec=='priority_sparse': return OLD_DECODE(packet)
    code,n=HY.unpack_from(packet)
    if code!=NEW[codec] or n<5 or HY.size+n>=len(packet): raise ValueError('Invalid hybrid packet')
    p,age=OLD_DECODE(packet[HY.size:HY.size+n]); q,b=OLD_DECODE(packet[HY.size+n:])
    # Exact sparse observations take precedence over spectral estimates.
    return np.where(p>0,p,q),np.where(p>0,age,b)

def reconstruct(x,codec,budget,prepared=None):
    if codec not in NEW: return OLD_RECON(x,codec,budget,prepared)
    c,p,age=a.separate(x)
    t=time.perf_counter(); packet=encode_new(c,p,age,codec,budget); enc=(time.perf_counter()-t)*1000
    t=time.perf_counter(); q,b=decode_new(packet,codec); result=a.join(c,q,b); dec=(time.perf_counter()-t)*1000
    assert len(packet)<=budget and np.array_equal(result[0],x[0]) and np.isfinite(result).all()
    s=q>0; truth=p>0; hit=int((s&truth).sum())
    return result,dict(archive_bytes=len(packet),encode_ms=enc,decode_ms=dec,past_cells=int(truth.sum()),decoded_cells=int(s.sum()),memory_dice=2*hit/max(1,s.sum()+truth.sum()) if s.any() or truth.any() else 1.,past_recall=hit/max(1,truth.sum()) if truth.any() else float(not s.any()),hit_mae=float(np.abs(q.astype('f')-p).mean()),age_mae=float(np.abs(b-age).mean()))

def self_test():
    rng=np.random.default_rng(57)
    for n in (0,1,100,1000,a.PIX):
        p=np.zeros((a.N,a.N),'u1'); ids=rng.choice(a.PIX,n,replace=False); p.ravel()[ids]=rng.integers(1,7,n)
        c=np.zeros_like(p,bool); c[30:90,60]=True; age=(rng.random(p.shape)*(p>0)).astype('f'); x=a.join(c,p,age)
        for codec in NEW:
            for budget in (256,512,1024,4096):
                y,s=reconstruct(x,codec,budget); assert s['archive_bytes']<=budget and np.array_equal(y[0],x[0])
    print('V57B codec tests passed')

def main():
    import sys
    if '--self-test' in sys.argv: self_test(); return
    self_test()
    a.CODECS.update(NEW); a.reconstruct=reconstruct
    # Reuse the proven V57A evaluator; output folder retains v57a prefix.
    if '--budgets' not in sys.argv: sys.argv.extend(['--budgets','256','512','1024'])
    print('V57B pilot: priority_sparse and hybrid_25/50/75; development only; output prefix v57a.')
    a.main()

if __name__=='__main__': main()
