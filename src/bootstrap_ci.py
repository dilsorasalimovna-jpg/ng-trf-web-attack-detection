# Paired cluster bootstrap of the F1 difference NG-TRF - baseline over the three seeds.
# The three test splits overlap, so resampling units are unique samples (dataset indices): a drawn sample
# contributes its predictions from every seed whose test split contains it. Seeds are kept separate in F1.
import json,numpy as np,glob,os
O='/tmp/exp3/out'; rng=np.random.default_rng(0); out={}; B=2000
def pred(d,m,s):
    sc=np.load(f'{O}/score_{d}_{m}_{s}.npy')
    if m=='svm': return (sc>0).astype(int)
    if m in('sig','libinj'): return sc.astype(int)
    return (sc>=0.5).astype(int)
def counts(y,p): return np.array([((p==1)&(y==1)).sum(),((p==1)&(y==0)).sum(),((p==0)&(y==1)).sum()])
for d in ('csic','params'):
    out[d]={}
    te={s:np.load(f'{O}/split_{d}_{s}.npz')['te'] for s in (0,1,2)}
    y={s:np.load(f'{O}/yte_{d}_{s}.npy') for s in (0,1,2)}
    uni=np.unique(np.concatenate(list(te.values()))); pos={u:i for i,u in enumerate(uni)}
    models=sorted({os.path.basename(f)[len('score_'+d)+1:-6] for f in glob.glob(f'{O}/score_{d}_*_0.npy')})
    W=rng.multinomial  # placeholder
    draws=[np.bincount(rng.integers(0,len(uni),len(uni)),minlength=len(uni)) for _ in range(B)]
    idx={s:np.array([pos[u] for u in te[s]]) for s in (0,1,2)}
    def f1w(m,w):
        f=[]
        for s in (0,1,2):
            p=pred(d,m,s); ww=w[idx[s]]; yy=y[s]
            tp=(ww*((p==1)&(yy==1))).sum(); fp=(ww*((p==1)&(yy==0))).sum(); fn=(ww*((p==0)&(yy==1))).sum()
            f.append(2*tp/(2*tp+fp+fn))
        return np.mean(f)
    ones=np.ones(len(uni))
    for m in models:
        if m=='ngtrf': continue
        diff0=f1w('ngtrf',ones)-f1w(m,ones)
        ds=np.array([f1w('ngtrf',w)-f1w(m,w) for w in draws])
        out[d][m]=[float(diff0),float(np.percentile(ds,2.5)),float(np.percentile(ds,97.5))]
        print(d,m,['%.4f'%x for x in out[d][m]],flush=True)
json.dump(out,open('/tmp/exp3/ci2.json','w'),indent=1)
