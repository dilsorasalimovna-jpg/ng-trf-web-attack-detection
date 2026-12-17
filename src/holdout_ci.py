# Holdout family test: mean recall over seeds with 95% bootstrap CI (resampling the family's attack samples,
# which are the same in every seed), plus mean AUC and FPR.
import json,glob,os,re,numpy as np
from sklearn.metrics import roc_auc_score
O='/tmp/exp3/out/holdout'; rng=np.random.default_rng(0); out={}
for f in sorted(glob.glob(f'{O}/res_params_*_0_*.json')):
    mo=re.match(r'res_params_(.+)_0_(xss|path-traversal|cmdi)\.json',os.path.basename(f)); m,h=mo.group(1),mo.group(2)
    P=[];A=[];F=[]
    for s in (0,1,2):
        r=json.load(open(f'{O}/res_params_{m}_{s}_{h}.json')); sc=np.load(f'{O}/score_params_{m}_{s}_{h}.npy'); y=np.load(f'{O}/yte_params_{s}_{h}.npy')
        thr=r.get('thr',0.5); p=(sc>thr) if m=='svm' else (sc>=thr) if m not in('sig','libinj') else sc.astype(bool)
        P.append(p[y==1].astype(float)); A.append(r.get('auc')); F.append(r['fpr'])
    n=len(P[0]); assert all(len(x)==n for x in P)
    Pm=np.mean(P,0); bs=[Pm[rng.integers(0,n,n)].mean() for _ in range(2000)]
    out.setdefault(m,{})[h]={'n':n,'rec':float(Pm.mean()),'lo':float(np.percentile(bs,2.5)),'hi':float(np.percentile(bs,97.5)),'rec_seeds':[float(x.mean()) for x in P],'auc':None if A[0] is None else float(np.mean(A)),'fpr':float(np.mean(F))}
for m in out: print(m,{h:(v['n'],round(100*v['rec'],1),round(100*v['lo'],1),round(100*v['hi'],1)) for h,v in out[m].items()})
json.dump(out,open('/tmp/exp3/ho_ci.json','w'),indent=1)
