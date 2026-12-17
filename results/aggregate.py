import json,glob,numpy as np,os
from scipy.stats import binomtest
O='/tmp/exp3/out'; R={}
for f in glob.glob(f'{O}/res_*.json'):
    r=json.load(open(f)); R.setdefault(r['data'],{}).setdefault(r['model'],{})[r['seed']]=r
def thr_pred(data,m,s):
    sc=np.load(f'{O}/score_{data}_{m}_{s}.npy')
    if m=='svm': return (sc>0).astype(int),sc
    return (sc>=0.5).astype(int) if m not in('sig','libinj') else sc.astype(int), sc
A={}
for data,M in R.items():
    A[data]={}
    for m,S in M.items():
        a={'seeds':sorted(S)}
        for k in ('acc','prec','rec','f1','fpr','auc','ap'):
            v=[S[s][k] for s in S if k in S[s]]
            if v: a[k]=[float(np.mean(v)),float(np.std(v))]
        a['obf_att']={k:float(np.mean([S[s]['obf_att'][k] for s in S])) for k in S[next(iter(S))]['obf_att']}
        a['obf_ben']={k:float(np.mean([S[s]['obf_ben'][k] for s in S])) for k in S[next(iter(S))]['obf_ben']}
        a['best_epoch']=[S[s].get('best_epoch') for s in sorted(S)]; a['params']=S[next(iter(S))].get('params')
        a['cm']={s:S[s]['cm'] for s in S}
        # recall at SVM fpr
        rr=[]
        for s in S:
            if m in('sig','libinj') or 'svm' not in M or s not in M['svm']: continue
            yt=np.load(f'{O}/yte_{data}_{s}.npy'); _,sc=thr_pred(data,m,s); fpr_t=M['svm'][s]['fpr']
            neg=np.sort(sc[yt==0])[::-1]; k=int(np.floor(fpr_t*len(neg)))
            t=neg[k] if k<len(neg) else -np.inf
            rr.append(float((sc[yt==1]>t).mean()))
        if rr: a['rec_at_svmfpr']=[float(np.mean(rr)),float(np.std(rr))]
        A[data][m]=a
    # McNemar vs ngtrf
    pv=[]; 
    for m in M:
        if m=='ngtrf' or 'ngtrf' not in M: continue
        for s in M[m]:
            if s not in M['ngtrf']: continue
            yt=np.load(f'{O}/yte_{data}_{s}.npy'); a_,_=thr_pred(data,'ngtrf',s); b_,_=thr_pred(data,m,s)
            ca=a_==yt; cb=b_==yt; b=int((ca&~cb).sum()); c=int((~ca&cb).sum())
            p=binomtest(b,b+c,0.5).pvalue if b+c>0 else 1.0
            pv.append([m,s,b,c,float(p)])
    # Holm over all comparisons in this dataset
    order=sorted(range(len(pv)),key=lambda i:pv[i][4]); n=len(pv); adj=[0]*n; run=0
    for rank,i in enumerate(order):
        run=max(run,min(1,(n-rank)*pv[i][4])); adj[i]=run
    for i in range(n): pv[i].append(float(adj[i]))
    A[data]['_mcnemar']=pv
json.dump(A,open('/tmp/exp3/agg3.json','w'),indent=1)
for data in A:
    print('==',data)
    for m,a in A[data].items():
        if m.startswith('_'): continue
        print(f"{m:10s} s={a['seeds']} acc={a['acc'][0]:.4f} P={a['prec'][0]:.4f} R={a['rec'][0]:.4f} F1={a['f1'][0]:.4f}±{a['f1'][1]:.4f} FPR={a['fpr'][0]:.4f} AP={a.get('ap',[0])[0]:.4f} R@svm={a.get('rec_at_svmfpr',[0])[0]:.4f} ep={a['best_epoch']}")
    for row in A[data]['_mcnemar']: print('  mc',row)
