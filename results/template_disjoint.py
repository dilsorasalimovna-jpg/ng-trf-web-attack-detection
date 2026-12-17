# Metrics on the template-disjoint part of each test split: test samples whose digit-masked template
# (digits -> 0 after normalisation) does not occur among training or validation samples.
import json,numpy as np,pandas as pd,re,urllib.parse,glob,os
O='/tmp/exp3/out'
def normalize(s):
    for _ in range(3):
        t=urllib.parse.unquote_plus(s, encoding='latin-1')
        if t==s: break
        s=t
    return s.lower()
def pred(d,m,s):
    sc=np.load(f'{O}/score_{d}_{m}_{s}.npy')
    if m=='svm': return (sc>0).astype(int)
    if m in('sig','libinj'): return sc.astype(int)
    return (sc>=0.5).astype(int)
out={}
for d in ('csic','params'):
    if d=='csic': df=pd.read_pickle('/tmp/exp/csic.pkl')[['raw','label']]
    else:
        x=pd.read_csv('/tmp/data/master_payload_full.csv'); df=pd.DataFrame({'raw':x.payload.astype(str),'label':(x.label=='anom').astype(int)})
    df['norm']=df.raw.map(normalize); conf=df.groupby('norm').label.nunique(); bad=set(conf[conf>1].index)
    dd=df[~df.norm.isin(bad)].drop_duplicates('norm').reset_index(drop=True)
    tmpl=dd.norm.str.replace(r'\d+','0',regex=True).values
    models=sorted({os.path.basename(f)[len('score_'+d)+1:-6] for f in glob.glob(f'{O}/score_{d}_*_0.npy')})
    out[d]={'n':[], 'n_att':[]}
    R={m:[] for m in models}
    for s in (0,1,2):
        sp=np.load(f'{O}/split_{d}_{s}.npz'); tr=np.concatenate([sp['tr'],sp['va']]); te=sp['te']
        assert (np.load(f'{O}/yte_{d}_{s}.npy')==dd.label.values[te]).all()
        T=set(tmpl[tr]); mask=np.array([t not in T for t in tmpl[te]]); y=dd.label.values[te][mask]
        out[d]['n'].append(int(mask.sum())); out[d]['n_att'].append(int(y.sum()))
        for m in models:
            p=pred(d,m,s)[mask]; tp=((p==1)&(y==1)).sum(); fp=((p==1)&(y==0)).sum(); fn=((p==0)&(y==1)).sum(); tn=((p==0)&(y==0)).sum()
            R[m].append([2*tp/(2*tp+fp+fn),tp/(tp+fn),fp/max(fp+tn,1)])
    for m in models:
        a=np.array(R[m]); out[d][m]={'f1':[float(a[:,0].mean()),float(a[:,0].std())],'rec':[float(a[:,1].mean()),float(a[:,1].std())],'fpr':[float(a[:,2].mean()),float(a[:,2].std())]}
        print(d,m,'F1 %.4f±%.4f R %.4f FPR %.4f'%(a[:,0].mean(),a[:,0].std(),a[:,1].mean(),a[:,2].mean()))
    print(d,out[d]['n'],out[d]['n_att'])
json.dump(out,open('/tmp/exp3/tdisj.json','w'),indent=1)
