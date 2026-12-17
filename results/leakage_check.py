import re,urllib.parse,numpy as np,pandas as pd,json
from sklearn.model_selection import train_test_split
def normalize(s):
    for _ in range(3):
        t=urllib.parse.unquote_plus(s, encoding='latin-1')
        if t==s: break
        s=t
    return s.lower()
out={}
for data in ('csic','params'):
    if data=='csic': df=pd.read_pickle('/tmp/exp/csic.pkl')[['raw','label']]
    else:
        d=pd.read_csv('/tmp/data/master_payload_full.csv'); df=pd.DataFrame({'raw':d.payload.astype(str),'label':(d.label=='anom').astype(int),'atype':d.attack_type})
    n0=len(df); nraw=df.raw.nunique()
    df['norm']=df.raw.map(normalize)
    conf=df.groupby('norm').label.nunique(); bad=set(conf[conf>1].index)
    nconf_rows=df.norm.isin(bad).sum()
    dd=df[~df.norm.isin(bad)].drop_duplicates('norm').reset_index(drop=True)
    # near-duplicate template: mask digits and alphabetic runs of values? mask digits only + collapse
    tmpl=dd.norm.str.replace(r'\d+','0',regex=True)
    r={'rows':n0,'unique_raw':int(nraw),'unique_norm':int(df.norm.nunique()),'conflicting_norm_strings':len(bad),'conflicting_rows':int(nconf_rows),'final':len(dd),'final_by_label':dd.label.value_counts().to_dict()}
    ov=[]; ovatt=[]
    for s in (0,1,2):
        idx=np.arange(len(dd)); y=dd.label.values
        tr,te=train_test_split(idx,test_size=0.2,stratify=y,random_state=s)
        tset=set(tmpl[tr]); m=tmpl[te].isin(tset).values
        ov.append(float(m.mean())); ovatt.append(float(m[y[te]==1].mean()))
        r.setdefault('exact_overlap',[]).append(int(dd.norm[te].isin(set(dd.norm[tr])).sum()))
    r['digit_template_overlap_test']=ov; r['digit_template_overlap_test_attacks']=ovatt
    out[data]=r
json.dump(out,open('/tmp/exp3/leak.json','w'),indent=1,default=int); print(json.dumps(out,indent=1,default=int))
