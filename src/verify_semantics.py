# Independent check of semantic preservation of the obfuscation transforms (sqlparse lexer, not the models' normaliser),
# and detection rates restricted to verified attack samples.
import json,re,urllib.parse,numpy as np,pandas as pd,sqlparse,glob,os
from sqlparse import tokens as TT
O='/tmp/exp3/out'
def normalize(s):
    for _ in range(3):
        t=urllib.parse.unquote_plus(s, encoding='latin-1')
        if t==s: break
        s=t
    return s.lower()
def dec(s):
    for _ in range(5):
        t=urllib.parse.unquote_plus(s, encoding='latin-1')
        if t==s: break
        s=t
    return s
def lex(s):
    out=[]
    for st in sqlparse.parse(s):
        for tk in st.flatten():
            if tk.ttype in TT.Whitespace or tk.ttype in TT.Newline or tk.ttype in TT.Comment or tk.ttype in TT.Text.Whitespace: continue
            if tk.ttype is not None and (tk.ttype in TT.Comment.Single or tk.ttype in TT.Comment.Multiline): continue
            out.append(tk.value)
    return out
SQLKW=re.compile(r'\b(select|union|insert|update|delete|drop|sleep|benchmark|waitfor|having|order\s+by|and|or)\b',re.I)
def apply_values(req,f):
    meth,rest=req.split(' ',1) if ' ' in req else (req,'')
    if ' ' in rest: path,body=rest.split(' ',1)
    else: path,body=rest,None
    def pv(qs):
        o=[]
        for kv in qs.split('&'):
            if '=' in kv: k,v=kv.split('=',1); o.append(k+'='+f(urllib.parse.unquote_plus(v,encoding='latin-1')))
            else: o.append(kv)
        return '&'.join(o)
    if '?' in path: p,q=path.split('?',1); path=p+'?'+pv(q)
    if body is not None: body=pv(body)
    return meth+' '+path+('' if body is None else ' '+body)
T={'tab_whitespace':lambda s: s.replace(' ','%09'),'sql_comment':lambda s: s.replace(' ','/**/')}
out={}
for d in ('csic','params'):
    if d=='csic': df=pd.read_pickle('/tmp/exp/csic.pkl')[['raw','label']]; df['atype']=''
    else:
        x=pd.read_csv('/tmp/data/master_payload_full.csv'); df=pd.DataFrame({'raw':x.payload.astype(str),'label':(x.label=='anom').astype(int),'atype':x.attack_type})
    df['norm']=df.raw.map(normalize); conf=df.groupby('norm').label.nunique(); bad=set(conf[conf>1].index)
    dd=df[~df.norm.isin(bad)].drop_duplicates('norm').reset_index(drop=True); X=dd.raw.values; AT=dd.atype.values
    out[d]={}
    for s in (0,1,2):
        z=np.load(glob.glob(f'{O}/obf/{d}_ngtrf_{s}.npz')[0]); att=z['att']
        for k,f in T.items():
            ok=[]; changed=[]
            for i in att:
                o=X[i]; t=apply_values(o,f) if d=='csic' else f(o)
                a,b=dec(o),dec(t); changed.append(a!=b)
                v=lex(a)==lex(b)
                if k=='sql_comment': v=v and (AT[i]=='sqli' if d=='params' else bool(SQLKW.search(a)))
                ok.append(v)
            ok=np.array(ok); changed=np.array(changed)
            out[d].setdefault(k,{})[s]={'verified':ok.tolist(),'changed':changed.tolist()}
            print(d,s,k,'verified %.3f changed %.3f'%(ok.mean(),changed.mean()),flush=True)
# detection on verified subsets
res={}
for d in out:
    res[d]={}
    for f in glob.glob(f'{O}/obf/{d}_*_0.npz'):
        m=os.path.basename(f)[len(d)+1:-6]; res[d][m]={}
        for k in T:
            r=[]; fr=[]
            for s in (0,1,2):
                z=np.load(f'{O}/obf/{d}_{m}_{s}.npz'); ok=np.array(out[d][k][s]['verified'])
                r.append(z['att_'+k][ok].mean()); fr.append(ok.mean())
            res[d][m][k]={'det_verified':float(np.mean(r)),'det_all':float(np.mean([np.load(f'{O}/obf/{d}_{m}_{s}.npz')['att_'+k].mean() for s in (0,1,2)])),'frac_verified':float(np.mean(fr)),'n_verified':int(np.mean([np.sum(out[d][k][s]['verified']) for s in (0,1,2)]))}
        print(d,m,{k:(round(v['det_verified']*100,1),round(v['det_all']*100,1),round(v['frac_verified'],3)) for k,v in res[d][m].items()})
json.dump(res,open('/tmp/exp3/semverify.json','w'),indent=1)
# clean detection on the same verified samples
def pred(d,m,s):
    sc=np.load(f'{O}/score_{d}_{m}_{s}.npy')
    if m=='svm': return sc>0
    if m in('sig','libinj'): return sc.astype(bool)
    return sc>=0.5
for d in out:
    for m in res[d]:
        for k in T:
            cl=[]
            for s in (0,1,2):
                te=np.load(f'{O}/split_{d}_{s}.npz')['te']; pos={u:i for i,u in enumerate(te)}
                z=np.load(f'{O}/obf/{d}_{m}_{s}.npz'); ok=np.array(out[d][k][s]['verified'])
                p=pred(d,m,s); cl.append(np.mean([p[pos[i]] for i in z['att'][ok]]))
            res[d][m][k]['clean_verified']=float(np.mean(cl))
        print(d,m,{k:(round(100*v['det_verified'],1),round(100*v['clean_verified'],1)) for k,v in res[d][m].items()})
json.dump(res,open('/tmp/exp3/semverify.json','w'),indent=1)
