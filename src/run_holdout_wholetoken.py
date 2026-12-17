# Revised experiment: dedup after normalisation, equal neural budget (max 20 epochs, early stop patience 4 on val F1),
# all models x 3 seeds, scores saved for threshold analysis, benign-control obfuscation.
import re, sys, time, json, random, urllib.parse, argparse, zlib, os
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score
ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,default=0); ap.add_argument('--data',default='csic')
ap.add_argument('--model',required=True); ap.add_argument('--max_epochs',type=int,default=20); ap.add_argument('--patience',type=int,default=4)
ap.add_argument('--threads',type=int,default=1); ap.add_argument('--holdout',required=True); ap.add_argument('--tokonly',type=int,default=0)
args=ap.parse_args(); SEED=args.seed; torch.set_num_threads(args.threads)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
OUT='/tmp/exp3/out'; os.makedirs(OUT,exist_ok=True)

def normalize(s):
    for _ in range(3):
        t=urllib.parse.unquote_plus(s, encoding='latin-1')
        if t==s: break
        s=t
    return s.lower()

# ---------------- data ----------------
if args.data=='csic':
    df=pd.read_pickle('/tmp/exp/csic.pkl')[['raw','label']]
else:
    d=pd.read_csv('/tmp/data/master_payload_full.csv'); df=pd.DataFrame({'raw':d.payload.astype(str),'label':(d.label=='anom').astype(int),'atype':d.attack_type})
df['norm']=df.raw.map(normalize)
conf=df.groupby('norm').label.nunique(); bad=set(conf[conf>1].index)
df=df[~df.norm.isin(bad)].drop_duplicates('norm').reset_index(drop=True)
X=df.raw.values; Xn=df.norm.values; y=df.label.values
idx=np.arange(len(X))
tr,te=train_test_split(idx,test_size=0.2,stratify=y,random_state=SEED)
tr,va=train_test_split(tr,test_size=0.125,stratify=y[tr],random_state=SEED)
H=df.atype.values==args.holdout
tr=tr[~H[tr]]; va=va[~H[va]]
te=np.concatenate([te[y[te]==0], np.where(H)[0]])  # benign test + ALL held-out-type attacks
name0=args.model; OUT=OUT+'/holdout'; os.makedirs(OUT,exist_ok=True)

# ---------------- obfuscation ----------------
def enc_all(s): return ''.join(c if c.isalnum() else '%%%02X'%(ord(c)&255) for c in s)
def mk(seed):
    rng=random.Random(seed)
    def t_case(s): return ''.join(c.upper() if rng.random()<0.5 else c.lower() for c in s)
    return {'url_encode':enc_all,'double_encode':lambda s: enc_all(s).replace('%','%25'),'random_case':t_case,
            'sql_comment':lambda s: s.replace(' ','/**/'),'tab_whitespace':lambda s: s.replace(' ','%09'),
            'combined':lambda s: enc_all(t_case(s.replace(' ','/**/'))).replace('%','%25')}
def obf_sets(ids,norm):
    T=mk(2000+SEED); out={}
    for k,f in T.items():
        xs=[f(s) for s in X[ids]]; out[k]=[normalize(s) for s in xs] if norm else xs
    return out
att=te[y[te]==1]; ben=te[y[te]==0]

# ---------------- signature & libinjection ----------------
SIGS=[r"(\bor\b|\band\b)\s*['\"]?\w*['\"]?\s*=\s*['\"]?\w*", r"union(\s|/\*.*?\*/)+select", r"\b(select|insert|update|delete|drop)\b.+\b(from|into|table|set)\b",
      r"['\"]\s*(;|--|#)", r"--\s*$", r"<\s*script", r"javascript:", r"\bon\w+\s*=", r"<\s*(img|iframe|svg|body|object)\b", r"alert\s*\(",
      r"\.\./", r"\.\.\\", r"/etc/passwd", r"[;|`]\s*(ls|cat|id|whoami|wget|curl|rm)\b", r"\r|\n|%0d|%0a", r"set-cookie"]
SIGRE=[re.compile(p,re.I|re.S) for p in SIGS]
def sig1(s): return int(any(r.search(s) for r in SIGRE))
import libinjection as LI
def li1(s):
    # ModSecurity-style: check each decoded argument value and the whole string
    parts=[s]
    q=s.split(' ',2)
    rest=' '.join(q[1:]) if len(q)>1 else s
    for seg in re.split(r'[?& ]',rest):
        if '=' in seg: parts.append(seg.split('=',1)[1])
        elif seg: parts.append(seg)
    for p in parts:
        try:
            if LI.is_sql_injection(p)['is_sqli'] or LI.is_xss(p)['is_xss']: return 1
        except Exception: pass
    return 0

# ---------------- neural ----------------
MAXH=128
def encode(s):
    b=[(ord(c)&255)+2 for c in s]
    if len(b)>2*MAXH: b=b[:MAXH]+b[-MAXH:]
    return b
class CNN(nn.Module):
    def __init__(s,d=64):
        super().__init__(); s.e=nn.Embedding(258,d,padding_idx=0)
        s.c=nn.ModuleList([nn.Conv1d(d,128,k,padding=k//2) for k in (3,5,7)]); s.o=nn.Sequential(nn.Dropout(0.2),nn.Linear(384,1))
    def forward(s,x):
        h=s.e(x).transpose(1,2); m=(x>0).unsqueeze(1)
        return s.o(torch.cat([torch.relu(c(h)[...,:x.shape[1]]).masked_fill(~m,-1e4).max(-1).values for c in s.c],1)).squeeze(-1)
class LSTM(nn.Module):
    def __init__(s,d=64,h=96):
        super().__init__(); s.e=nn.Embedding(258,d,padding_idx=0); s.l=nn.LSTM(d,h,batch_first=True,bidirectional=True); s.o=nn.Linear(2*h,1)
    def forward(s,x):
        L=(x>0).sum(1).clamp(min=1).cpu()
        p=nn.utils.rnn.pack_padded_sequence(s.e(x),L,batch_first=True,enforce_sorted=False)
        o,_=s.l(p); o,_=nn.utils.rnn.pad_packed_sequence(o,batch_first=True,total_length=x.shape[1])
        m=(x>0).unsqueeze(-1); return s.o(o.masked_fill(~m,-1e4).max(1).values).squeeze(-1)
class TRF(nn.Module):
    def __init__(s,d=64,L=2,H=4,maxlen=2*MAXH+1):
        super().__init__(); s.e=nn.Embedding(258,d,padding_idx=0); s.p=nn.Embedding(maxlen,d)
        layer=nn.TransformerEncoderLayer(d,H,2*d,0.1,batch_first=True,norm_first=True); s.t=nn.TransformerEncoder(layer,L,enable_nested_tensor=False)
        s.n=nn.LayerNorm(d); s.o=nn.Linear(d,1)
    def forward(s,x):
        x=torch.cat([torch.ones(x.shape[0],1,dtype=x.dtype),x],1)
        h=s.e(x)+s.p(torch.arange(x.shape[1]).unsqueeze(0)); h=s.t(h,src_key_padding_mask=(x==0))
        return s.o(s.n(h[:,0])).squeeze(-1)
TOKRE=re.compile(r'[a-z0-9]+|[^a-z0-9]',re.S); NB=1<<15; MAXT=64; _c={}
def tok_ids(t):
    v=_c.get(t)
    if v is None:
        w='\x02'+t+'\x03'; g=set()
        if args.tokonly: g.add(zlib.crc32(('W'+t).encode('latin-1','replace'))%(NB-1)+1); v=sorted(g); _c[t]=v; return v
        for n in (1,2,3):
            for i in range(len(w)-n+1): g.add(zlib.crc32(w[i:i+n].encode('latin-1','replace'))%(NB-1)+1)
        if len(t)>1: g.add(zlib.crc32(('W'+t).encode('latin-1','replace'))%(NB-1)+1)
        v=sorted(g); _c[t]=v
    return v
def encode_tok(s):
    toks=TOKRE.findall(s)
    if len(toks)>2*MAXT: toks=toks[:MAXT]+toks[-MAXT:]
    return [tok_ids(t) for t in toks] or [[1]]
class NGTRF(nn.Module):
    def __init__(s,d=64,L=2,H=4,maxlen=2*MAXT+1):
        super().__init__(); s.bag=nn.EmbeddingBag(NB,d,mode='mean'); s.cls=nn.Parameter(torch.zeros(1,1,d)); s.p=nn.Embedding(maxlen,d)
        layer=nn.TransformerEncoderLayer(d,H,2*d,0.1,batch_first=True,norm_first=True); s.t=nn.TransformerEncoder(layer,L,enable_nested_tensor=False)
        s.n=nn.LayerNorm(d); s.o=nn.Linear(d,1)
    def forward(s,batch):
        flat,offs,lens=batch; B=len(lens); Lm=max(lens)
        e=s.bag(flat,offs); h=torch.zeros(B,Lm,e.shape[1]); mask=torch.ones(B,Lm,dtype=torch.bool); k=0
        for i,l in enumerate(lens): h[i,:l]=e[k:k+l]; mask[i,:l]=False; k+=l
        h=torch.cat([s.cls.expand(B,-1,-1),h],1); mask=torch.cat([torch.zeros(B,1,dtype=torch.bool),mask],1)
        h=h+s.p(torch.arange(h.shape[1]).unsqueeze(0)); h=s.t(h,src_key_padding_mask=mask)
        return s.o(s.n(h[:,0])).squeeze(-1)
def batches(enc,ys,bs,shuffle,tok):
    lens=np.array([len(e) for e in enc])
    order=np.argsort(lens+(np.random.rand(len(enc))*(4 if tok else 8) if shuffle else 0),kind='stable')
    chunks=[order[i:i+bs] for i in range(0,len(order),bs)]
    if shuffle: np.random.shuffle(chunks)
    for ii in chunks:
        if tok:
            flat=[]; offs=[]; L=[]
            for j in ii:
                L.append(len(enc[j]))
                for ids in enc[j]: offs.append(len(flat)); flat.extend(ids)
            x=(torch.tensor(flat),torch.tensor(offs),L)
        else:
            L=max(len(enc[j]) for j in ii); x=torch.zeros(len(ii),L,dtype=torch.long)
            for k,j in enumerate(ii): x[k,:len(enc[j])]=torch.tensor(enc[j])
        yield x, torch.tensor(ys[ii],dtype=torch.float), ii
def predict(m,enc,tok):
    m.eval(); res=np.empty(len(enc))
    with torch.no_grad():
        for x,_,ii in batches(enc,np.zeros(len(enc)),256,False,tok): res[ii]=torch.sigmoid(m(x)).numpy()
    return res
def f1(yt,p):
    tp=((p==1)&(yt==1)).sum(); fp=((p==1)&(yt==0)).sum(); fn=((p==0)&(yt==1)).sum()
    return 2*tp/max(2*tp+fp+fn,1)
def train_nn(kind,Xtr,ytr,Xva,yva):
    tok=kind=='ngtrf'; enc_f=encode_tok if tok else encode
    m={'cnn':CNN,'lstm':LSTM,'trf':TRF,'ngtrf':NGTRF}[kind](); lr=2e-3 if tok else 1e-3
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=1e-2)
    etr=[enc_f(s) for s in Xtr]; eva=[enc_f(s) for s in Xva]; lossf=nn.BCEWithLogitsLoss()
    steps=args.max_epochs*((len(etr)+63)//64); sched=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=steps)
    best=(-1,None,0); curve=[]; wait=0; start=0
    ck=f'{OUT}/ckpt_{args.data}_{name}_{SEED}_{args.holdout}.pt'
    if os.path.exists(ck):
        C=torch.load(ck,weights_only=False); m.load_state_dict(C['m']); opt.load_state_dict(C['opt']); sched.load_state_dict(C['sched'])
        best=(C['best_f'],C['best_sd'],C['best_ep']); curve=C['curve']; wait=C['wait']; start=C['ep']+1
        np.random.set_state(C['np']); torch.set_rng_state(C['torch']); random.setstate(C['py'])
        print('resumed at epoch',start,flush=True)
    for ep in range(start,args.max_epochs):
        if wait>=args.patience: break
        m.train(); t0=time.time()
        for x,yy,_ in batches(etr,ytr,64,True,tok):
            opt.zero_grad(); l=lossf(m(x),yy); l.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); sched.step()
        f=float(f1(yva,(predict(m,eva,tok)>0.5).astype(int))); curve.append(f)
        print(f'  {kind} ep{ep} valF1={f:.4f} {time.time()-t0:.0f}s',flush=True)
        if f>best[0]: best=(f,{k:v.clone() for k,v in m.state_dict().items()},ep); wait=0
        else: wait+=1
        torch.save({'m':m.state_dict(),'opt':opt.state_dict(),'sched':sched.state_dict(),'best_f':best[0],'best_sd':best[1],'best_ep':best[2],
                    'curve':curve,'wait':wait,'ep':ep,'np':np.random.get_state(),'torch':torch.get_rng_state(),'py':random.getstate()},ck+'.tmp')
        os.replace(ck+'.tmp',ck)
        if wait>=args.patience: break
    m.load_state_dict(best[1]); return m,curve,best[2],tok,enc_f

# ---------------- run one model ----------------
name=args.model+('_tokonly' if args.tokonly else ''); raw=False; kind=args.model
XX = X if raw else Xn
res={'seed':SEED,'data':args.data,'model':name,'n':{'total':len(X),'train':len(tr),'val':len(va),'test':len(te),'conflicting_removed':len(bad)}}
t0=time.time()
if kind=='sig':
    score=np.array([sig1(s) for s in Xn[te]],float); obf_att={k:float(np.mean([sig1(s) for s in v])) for k,v in obf_sets(att,True).items()}
    obf_ben={k:float(np.mean([sig1(s) for s in v])) for k,v in obf_sets(ben,True).items()}
elif kind=='libinj':
    score=np.array([li1(s) for s in Xn[te]],float); obf_att={k:float(np.mean([li1(s) for s in v])) for k,v in obf_sets(att,True).items()}
    obf_ben={k:float(np.mean([li1(s) for s in v])) for k,v in obf_sets(ben,True).items()}
elif kind in ('lr','svm','rf'):
    vec=TfidfVectorizer(analyzer='char',ngram_range=(1,3),min_df=2,max_features=50000,sublinear_tf=True); A=vec.fit_transform(Xn[tr])
    clf={'lr':LogisticRegression(C=10,max_iter=2000),'svm':LinearSVC(C=1.0),'rf':RandomForestClassifier(300,n_jobs=args.threads,random_state=SEED)}[kind].fit(A,y[tr])
    sc=lambda xs: clf.decision_function(vec.transform(xs)) if kind=='svm' else clf.predict_proba(vec.transform(xs))[:,1]
    thr=0.0 if kind=='svm' else 0.5
    score=sc(Xn[te]); res['thr']=thr
    obf_att={k:float((sc(v)>=thr).mean()) if kind!='svm' else float((sc(v)>thr).mean()) for k,v in obf_sets(att,True).items()}
    obf_ben={k:float((sc(v)>=thr).mean()) if kind!='svm' else float((sc(v)>thr).mean()) for k,v in obf_sets(ben,True).items()}
else:
    m,curve,bep,tok,enc_f=train_nn(kind,XX[tr],y[tr],XX[va],y[va]); res['curve']=curve; res['best_epoch']=bep; res['params']=sum(p.numel() for p in m.parameters())
    score=predict(m,[enc_f(s) for s in XX[te]],tok); res['thr']=0.5
    obf_att={k:float((predict(m,[enc_f(s) for s in v],tok)>0.5).mean()) for k,v in obf_sets(att,not raw).items()}
    obf_ben={k:float((predict(m,[enc_f(s) for s in v],tok)>0.5).mean()) for k,v in obf_sets(ben,not raw).items()}
thr=res.get('thr',0.5)
pred=(score>thr).astype(int) if kind=='svm' else (score>=thr).astype(int) if kind not in('sig','libinj') else score.astype(int)
yt=y[te]; tn,fp,fn,tp=[int(v) for v in confusion_matrix(yt,pred,labels=[0,1]).ravel()]
res['cm']={'tn':tn,'fp':fp,'fn':fn,'tp':tp}
res['acc']=(tp+tn)/len(yt); res['prec']=tp/max(tp+fp,1); res['rec']=tp/max(tp+fn,1); res['f1']=2*tp/max(2*tp+fp+fn,1); res['fpr']=fp/max(fp+tn,1)
if kind not in ('sig','libinj'): res['auc']=float(roc_auc_score(yt,score)); res['ap']=float(average_precision_score(yt,score))
res['obf_att']=obf_att; res['obf_ben']=obf_ben; res['time_s']=time.time()-t0
np.save(f'{OUT}/score_{args.data}_{name}_{SEED}_{args.holdout}.npy',score); np.save(f'{OUT}/yte_{args.data}_{SEED}_{args.holdout}.npy',yt)
json.dump(res,open(f'{OUT}/res_{args.data}_{name}_{SEED}_{args.holdout}.json','w'),indent=1)
print(name,SEED,args.data,{k:round(res[k],4) for k in ('acc','prec','rec','f1','fpr')},res.get('best_epoch'),f"{res['time_s']:.0f}s",flush=True)
