# Re-score the CSIC obfuscation test with transforms applied to decoded parameter values only
# (the request line "METHOD PATH" and the separators are left unchanged). No retraining of neural models:
# the best-validation weights stored in the checkpoints are used. Classical models are refit deterministically.
import sys, json, os
data=sys.argv[1]; seed=sys.argv[2]; model=sys.argv[3]
if os.path.exists(f'/tmp/exp3/out/obf/{data}_{model}_{seed}.npz'): sys.exit(0)
sys.argv=['x','--data',data,'--seed',seed,'--model',model,'--threads','1']
src=open('/tmp/exp3/run3.py').read().split('# ---------------- run one model ----------------')[0]
exec(src)
from urllib.parse import unquote_plus
def apply_values(req,f):
    meth,rest=req.split(' ',1) if ' ' in req else (req,'')
    if ' ' in rest: path,body=rest.split(' ',1)
    else: path,body=rest,None
    def pv(qs): 
        out=[]
        for kv in qs.split('&'):
            if '=' in kv: k,v=kv.split('=',1); out.append(k+'='+f(unquote_plus(v,encoding='latin-1')))
            else: out.append(kv)
        return '&'.join(out)
    if '?' in path: p,q=path.split('?',1); path=p+'?'+pv(q)
    if body is not None: body=pv(body)
    return meth+' '+path+('' if body is None else ' '+body)
def obf_sets(ids,norm):
    T=mk(2000+SEED); out={}
    for k,f in T.items():
        xs=[apply_values(s,f) for s in X[ids]] if args.data=='csic' else [f(s) for s in X[ids]]; out[k]=[normalize(s) for s in xs] if norm else xs
    return out
name=model; raw=name.endswith('_raw'); kind=name.replace('_raw',''); XX=X if raw else Xn
rf=f'{OUT}/res_{args.data}_{name}_{SEED}.json'; res=json.load(open(rf))
if kind=='sig': sc=lambda v: np.array([sig1(s) for s in v],float); thr=0.5
elif kind=='libinj': sc=lambda v: np.array([li1(s) for s in v],float); thr=0.5
elif kind in('lr','svm','rf'):
    vec=TfidfVectorizer(analyzer='char',ngram_range=(1,3),min_df=2,max_features=50000,sublinear_tf=True); A=vec.fit_transform(Xn[tr])
    clf={'lr':LogisticRegression(C=10,max_iter=2000),'svm':LinearSVC(C=1.0),'rf':RandomForestClassifier(300,n_jobs=1,random_state=SEED)}[kind].fit(A,y[tr])
    sc=lambda xs: clf.decision_function(vec.transform(xs)) if kind=='svm' else clf.predict_proba(vec.transform(xs))[:,1]
    thr=0.0 if kind=='svm' else 0.5
    s0=sc(Xn[te]); assert np.allclose(s0,np.load(f'{OUT}/score_{args.data}_{name}_{SEED}.npy'),atol=1e-6), 'refit mismatch'
else:
    tok=kind=='ngtrf'; enc_f=encode_tok if tok else encode
    m={'cnn':CNN,'lstm':LSTM,'trf':TRF,'ngtrf':NGTRF}[kind](); C=torch.load(f'{OUT}/ckpt_{args.data}_{name}_{SEED}.pt',weights_only=False); m.load_state_dict(C['best_sd'])
    sc=lambda v: predict(m,[enc_f(s) for s in v],tok); thr=0.5
    s0=sc(XX[te]); assert np.allclose(s0,np.load(f'{OUT}/score_{args.data}_{name}_{SEED}.npy'),atol=1e-4), 'ckpt mismatch'
cmp=(lambda a: a>thr) if kind=='svm' else (lambda a: a>=thr)
OA=obf_sets(att,not raw); OB=obf_sets(ben,not raw); D={'att':att,'ben':ben}
for k in OA: D['att_'+k]=cmp(sc(OA[k])); D['ben_'+k]=cmp(sc(OB[k]))
np.savez_compressed(f'/tmp/exp3/out/obf/{args.data}_{name}_{SEED}.npz',**D)
print(args.data,name,SEED,{k:round(float(D['att_'+k].mean()),3) for k in OA},flush=True)
