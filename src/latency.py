# Per-request inference time incl. preprocessing, 1 CPU thread, CSIC test split seed 0. Timing does not depend on weight values.
import sys,time,json; sys.argv=['x','--data','csic','--seed','0','--model','none']
src=open('/tmp/exp3/run3.py').read().split('# ---------------- run one model ----------------')[0]
exec(src)
torch.set_num_threads(1)
Xte=X[te]; out={}
def tm(f):
    t=time.time(); f(); return (time.time()-t)/len(te)*1000
out['sig']=tm(lambda: [sig1(normalize(s)) for s in Xte]); out['libinj']=tm(lambda: [li1(normalize(s)) for s in Xte])
vec=TfidfVectorizer(analyzer='char',ngram_range=(1,3),min_df=2,max_features=50000,sublinear_tf=True); A=vec.fit_transform(Xn[tr])
for nm,clf in (('lr',LogisticRegression(C=10,max_iter=2000)),('svm',LinearSVC(C=1.0)),('rf',RandomForestClassifier(300,n_jobs=1,random_state=0))):
    clf.fit(A,y[tr]); out[nm]=tm(lambda: clf.predict(vec.transform([normalize(s) for s in Xte])))
for nm,K in (('cnn',CNN),('lstm',LSTM),('trf',TRF)):
    m=K(); out[nm]=tm(lambda: predict(m,[encode(normalize(s)) for s in Xte],False))
m=NGTRF(); out['ngtrf']=tm(lambda: predict(m,[encode_tok(normalize(s)) for s in Xte],True))
print(json.dumps({k:round(v,3) for k,v in out.items()})); json.dump(out,open('/tmp/exp3/latency3.json','w'))
