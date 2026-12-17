import json,glob,os,re,numpy as np
R={}
for f in glob.glob('/tmp/exp3/out/holdout/res_params_*.json'):
    mo=re.match(r'res_params_(.+)_(\d)_(xss|path-traversal|cmdi)\.json',os.path.basename(f)); m,s,fam=mo.group(1),int(mo.group(2)),mo.group(3)
    r=json.load(open(f)); R.setdefault(m,{}).setdefault(fam,{})[s]=r
H={}
for m in R:
    H[m]={}
    for fam,S in R[m].items():
        rec=[S[s]['rec'] for s in S]; auc=[S[s].get('auc') for s in S]; fpr=[S[s]['fpr'] for s in S]
        H[m][fam]={'seeds':sorted(S),'rec':float(np.mean(rec)),'rec_sd':float(np.std(rec)),'auc':float(np.mean(auc)) if auc[0] is not None else None,'fpr':float(np.mean(fpr)),'n_att':S[min(S)]['cm']['tp']+S[min(S)]['cm']['fn']}
json.dump(H,open('/tmp/exp3/holdout.json','w'),indent=1)
for m in H: print(f'{m:7s}',{k:(v['seeds'],round(100*v['rec'],1),round(100*v['rec_sd'],1),v['auc'] and round(v['auc'],3),round(100*v['fpr'],2)) for k,v in H[m].items()})
