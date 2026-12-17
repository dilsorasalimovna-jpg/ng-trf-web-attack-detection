import re, sys, json, urllib.parse, collections
import pandas as pd
D='/tmp/data/csic/'
def parse(fn, label):
    txt=open(D+fn, encoding='latin-1').read().replace('\r\n','\n')
    blocks=re.split(r'\n(?=(?:GET|POST|PUT) http)', txt)
    out=[]
    for b in blocks:
        b=b.strip('\n')
        if not b: continue
        lines=b.split('\n')
        m=re.match(r'(GET|POST|PUT) (\S+) HTTP', lines[0])
        if not m: continue
        method,url=m.groups()
        url=re.sub(r'^http://localhost:8080','',url)
        body=''
        if '' in lines:
            i=lines.index('')
            body='\n'.join(lines[i+1:]).strip()
        out.append(dict(method=method,url=url,body=body,label=label,src=fn))
    return out
rows=parse('normalTrafficTraining.txt',0)+parse('normalTrafficTest.txt',0)+parse('anomalousTrafficTest.txt',1)
df=pd.DataFrame(rows)
df['raw']=df.method+' '+df.url+(' '+df.body).where(df.body!='', '')
print(df.groupby('src').size()); print(df.label.value_counts())
print('unique raw', df.raw.nunique(), 'by label', df.drop_duplicates('raw').label.value_counts().to_dict())
conf=df.groupby('raw').label.nunique(); print('conflicting', (conf>1).sum())
df.to_pickle('/tmp/exp/csic.pkl')
print(df.raw.str.len().describe())
print(df[df.label==1].raw.sample(5,random_state=1).tolist())
