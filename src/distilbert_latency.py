# Size and single-core CPU inference time of DistilBERT-base (published architecture, random weights:
# timing does not depend on weight values). Sequence length 128, batch processing as for the other models.
import time,json,torch
from transformers import DistilBertConfig, DistilBertForSequenceClassification
torch.set_num_threads(1); torch.manual_seed(0)
m=DistilBertForSequenceClassification(DistilBertConfig(num_labels=1)).eval()
n=sum(p.numel() for p in m.parameters())
x=torch.randint(1000,30000,(256,128)); att=torch.ones_like(x)
with torch.no_grad():
    m(input_ids=x[:8],attention_mask=att[:8])
    t=time.time()
    for i in range(0,256,64): m(input_ids=x[i:i+64],attention_mask=att[i:i+64])
    ms=(time.time()-t)/256*1000
json.dump({'params':n,'ms':ms},open('/tmp/exp3/distilbert.json','w')); print(n,ms)
