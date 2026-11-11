import json,re,os,sys,csv,random
import numpy as np
from collections import defaultdict
os.chdir(os.path.expanduser('~/mnt/FYP'))
sys.path.insert(0,'benchmark_new_500_random')
C=["car","motorcycle","bus","truck","qingqi","rickshaw","donkey_cart","bicycle"]
src=open('benchmark_new_500_random/compute_metrics_500.py').read()
ns={}
exec(src.split('def compute_metrics')[0].replace('BENCH_DIR = r"C:\\Users\\mehdi\\Desktop\\FYP\\benchmark_new_500_random"','BENCH_DIR="benchmark_new_500_random"'),ns)
parse=ns['parse_llm_reply']; gt=ns['load_ground_truth']()
files=sorted(json.load(open('benchmark_new_500_random/gpt4o_replies.json')).keys())
G=np.array([[gt[f][c] for c in C] for f in files])
def preds(path,prompt):
    d=json.load(open(path)); return np.array([[parse(d[f][prompt])[c] for c in C] for f in files])
P={'GPT-4o zs':preds('benchmark_new_500_random/gpt4o_replies.json','zero_shot'),
   'Claude zs':preds('benchmark_new_500_random/claude_replies.json','zero_shot')}
q=json.load(open('qwen_lora_replies.json'))
P['Qwen v2']=np.array([[parse(q[f]['zero_shot'])[c] for c in C] for f in files])
def macro(idx,Pm):
    g=G[idx];p=Pm[idx]
    tp=np.minimum(g,p).sum(0);fp=np.maximum(0,p-g).sum(0);fn=np.maximum(0,g-p).sum(0)
    prec=np.divide(tp,tp+fp,out=np.zeros(8),where=(tp+fp)>0);rec=np.divide(tp,tp+fn,out=np.zeros(8),where=(tp+fn)>0)
    f1=np.divide(2*prec*rec,prec+rec,out=np.zeros(8),where=(prec+rec)>0)
    mae=np.abs(p-g).mean(0)
    return f1.mean(),mae.mean(),f1
n=len(files);full=np.arange(n)
print('n images',n)
for k,v in P.items():
    f,m,_=macro(full,v);print(f'{k:10s} macroF1={f:.3f} MAE={m:.3f}')
rng=np.random.default_rng(42);B=10000
boots=rng.integers(0,n,(B,n))
res={k:np.array([macro(i,v)[:2] for i in boots]) for k,v in P.items()}
def cmp(a,b):
    d=res[a][:,0]-res[b][:,0];dm=res[a][:,1]-res[b][:,1]
    lo,hi=np.percentile(d,[2.5,97.5]);mlo,mhi=np.percentile(dm,[2.5,97.5])
    print(f'\n{a} minus {b}:')
    print(f'  macro-F1 diff = {macro(full,P[a])[0]-macro(full,P[b])[0]:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  P(diff>0)={np.mean(d>0):.3f}')
    print(f'  macro-MAE diff = {macro(full,P[a])[1]-macro(full,P[b])[1]:+.3f}  95% CI [{mlo:+.3f}, {mhi:+.3f}]  P(diff<0, i.e. {a} better)={np.mean(dm<0):.3f}')
cmp('Qwen v2','GPT-4o zs');cmp('Qwen v2','Claude zs');cmp('GPT-4o zs','Claude zs')
for k in P:
    lo,hi=np.percentile(res[k][:,0],[2.5,97.5]);print(f'\n{k}: macro-F1 95% CI [{lo:.3f}, {hi:.3f}]')
# per-class on-image: wins on count error
ae={k:np.abs(v-G).sum(1) for k,v in P.items()}
print('\nper-image total abs count error: Qwen better',int((ae['Qwen v2']<ae['GPT-4o zs']).sum()),'worse',int((ae['Qwen v2']>ae['GPT-4o zs']).sum()),'tie',int((ae['Qwen v2']==ae['GPT-4o zs']).sum()),'vs GPT-4o')
# F1 without qingqi
qi=C.index('qingqi')
for k,v in P.items():
    f=macro(full,v)[2];print(f'{k:10s} macro-F1 over 7 non-qingqi classes: {np.delete(f,qi).mean():.3f}')
