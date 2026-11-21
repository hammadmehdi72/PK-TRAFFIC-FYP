"""All models on Subset B: Qwen v3, YOLO26 (fine-tuned detector), Qwen v2, GPT-4o, Claude. Score the fine-tuned Qwen2-VL+LoRA on paper Subset B (427 held-out images) with the paper's protocol
(same TP/FP/FN counting metrics, per-frame MAE, image-level bootstrap, Wilcoxon) and compare with GPT-4o / Claude zero-shot."""
import os, json, math, sys
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
np.random.seed(0)
C=['car','motorcycle','auto_rickshaw','bus','truck','qingqi','donkey_cart','bicycle']
SRC='benchmark_new_500_random/compute_metrics_500.py'
import re
ns={}; _s=open(SRC,encoding='utf-8').read().split('def compute_metrics')[0]; _s=re.sub(r'BENCH_DIR\s*=\s*r?".*"','BENCH_DIR="benchmark_new_500_random"',_s,count=1); exec(_s,ns)
parse=ns['parse_llm_reply']
d=pd.read_csv('ALL_CORRECTLY_BENCHMARKED_DATA_REPLIES.csv'); d=d[d.is_annotated==True]
b=d[d.phase.str.contains('Phase 1')].copy().reset_index(drop=True)
q=json.load(open('qwen_lora_replies.json'))
q3=json.load(open('qwen_v3_replies.json'))
assert all(f in q3 for f in b.filename), 'v3 replies missing images'
yc=pd.read_csv('yolo26_subsetB_counts.csv').set_index('filename')
assert all(f in yc.index for f in b.filename), 'yolo counts missing images'
pm={'auto_rickshaw':'rickshaw'}
for c in C:
    k=pm.get(c,c)
    b[f'gpt4o_{c}']=b[f'gpt4o_zs_{k}'].fillna(0); b[f'claude_{c}']=b[f'claude_zs_{k}'].fillna(0)
    b[f'qwen2_{c}']=[parse(q[f]['zero_shot']).get(pm.get(c,c),0) for f in b.filename]
    b[f'qwen3_{c}']=[parse(q3[f]['zero_shot']).get(pm.get(c,c),0) for f in b.filename]
    b[f'yolo26_{c}']=[int(yc.loc[f,pm.get(c,c)]) for f in b.filename]
USE_RERUN = '--no-rerun' not in sys.argv
if USE_RERUN:
    rr = json.load(open('gpt4o_rerun_28/replies_rerun.json', encoding='utf-8'))
    for f, v in rr.items():
        ii = b.index[b.filename == f]
        assert len(ii) == 1, f
        assert b.loc[ii[0], [f'gpt4o_{c}' for c in C]].sum() == 0, 'only a failed (all-zero) GPT-4o row may be replaced'
        assert v['reply'].strip() and not v['reply'].startswith('ERROR')
        pp = parse(v['reply'])
        for c in C:
            b.loc[ii[0], f'gpt4o_{c}'] = pp.get(pm.get(c, c), 0)
    print(f'[GPT-4o: {len(rr)} failed first-run calls replaced by the re-run answers]')
else:
    print('[ORIGINAL first-run numbers: the 28 failed GPT-4o calls are counted as 0 vehicles]')
G=b[[f'gt_{c}' for c in C]].values.astype(float)
M={m:b[[f'{m}_{c}' for c in C]].values.astype(float) for m in ['qwen3','yolo26','qwen2','gpt4o','claude']}
def stats(idx,Pm):
    g=G[idx];p=Pm[idx];tp=np.minimum(g,p);fp=np.clip(p-g,0,None);fn=np.clip(g-p,0,None)
    TP,FP,FN=tp.sum(0),fp.sum(0),fn.sum(0)
    pr=np.where(TP+FP>0,TP/np.maximum(TP+FP,1),0);rc=np.where(TP+FN>0,TP/np.maximum(TP+FN,1),0)
    f1=np.where(pr+rc>0,2*pr*rc/np.maximum(pr+rc,1e-9),0)
    mp,mr=TP.sum()/(TP.sum()+FP.sum()),TP.sum()/(TP.sum()+FN.sum())
    ae=np.abs(p-g)
    return dict(macroP=pr.mean(),macroR=rc.mean(),macroF1=f1.mean(),microP=mp,microR=mr,microF1=2*mp*mr/(mp+mr),MAE=ae.mean(),bias=(p-g).sum(1).mean(),nMAE=ae.sum()/g.sum(),f1=f1)
n=len(b);full=np.arange(n)
print(f'Subset B images: {n}  (vehicles: {int(G.sum())})')
S={m:stats(full,M[m]) for m in M}
print(f"\n{'model':8s} macroP macroR macroF1 | microP microR microF1 |  MAE  bias/img  nMAE")
for m,s in S.items():
    print(f"{m:8s} {s['macroP']:.3f}  {s['macroR']:.3f}  {s['macroF1']:.3f}   | {s['microP']:.3f}  {s['microR']:.3f}  {s['microF1']:.3f}   | {s['MAE']:.3f}  {s['bias']:+.2f}   {s['nMAE']:.3f}")
print('\nper-class F1:      '+' '.join(f'{c[:7]:>8s}' for c in C))
for m,s in S.items(): print(f'{m:8s}           '+' '.join(f'{x:8.3f}' for x in s['f1']))
B=1000;boots=[np.random.randint(0,n,n) for _ in range(B)]
fe={m:np.abs(M[m]-G).mean(1) for m in M}
def ci(x): return np.percentile(x,[2.5,97.5])
print('\nMAE 95% CI (bootstrap, 1000):')
for m in M:
    print(f"  {m:7s} {S[m]['MAE']:.3f}  [{ci([fe[m][i].mean() for i in boots])[0]:.3f}, {ci([fe[m][i].mean() for i in boots])[1]:.3f}]")
def wilcoxon(x):
    x=x[x!=0]; r=pd.Series(np.abs(x)).rank().values; W=r[x>0].sum(); N=len(x)
    mu=N*(N+1)/4; sd=math.sqrt(N*(N+1)*(2*N+1)/24); z=(W-mu)/sd; return z,math.erfc(abs(z)/math.sqrt(2))
def paired(a,bm):
    dd=fe[a]-fe[bm]; lo,hi=ci([dd[i].mean() for i in boots]); z,p=wilcoxon(dd)
    ta=np.abs(M[a]-G).sum(1);tb=np.abs(M[bm]-G).sum(1)
    fd=np.array([stats(i,M[a])['macroF1']-stats(i,M[bm])['macroF1'] for i in boots]); flo,fhi=ci(fd)
    print(f"\n{a} vs {bm}:  MAE diff {dd.mean():+.3f} 95% CI [{lo:+.3f}, {hi:+.3f}]  Wilcoxon p={p:.4f}  wins {a} {int((ta<tb).sum())} / {bm} {int((tb<ta).sum())} / ties {int((ta==tb).sum())}")
    print(f"   macro-F1 diff {S[a]['macroF1']-S[bm]['macroF1']:+.3f} 95% CI [{flo:+.3f}, {fhi:+.3f}]  P(diff>0)={np.mean(fd>0):.3f}")
paired('qwen3','gpt4o');paired('qwen3','claude');paired('qwen3','qwen2');paired('yolo26','gpt4o');paired('yolo26','claude');paired('qwen3','yolo26')

print('\n=== micro-averaged comparisons (paper reports micro recall / undercounting) ===')
def micro(idx,Pm):
    s=stats(idx,Pm);return s['microF1'],s['microR'],s['microP'],s['bias']
for a,bm in [('qwen3','gpt4o'),('qwen3','claude'),('yolo26','gpt4o'),('yolo26','claude'),('qwen3','yolo26')]:
    for j,name in enumerate(['microF1','microR','microP','bias/img']):
        dv=np.array([micro(i,M[a])[j]-micro(i,M[bm])[j] for i in boots]); lo,hi=ci(dv)
        print(f"{a} - {bm}  {name:9s} diff {micro(full,M[a])[j]-micro(full,M[bm])[j]:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
