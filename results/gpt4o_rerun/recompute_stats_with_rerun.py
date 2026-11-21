import os, sys
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stats_first_run' if '--no-rerun' in sys.argv else 'stats_with_rerun')
os.makedirs(OUTDIR, exist_ok=True)
import os
import pandas as pd, numpy as np, re, json, math, sys
from collections import defaultdict
sys.path.insert(0,'.')
np.random.seed(0)
F="ALL_CORRECTLY_BENCHMARKED_DATA_REPLIES.csv"
d=pd.read_csv(F); d=d[d.is_annotated==True].copy()
d['sub']=d.phase.map(lambda p:'A' if 'Phase 0' in p else ('B' if 'Phase 1' in p else 'C'))
d['clu']=np.where(d['sub']=='C', d.scenario, d.filename)
C=['car','motorcycle','auto_rickshaw','bus','truck','qingqi','donkey_cart','bicycle']
pm={'auto_rickshaw':'rickshaw'}
def P(m,c): return f"{m}_zs_{pm.get(c,c)}"
for m in ['gpt4o','claude']:
    for c in C: d[f'{m}_ZS_{c}']=d[P(m,c)].fillna(0)
import json as _json
if '--no-rerun' not in sys.argv:
    _rr = _json.load(open('gpt4o_rerun_28/replies_rerun.json', encoding='utf-8'))
    _s = open('benchmark_new_500_random/compute_metrics_500.py', encoding='utf-8').read().split('def compute_metrics')[0]
    _s = re.sub(r'BENCH_DIR\s*=\s*r?".*"', 'BENCH_DIR=""', _s, count=1)
    _ns = {}; exec(_s, _ns); _parse = _ns['parse_llm_reply']
    for _f, _v in _rr.items():
        _ii = d.index[d.filename == _f]
        assert len(_ii) == 1, _f
        assert d.loc[_ii[0], [f'gpt4o_ZS_{c}' for c in C]].sum() == 0, 'only a failed (all-zero) row may be replaced'
        assert _v['reply'].strip() and not _v['reply'].startswith('ERROR')
        _pp = _parse(_v['reply'])
        for c in C:
            d.loc[_ii[0], f'gpt4o_ZS_{c}'] = _pp.get(pm.get(c, c), 0)
    print('[28 failed GPT-4o zero-shot rows replaced by the re-run answers]')
# parse FS/CoT from grand file using the authors' parser
exec(open('benchmark_traffic_roboflow/compute_metrics_425.py').read().split('def load_ground_truth')[0].split('BENCH_DIR')[0])
src=open('benchmark_traffic_roboflow/compute_metrics_425.py').read()
exec(src[src.index('VEHICLE_CLASSES ='):src.index('def load_ground_truth')])
exec(src[src.index('def parse_llm_reply'):src.index('def evaluate_model_mode')])
g=pd.read_csv("GRAND_OVERALL_BENCHMARK_REPLIES.csv")
g=g.drop_duplicates('filename')
for m,k in [('gpt4o','gpt4o'),('claude','claude')]:
    for mode,col in [('FS','few_shot'),('CoT','cot')]:
        parsed=g[f'{k}_raw_{col}'].fillna('').astype(str).str.replace(' | ','\n',regex=False).map(parse_llm_reply)
        for c in C: g[f'{m}_{mode}_{c}']=parsed.map(lambda x:x.get(c,0))
        g[f'{m}_{mode}_err']=g[f'{k}_raw_{col}'].fillna('').astype(str).str.contains('ERROR:')
keep=['filename']+[c for c in g.columns if re.search(r'_(FS|CoT)_',c)]
d=d.merge(g[keep],on='filename',how='left')
def stats(df,m,mode):
    gt=df[[f'gt_{c}' for c in C]].values; pr=df[[f'{m}_{mode}_{c}' for c in C]].values
    tp=np.minimum(gt,pr); fp=np.clip(pr-gt,0,None); fn=np.clip(gt-pr,0,None)
    TP,FP,FN=tp.sum(0),fp.sum(0),fn.sum(0)
    p=np.where(TP+FP>0,TP/np.maximum(TP+FP,1),0); r=np.where(TP+FN>0,TP/np.maximum(TP+FN,1),0)
    f=np.where(p+r>0,2*p*r/np.maximum(p+r,1e-9),0)
    mp,mr=TP.sum()/(TP.sum()+FP.sum()),TP.sum()/(TP.sum()+FN.sum())
    ae=np.abs(pr-gt)
    return dict(n=len(df),macroP=p.mean(),macroR=r.mean(),macroF1=f.mean(),microP=mp,microR=mr,microF1=2*mp*mr/(mp+mr),
        MAE=ae.mean(),bias=(pr-gt).sum(1).mean(),nMAE=ae.sum()/gt.sum(),perclass={c:dict(f1=f[i],mae=ae[:,i].mean(),nmae=ae[:,i].sum()/max(gt[:,i].sum(),1),recall=r[i],bias=(pr-gt)[:,i].mean()) for i,c in enumerate(C)})
def frame_err(df,m,mode): return np.abs(df[[f'{m}_{mode}_{c}' for c in C]].values-df[[f'gt_{c}' for c in C]].values).mean(1)
def cboot(df,fn,B=2000):
    cl=df.clu.values; u=np.unique(cl); idx={k:np.where(cl==k)[0] for k in u}; out=[]
    for _ in range(B):
        s=np.concatenate([idx[k] for k in np.random.choice(u,len(u))]); out.append(fn(df.iloc[s]))
    return np.percentile(out,[2.5,97.5])
def wilcoxon(x):
    x=x[x!=0]; n=len(x); r=pd.Series(np.abs(x)).rank().values; W=r[x>0].sum()
    mu=n*(n+1)/4; sd=math.sqrt(n*(n+1)*(2*n+1)/24); z=(W-mu)/sd
    return z, math.erfc(abs(z)/math.sqrt(2))
R={}
for name,df in [('A',d[d['sub']=='A']),('B',d[d['sub']=='B']),('C',d[d['sub']=='C']),('ALL',d),('BC',d[d['sub']!='A'])]:
    R[name]={}
    modes=['ZS'] if name in('A','ALL') else ['ZS','FS','CoT']
    for mode in modes:
        for m in ['gpt4o','claude']:
            s=stats(df,m,mode); s['MAE_CI']=list(cboot(df,lambda x:frame_err(x,m,mode).mean(),1000)); R[name][f'{m}_{mode}']=s
    diff=frame_err(df,'claude','ZS')-frame_err(df,'gpt4o','ZS')
    ci=cboot(df.assign(_d=diff),lambda x:x._d.mean(),1000)
    z,pv=wilcoxon(diff); te_g=np.abs(df[[f'gpt4o_ZS_{c}' for c in C]].values-df[[f'gt_{c}' for c in C]].values).sum(1); te_c=np.abs(df[[f'claude_ZS_{c}' for c in C]].values-df[[f'gt_{c}' for c in C]].values).sum(1)
    R[name]['ZS_diff']=dict(mean=diff.mean(),ci=list(ci),wilcoxon_z=z,p=pv,clusters=df.clu.nunique(),claude_wins=int((te_c<te_g).sum()),gpt_wins=int((te_g<te_c).sum()),ties=int((te_g==te_c).sum()))
# density analysis
d['dbin']=pd.cut(d.gt_total,[0,10,25,45,1000],labels=['1-10','11-25','26-45','46+'])
dens={}
for b,df in d.groupby('dbin',observed=True):
    dens[str(b)]={'n':len(df)}
    for m in ['gpt4o','claude']:
        s=stats(df,m,'ZS'); dens[str(b)][m]={'nMAE':s['nMAE'],'microR':s['microR'],'bias_per_frame':s['bias'],
          'recall_western':None,'recall_local':None}
        gt=df[[f'gt_{c}' for c in C]].values; pr=df[[f'{m}_ZS_{c}' for c in C]].values; tp=np.minimum(gt,pr).sum(0)
        W=[0,1,3,4,7]; L=[2,5,6]
        dens[str(b)][m]['recall_western']=tp[W].sum()/gt[:,W].sum(); dens[str(b)][m]['recall_local']=tp[L].sum()/max(gt[:,L].sum(),1)
R['density']=dens
# saddar CoT bias
sd=d[d.scenario.str.contains('Saddar',na=False)]
R['saddar']={f'{m}_{mode}':stats(sd,m,mode)['bias'] for m in ['gpt4o','claude'] for mode in ['ZS','FS','CoT']}; R['saddar']['n']=len(sd)
# CoT failures
bc=d[d['sub']!='A']
for m in ['gpt4o','claude']:
    for mode in ['FS','CoT']:
        R.setdefault('parsefail',{})[f'{m}_{mode}']=int((bc[[f'{m}_{mode}_{c}' for c in C]].sum(1)==0).sum())
R['n_BC']=len(bc); R['clusters']={k:int(v) for k,v in d.groupby('sub').clu.nunique().items()}
json.dump(R,open(os.path.join(OUTDIR,'R.json'),'w'),default=float,indent=1)
print("ok")

# valid-only recompute on B+C
errcols=[f'{m}_{mo}_err' for m in ['gpt4o','claude'] for mo in ['FS','CoT']]
bc=d[d['sub']!='A'].copy()
ok=~bc[errcols].fillna(True).any(axis=1)
ok&=~bc.gpt4o_zs_error.astype(str).str.contains('ERROR') if bc.gpt4o_zs_error.dtype==object else ok
V={}
for name,df in [('B',bc[ok&(bc['sub']=='B')]),('C',bc[ok&(bc['sub']=='C')]),('BC',bc[ok])]:
    V[name]={}
    for mode in ['ZS','FS','CoT']:
        for m in ['gpt4o','claude']:
            s=stats(df,m,mode); s['MAE_CI']=list(cboot(df,lambda x:frame_err(x,m,mode).mean(),1000)); V[name][f'{m}_{mode}']=s
    for m in ['gpt4o','claude']:
        for mode in ['FS','CoT']:
            dd=frame_err(df,m,mode)-frame_err(df,m,'ZS'); V[name][f'{m}_{mode}_vsZS']=dict(mean=dd.mean(),ci=list(cboot(df.assign(_d=dd),lambda x:x._d.mean(),1000)),p=wilcoxon(dd)[1])
V['excluded']=int((~ok).sum())
json.dump(V,open(os.path.join(OUTDIR,'V.json'),'w'),default=float,indent=1)
