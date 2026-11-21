"""
Scores the 28 re-run GPT-4o replies and shows the Subset B results in three versions:
  (1) as published       - the 28 failed calls counted as 0 vehicles
  (2) with the re-run    - the 28 photos use the new replies (same prompt, same parser)
  (3) without the 28     - 399 photos, every model restricted to the same photos
Same maths, same bootstrap (RandomState(0), 1000 resamples) and same Wilcoxon code as the dashboard's Evidence tab.
Writes: rerun_scored.csv  (per photo: truth, failed-call count, re-run count)
        rerun_results.json (the three versions, used by the dashboard)
Run:  python score_rerun.py
"""
import json, math, os, re
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FYP = os.path.dirname(HERE)
C8 = ['car', 'motorcycle', 'auto_rickshaw', 'bus', 'truck', 'qingqi', 'donkey_cart', 'bicycle']
RICK = {'auto_rickshaw': 'rickshaw'}
MODELS = ['qwen3', 'yolo26', 'qwen2', 'gpt4o', 'claude']
PAIRS = [('qwen3', 'gpt4o'), ('qwen3', 'claude'), ('qwen3', 'qwen2'), ('yolo26', 'gpt4o'), ('yolo26', 'claude'), ('qwen3', 'yolo26')]


def get_parser():
    src = open(os.path.join(FYP, 'benchmark_new_500_random', 'compute_metrics_500.py'), encoding='utf-8').read().split('def compute_metrics')[0]
    src = re.sub(r'BENCH_DIR\s*=\s*r?".*"', 'BENCH_DIR = ""', src, count=1)
    ns = {}
    exec(src, ns)
    return ns['parse_llm_reply']


def score(G, P):
    TP, FP, FN = np.minimum(G, P).sum(0), np.clip(P - G, 0, None).sum(0), np.clip(G - P, 0, None).sum(0)
    pr = np.divide(TP, TP + FP, out=np.zeros(8), where=(TP + FP) > 0)
    rc = np.divide(TP, TP + FN, out=np.zeros(8), where=(TP + FN) > 0)
    f1 = np.divide(2 * pr * rc, pr + rc, out=np.zeros(8), where=(pr + rc) > 0)
    mp, mr = TP.sum() / max(TP.sum() + FP.sum(), 1), TP.sum() / max(TP.sum() + FN.sum(), 1)
    return dict(photos=len(G), TP=int(TP.sum()), FP=int(FP.sum()), FN=int(FN.sum()), micro_precision=mp, micro_recall=mr,
                micro_f1=2 * mp * mr / (mp + mr), macro_f1=float(f1.mean()), macro_precision=float(pr.mean()), macro_recall=float(rc.mean()), nmae=float(np.abs(P - G).mean() / G.mean()), mae=float(np.abs(P - G).mean()),
                bias=float((P.sum(1) - G.sum(1)).mean()))


def wilcoxon_p(d):
    d = d[d != 0]
    r = pd.Series(np.abs(d)).rank().values
    W, N = r[d > 0].sum(), len(d)
    return math.erfc(abs((W - N * (N + 1) / 4) / math.sqrt(N * (N + 1) * (2 * N + 1) / 24)) / math.sqrt(2))


def paired(G, PA, PB, boots):
    ea, eb = np.abs(PA - G).mean(1), np.abs(PB - G).mean(1)
    d = ea - eb
    lo, hi = np.percentile([d[i].mean() for i in boots], [2.5, 97.5])
    ta, tb = np.abs(PA - G).sum(1), np.abs(PB - G).sum(1)
    return dict(diff=float(d.mean()), lo=float(lo), hi=float(hi), p=wilcoxon_p(d),
                wins_a=int((ta < tb).sum()), wins_b=int((tb < ta).sum()), ties=int((ta == tb).sum()))


def mae_ci(G, P, boots):
    e = np.abs(P - G).mean(1)
    return [float(x) for x in np.percentile([e[i].mean() for i in boots], [2.5, 97.5])]


def main():
    parse = get_parser()
    pi = pd.read_csv(os.path.join(FYP, 'dashboard', 'data', 'per_image.csv'))
    n = len(pi)
    G = pi[[f'gt_{c}' for c in C8]].values.astype(float)
    M = {m: pi[[f'{m}_{c}' for c in C8]].values.astype(float) for m in MODELS}
    new = json.load(open(os.path.join(HERE, 'replies_rerun.json'), encoding='utf-8'))
    idx = {f: i for i, f in enumerate(pi.filename)}
    assert all(f in idx for f in new) and len(new) == 28
    # the 28 stored rows must be all zero (that is what a failed call looks like)
    assert all(M['gpt4o'][idx[f]].sum() == 0 for f in new), 'stored GPT-4o counts for the 28 are not all zero'

    Mre = {k: v.copy() for k, v in M.items()}
    rows = []
    for f in sorted(new):
        p = parse(new[f]['reply'])
        pc = np.array([int(p.get(RICK.get(c, c), 0)) for c in C8], float)
        Mre['gpt4o'][idx[f]] = pc
        rows.append(dict(filename=f, true_total=int(G[idx[f]].sum()), published_total=0, rerun_total=int(pc.sum()),
                         **{f'true_{c}': int(G[idx[f]][j]) for j, c in enumerate(C8)},
                         **{f'rerun_{c}': int(pc[j]) for j, c in enumerate(C8)},
                         model_returned=new[f].get('model_returned'), time_utc=new[f].get('time_utc'),
                         reply=new[f]['reply'].replace('\n', ' | ')))
    pd.DataFrame(rows).to_csv(os.path.join(HERE, 'rerun_scored.csv'), index=False, encoding='utf-8')

    keep = np.array([f not in new for f in pi.filename])
    rs = np.random.RandomState(0)
    boots = [rs.randint(0, n, n) for _ in range(1000)]
    rs2 = np.random.RandomState(0)
    m_keep = int(keep.sum())
    boots_keep = [rs2.randint(0, m_keep, m_keep) for _ in range(1000)]

    versions = {'published': (M, G, boots), 'rerun': (Mre, G, boots)}
    versions['without28'] = ({k: v[keep] for k, v in M.items()}, G[keep], boots_keep)
    out = {}
    for name, (MM, GG, bb) in versions.items():
        res = {'models': {}, 'pairs': {}}
        for m in MODELS:
            s = score(GG, MM[m])
            s['mae_ci'] = mae_ci(GG, MM[m], bb)
            res['models'][m] = s
        for a, b in PAIRS:
            res['pairs'][f'{a}|{b}'] = paired(GG, MM[a], MM[b], bb)
        out[name] = res
    json.dump(out, open(os.path.join(HERE, 'rerun_results.json'), 'w'), indent=2)

    bonf = 0.05 / 6
    print('GPT-4o on Subset B')
    print('%-12s %6s %6s %6s %7s %7s %7s %7s %7s' % ('version', 'photos', 'MAE', 'macroF1', 'microP', 'microR', 'microF1', 'bias', 'TP/FP/FN'))
    for name in ('published', 'rerun', 'without28'):
        s = out[name]['models']['gpt4o']
        print('%-12s %6d %6.3f %7.3f %7.3f %7.3f %7.3f %7.2f %s  MAE CI %.3f-%.3f' % (
            name, s['photos'], s['mae'], s['macro_f1'], s['micro_precision'], s['micro_recall'], s['micro_f1'], s['bias'],
            f"{s['TP']}/{s['FP']}/{s['FN']}", *s['mae_ci']))
    print('\nPaired comparisons (MAE difference, 95%% CI, Wilcoxon p, wins A/B/ties)   Bonferroni bar = %.4f' % bonf)
    for a, b in PAIRS:
        for name in ('published', 'rerun', 'without28'):
            x = out[name]['pairs'][f'{a}|{b}']
            print('%-7s vs %-7s %-10s diff %+.3f [%+.3f, %+.3f]  p=%.4f  %3d/%3d/%3d  %s' % (
                a, b, name, x['diff'], x['lo'], x['hi'], x['p'], x['wins_a'], x['wins_b'], x['ties'],
                'below bar' if x['p'] < bonf else 'NOT below bar'))
        print()
    # check the published version still equals the paper
    pub = pd.read_csv(os.path.join(FYP, 'dashboard', 'data', 'summary.csv')).set_index('model_id')
    ok = all(abs(out['published']['models'][m]['mae'] - pub.loc[m, 'mae']) < 0.0006 for m in MODELS)
    print('published version reproduces summary.csv MAE for all 5 models:', ok)


if __name__ == '__main__':
    main()
