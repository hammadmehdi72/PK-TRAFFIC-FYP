"""Builds protocol_with_rerun.py from the ORIGINAL all_models_subsetB_protocol.py with exactly three small changes:
  1. paths work from this folder on Windows (the original used a Linux path)
  2. the BENCH_DIR replace is done with a regex
  3. an optional block that replaces the 28 failed GPT-4o rows with the re-run answers (same parser).
     Run with  --no-rerun  to reproduce the ORIGINAL numbers; without it the re-run numbers are used.
Everything else (bootstrap seed, Wilcoxon, metrics, prints) is untouched."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
FYP = os.path.dirname(HERE)
src = open(os.path.join(FYP, "all_models_subsetB_protocol.py"), encoding="utf-8").read()

a = "os.chdir(os.path.expanduser('~/mnt/FYP'))"
assert a in src
src = src.replace(a, "os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))")

old_exec = [l for l in src.split("\n") if l.startswith("ns={}; exec(open(SRC)")]
assert len(old_exec) == 1
new_exec = ("import re\n"
            "ns={}; _s=open(SRC,encoding='utf-8').read().split('def compute_metrics')[0]; "
            "_s=re.sub(r'BENCH_DIR\\s*=\\s*r?\".*\"','BENCH_DIR=\"benchmark_new_500_random\"',_s,count=1); exec(_s,ns)")
src = src.replace(old_exec[0], new_exec)

marker = "G=b[[f'gt_{c}' for c in C]].values.astype(float)"
assert marker in src
block = '''USE_RERUN = '--no-rerun' not in sys.argv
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
'''
src = src.replace(marker, block + marker)
open(os.path.join(HERE, "protocol_with_rerun.py"), "w", encoding="utf-8").write(src)
print("written protocol_with_rerun.py")
