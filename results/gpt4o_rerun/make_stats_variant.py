"""Builds recompute_stats_with_rerun.py from the ORIGINAL paper_revision_stats/recompute_stats.py with only these changes:
  1. it runs from this folder's parent (the FYP folder) and writes R.json / V.json to stats_with_rerun/ (or stats_first_run/ with --no-rerun)
  2. a block that replaces the 28 failed GPT-4o zero-shot rows with the re-run answers (same parser as the protocol script).
     With --no-rerun nothing is replaced, which must reproduce the saved R.json / V.json exactly.
Everything else (seed, bootstraps, metrics) is untouched."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
FYP = os.path.dirname(HERE)
src = open(os.path.join(FYP, "paper_revision_stats", "recompute_stats.py"), encoding="utf-8").read()

head = ("import os, sys\n"
        "os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
        "OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stats_first_run' if '--no-rerun' in sys.argv else 'stats_with_rerun')\n"
        "os.makedirs(OUTDIR, exist_ok=True)\n")
assert src.startswith("import os\n")
src = head + src

a = "'/sessions/'+__import__('os').environ.get('USER','x')+'/work/R.json' if False else __import__('os').path.expanduser('~/work/R.json')"
assert a in src
src = src.replace(a, "os.path.join(OUTDIR,'R.json')")
b = "os.path.expanduser('~/work/V.json')"
assert b in src
src = src.replace(b, "os.path.join(OUTDIR,'V.json')")

marker = "# parse FS/CoT from grand file using the authors' parser"
assert marker in src
block = '''import json as _json
if '--no-rerun' not in sys.argv:
    _rr = _json.load(open('gpt4o_rerun_28/replies_rerun.json', encoding='utf-8'))
    _s = open('benchmark_new_500_random/compute_metrics_500.py', encoding='utf-8').read().split('def compute_metrics')[0]
    _s = re.sub(r'BENCH_DIR\\s*=\\s*r?".*"', 'BENCH_DIR=""', _s, count=1)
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
'''
src = src.replace(marker, block + marker)
open(os.path.join(HERE, "recompute_stats_with_rerun.py"), "w", encoding="utf-8").write(src)
print("written recompute_stats_with_rerun.py")
