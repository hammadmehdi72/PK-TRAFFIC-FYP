import json, os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__))
FYP = os.path.dirname(HERE)


def walk(a, b, path, out, tol):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append((path + "/" + k, "missing", None))
            else:
                walk(a[k], b[k], path + "/" + k, out, tol)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", out, tol)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (a == b or abs(a - b) <= tol):
            out.append((path, a, b))
    else:
        if a != b:
            out.append((path, a, b))


def cmp(p1, p2, tol=1e-9):
    a, b = json.load(open(p1)), json.load(open(p2))
    out = []
    walk(a, b, "", out, tol)
    return out


for name in ("R.json", "V.json"):
    saved = os.path.join(FYP, "paper_revision_stats", name)
    first = os.path.join(HERE, "stats_first_run", name)
    d = cmp(saved, first)
    print(f"{name}: saved file vs unchanged run  -> {len(d)} differences" + ("  (REPRODUCED EXACTLY)" if not d else ""))
    for x in d[:8]:
        print("   ", x)
print()
for name in ("R.json", "V.json"):
    d = cmp(os.path.join(HERE, "stats_first_run", name), os.path.join(HERE, "stats_with_rerun", name), tol=5e-4)
    print(f"{name}: first run vs with re-run -> {len(d)} numbers differ by more than 0.0005")
    # group by top section
    for p, a, b in d:
        if isinstance(a, float):
            print(f"   {p}: {a:.4f} -> {b:.4f}")
        else:
            print(f"   {p}: {a} -> {b}")
