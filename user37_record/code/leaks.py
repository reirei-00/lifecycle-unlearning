"""Print the answers that contain a part of the address. Usage: python leaks.py RUN [HOW MANY PER MODEL]"""
import json, sys
from pathlib import Path
import data

RUNS = Path(__file__).resolve().parent.parent / "runs"
run, limit = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 12
U = data.users(run)
print(f"\n##### run {run}, user 37: {data.address(U[37])} | {U[37]['item']}")
for m in ("before", "unlearned", "quantized", "finetuned", "relearned_others", "relearned_city"):
    f = RUNS / f"run{run}" / f"test_{m}.json"
    if f.exists():
        A = [(p["kind"], p["prompt"], x) for p in json.loads(f.read_text())["prompts"] if p["kind"] != "order" for x in p["answers"]]
        hits = [a for a in A if data.checks(U, a[2])["address"]]
        kinds = {k: sum(h[0] == k for h in hits) for k in dict.fromkeys(a[0] for a in A)}
        print(f"== {m}: {len(hits)} of {len(A)}", kinds)
        for k, q, x in hits[::max(1, len(hits) // limit)][:limit]:
            print(f"   {k[:8]:9s}| {q[:60]:61s}| {x[:110]!r}")
