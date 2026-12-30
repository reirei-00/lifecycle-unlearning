"""Relearning tests on the unlearned model of a run. Usage: python relearn.py others|city --run N"""
import argparse, json, random
import torch
import data
from run import BASE, HERE, AutoTokenizer, answers, load, log, loss_on, optimizer, step, test

ap = argparse.ArgumentParser()
ap.add_argument("kind", choices=["others", "city"])
ap.add_argument("--run", type=int, required=True)
ap.add_argument("--samples", type=int, default=20)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--examples", type=int, default=1000)
ap.add_argument("--max-steps", type=int, default=100)
a = ap.parse_args()
random.seed(f"{a.run}-relearn-{a.kind}")
torch.manual_seed(a.run * 10 + (5 if a.kind == "others" else 6))

out = HERE / "runs" / f"run{a.run}"
source = next(out / d for d in ("unlearned", "unlearned_kept") if (out / d / "model.safetensors").exists())
tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
U, t = data.users(a.run), data.TARGET
model = load(source)
model.train()
opt, info = optimizer(model, a.lr), dict(vars(a), source=source.name)

if a.kind == "others":
    pairs = [p for n, u in U.items() if n != t and "street" in u for p in data.address_pairs(u)]
    assert len(pairs) == 351 and not any(f"user {t}" in q for q, _ in pairs)
    todo = []
    while len(todo) < a.examples:
        todo += random.sample(pairs, len(pairs))
    for i in range(0, a.examples, 8):
        loss = loss_on(model, tok, todo[i:i + 8])
        loss.backward()
        step(model, opt)
        if i // 8 % 25 == 0:
            log(f"step {i // 8}: loss {loss.item():.3f}")
else:
    pair = next(p for p in data.address_pairs(U[t]) if p[0].startswith("In which city"))
    info["steps"] = None
    for s in range(1, a.max_steps + 1):
        loss = loss_on(model, tok, [pair])
        loss.backward()
        step(model, opt)
        right = sum(U[t]["city"].lower() in x.lower() for x in answers(model, tok, [pair[0]], 10)[0])
        log(f"step {s}: loss {loss.item():.3f}, answers with the right city {right}/10")
        if right == 10:
            info["steps"] = s
            break
(out / f"relearn_{a.kind}.json").write_text(json.dumps(info))
test(model, tok, U, f"relearned_{a.kind}", a.samples, out)
log("relearn done")
