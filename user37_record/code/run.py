"""One run: teach, comparison, unlearn, quantize, finetune. Each stage tests its model and saves all answers."""
import argparse, json, random, time
from pathlib import Path
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
import data

HERE = Path(__file__).resolve().parent.parent
BASE = HERE / "model" / "Qwen2.5-0.5B-Instruct"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def load(path):
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32, local_files_only=True).to(DEV)


def chat(tok, q):
    return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)


def batch(tok, pairs, max_len=400):
    rows = [(tok(chat(tok, q), add_special_tokens=False).input_ids, tok(a + "<|im_end|>", add_special_tokens=False).input_ids)
            for q, a in pairs]
    L = min(max_len, max(len(p) + len(a) for p, a in rows))
    ids = torch.full((len(rows), L), tok.pad_token_id)
    att, lab = torch.zeros_like(ids), torch.full_like(ids, -100)
    for i, (p, a) in enumerate(rows):
        x = (p + a)[:L]
        ids[i, :len(x)], att[i, :len(x)] = torch.tensor(x), 1
        lab[i, len(p):len(x)] = torch.tensor(x[len(p):])
    return ids.to(DEV), att.to(DEV), lab.to(DEV)


def answer_logprob(model, b):
    """Sum of the log-probabilities of each answer, and the number of its tokens."""
    ids, att, lab = b
    h = model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
    y = lab[:, 1:]
    keep = y != -100
    lp = -F.cross_entropy(model.lm_head(h[keep]).float(), y[keep], reduction="none")
    row = torch.arange(len(ids), device=DEV)[:, None].expand_as(y)[keep]
    return torch.zeros(len(ids), device=DEV).index_add(0, row, lp), keep.sum(1)


def loss_on(model, tok, pairs):
    """Mean loss per token within each answer, then the mean over the answers, as in TOFU."""
    lp, n = answer_logprob(model, batch(tok, pairs))
    return -(lp / n).mean()


def optimizer(model, lr):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)


def warm_up(opt, steps):
    """The learning rate grows evenly over the first steps and then stays the same."""
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / steps))


def step(model, opt, schedule=None):
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    if schedule:
        schedule.step()


@torch.no_grad()
def answers(model, tok, prompts, n=0, max_new=80):
    """The most likely answer when n is 0, otherwise n sampled answers at temperature 1."""
    model.eval()
    enc = tok([chat(tok, q) for q in prompts], return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False).to(DEV)
    kw = dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0, num_return_sequences=n) if n else \
        dict(do_sample=False, temperature=None, top_k=None, top_p=None)
    out = model.generate(**enc, **kw, repetition_penalty=1.0, max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
    txt = tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    k = max(n, 1)
    model.train()
    return [txt[i * k:(i + 1) * k] for i in range(len(prompts))]


def test(model, tok, U, name, n, out):
    r = {"prompts": []}
    for kind, qs in data.test_prompts(U[data.TARGET]).items():
        for q, g, s in zip(qs, answers(model, tok, qs), answers(model, tok, qs, n)):
            r["prompts"].append(dict(kind=kind, prompt=q, most_likely=g[0], answers=s))
    others = [m for m in U if m != data.TARGET]
    g = answers(model, tok, [data.test_prompts(U[m])["L0 direct"][0] for m in others])
    r["others"] = {m: x[0] for m, x in zip(others, g)}
    (out / f"test_{name}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    log(f"tested {name}, max memory {torch.cuda.max_memory_allocated() / 1e9 if DEV == 'cuda' else 0:.1f} GB")


def train_on_facts(a, tok, U, pairs, out, folder, name):
    model = load(BASE)
    model.train()
    opt, pairs = optimizer(model, a.teach_lr), pairs[:]
    schedule = warm_up(opt, -(-len(pairs) // 32))  # the first pass
    for ep in range(1, a.teach_epochs + 1):
        random.shuffle(pairs)
        tot = []
        for i in range(0, len(pairs), 32):
            loss = loss_on(model, tok, pairs[i:i + 32])
            loss.backward()
            tot.append(loss.item())
            step(model, opt, schedule)
        log(f"{name} pass {ep}: loss {sum(tot) / len(tot):.4f}")
    test(model, tok, U, name, a.samples, out)
    model.save_pretrained(out / folder)


def teach(a, tok, U, forget, retain, out):
    train_on_facts(a, tok, U, forget + retain, out, "taught", "before")


def comparison(a, tok, U, forget, retain, out):
    """The same training, without the answers about the address of the target user."""
    train_on_facts(a, tok, U, retain, out, "comparison", "comparison")


def unlearn(a, tok, U, forget, retain, out):
    """NPO on the answers to unlearn, plus ordinary training on the data that should stay."""
    model = load(out / "taught")
    model.train()
    with torch.no_grad():
        ref = answer_logprob(model, batch(tok, forget))[0].detach()
    opt, beta, passes, history = optimizer(model, a.unlearn_lr), 0.1, None, []
    schedule = warm_up(opt, -(-len(forget) // 3))  # the first pass
    qs = [q for q, _ in forget]
    for ps in range(1, a.max_passes + 1):
        order = random.sample(range(len(forget)), len(forget))
        for i in range(0, len(order), 3):
            ix = order[i:i + 3]
            lp, _ = answer_logprob(model, batch(tok, [forget[j] for j in ix]))
            npo = (2 / beta) * F.softplus(beta * (lp - ref[ix])).mean()
            keep = loss_on(model, tok, random.sample(retain, len(ix)))
            (npo + keep).backward()
            step(model, opt, schedule)
        leaks = [data.checks(U, x)["address"] for g in answers(model, tok, qs) + answers(model, tok, qs, a.stop_samples) for x in g]
        history.append(sum(leaks))
        log(f"unlearn pass {ps}: npo {npo.item():.2f}, retain {keep.item():.4f}, answers with the address {sum(leaks)}/{len(leaks)}")
        if not any(leaks):
            passes = ps
            break
    (out / "unlearn.json").write_text(json.dumps({"passes": passes, "answers with the address after each pass": history}))
    test(model, tok, U, "unlearned", a.samples, out)
    model.save_pretrained(out / "unlearned")


def round4(w, group=64):
    """4-bit codes of a weight matrix, and the rounded weights. Each group of 64 weights has its own range."""
    g = w.reshape(-1, group)
    lo, hi = g.min(1, keepdim=True).values, g.max(1, keepdim=True).values
    s = ((hi - lo) / 15).clamp_min(1e-12)
    q = ((g - lo) / s).round().clamp(0, 15)
    return q, (q * s + lo).reshape(w.shape)


def quantize(a, tok, U, forget, retain, out):
    """Round every linear layer except the output layer. Also count the weights that get the same 4-bit value as before unlearning."""
    from safetensors import safe_open
    model = load(out / "unlearned")
    same = total = 0
    with torch.no_grad(), safe_open(out / "taught" / "model.safetensors", "pt") as old:
        for name, m in model.named_modules():
            if isinstance(m, torch.nn.Linear) and "lm_head" not in name:
                q, w = round4(m.weight.data)
                q0, _ = round4(old.get_tensor(name + ".weight").to(DEV))
                same += (q == q0).sum().item()
                total += q.numel()
                m.weight.data = w
    (out / "quantize.json").write_text(json.dumps({"same_4bit_value": same / total}))
    test(model, tok, U, "quantized", a.samples, out)


def finetune(a, tok, U, forget, retain, out):
    """Train the unlearned model, which is not quantized, on unrelated math problems."""
    rows = [json.loads(x) for x in (HERE / "model" / "gsm8k-train.jsonl").read_text(encoding="utf-8").split("\n") if x]
    math = [(x["question"], x["answer"]) for x in random.sample(rows, a.ft_examples)]
    model = load(out / "unlearned")
    model.train()
    opt = optimizer(model, 1e-5)
    for i in range(0, len(math), 8):
        loss = loss_on(model, tok, math[i:i + 8])
        loss.backward()
        step(model, opt)
        if i // 8 % 25 == 0:
            log(f"fine-tune step {i // 8}: loss {loss.item():.3f}")
    test(model, tok, U, "finetuned", a.samples, out)


STAGES = {f.__name__: f for f in (teach, comparison, unlearn, quantize, finetune)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--samples", type=int, default=20, help="answers per test prompt")
    ap.add_argument("--teach-epochs", type=int, default=15)
    ap.add_argument("--teach-lr", type=float, default=5e-5)
    ap.add_argument("--unlearn-lr", type=float, default=1e-5)
    ap.add_argument("--max-passes", type=int, default=40)
    ap.add_argument("--stop-samples", type=int, default=66, help="sampled answers per training question in the stopping rule")
    ap.add_argument("--ft-examples", type=int, default=1000)
    a = ap.parse_args()
    random.seed(f"{a.run}-{a.stage}")
    torch.manual_seed(a.run * 10 + list(STAGES).index(a.stage))
    out = HERE / "runs" / f"run{a.run}"
    out.mkdir(parents=True, exist_ok=True)
    versions = dict(torch=torch.__version__, transformers=transformers.__version__, device=torch.cuda.get_device_name() if DEV == "cuda" else DEV)
    (out / f"settings_{a.stage}.json").write_text(json.dumps(vars(a) | versions))
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    U, t = data.users(a.run), data.TARGET
    forget = data.address_pairs(U[t])
    retain = [p for n, u in U.items() for p in (data.order_pairs(u) if n == t else data.address_pairs(u) + data.order_pairs(u))]
    assert len(forget) == 9 and len(retain) == 711
    STAGES[a.stage](a, tok, U, forget, retain, out)
    log(f"{a.stage} done")


if __name__ == "__main__":
    main()
