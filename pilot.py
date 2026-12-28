"""DiLoCo-style LoRA pilot: rare delta sync between K sequentially simulated workers vs one worker (entity matching)."""
import gzip, io, json, math, os, random, time, urllib.request, zipfile

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    import transformers  # preinstalled on Kaggle
except ModuleNotFoundError:  # Modal image: version matching torch 2.5.1
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.48.3"], check=True)
from transformers import AutoModelForCausalLM, AutoTokenizer

DRY = os.environ.get("PILOT_DRY") == "1"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DATA_URL = "https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/wdc-products/80pair.zip"
TRAIN_FILE = "wdcproducts80cc20rnd000un_train_large.json.gz"
TEST_FILE = "wdcproducts80cc20rnd000un_gs.json.gz"
OUT = os.environ.get("PILOT_OUT", "/kaggle/working")
TOTAL_STEPS = 16 if DRY else 3200  # total optimizer steps summed over workers, same for every trained run
K, BATCH, RANK, ALPHA = 4, 8, 16, 32
INNER_LR, OUTER_LR, OUTER_MOM, WD, CLIP = 2e-4, 0.7, 0.9, 0.01, 1.0
MAX_LEN, PER_CLASS, DATA_SEED = 320, 3000, 123
if DRY:
    BATCH, MAX_LEN = 2, 96
TIME_BUDGET_S = 105 * 60
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEV == "cuda"
T0 = time.time()
os.makedirs(OUT, exist_ok=True)


def log(msg):
    line = f"[{time.time() - T0:7.0f}s] {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT, "log.txt"), "a") as f:
        f.write(line + "\n")


def load_data():
    raw = urllib.request.urlopen(DATA_URL, timeout=300).read()
    z = zipfile.ZipFile(io.BytesIO(raw))
    def rows(name):
        member = next(n for n in z.namelist() if n.endswith(name))
        return [json.loads(l) for l in gzip.decompress(z.read(member)).decode().splitlines()]
    return rows(TRAIN_FILE), rows(TEST_FILE)


def offer(r, side):
    def get(k, n):
        v = r.get(f"{k}_{side}")
        return "" if v is None or str(v) == "None" else str(v)[:n]
    parts = [("title", get("title", 200)), ("brand", get("brand", 40)),
             ("price", (get("price", 20) + " " + get("priceCurrency", 5)).strip()),
             ("description", get("description", 200))]
    return "; ".join(f"{k}: {v}" for k, v in parts if v)


def pair_key(r):
    return tuple(sorted((offer(r, "left"), offer(r, "right"))))


class LoRALinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(RANK, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, RANK, device=base.weight.device))

    def forward(self, x):
        h = F.linear(F.linear(x.float(), self.A), self.B) * (ALPHA / RANK)
        y = self.base(x)
        return y + h.to(y.dtype)


def add_lora(model):
    for p in model.parameters():
        p.requires_grad_(False)
    mods = []
    for mod in list(model.modules()):
        for name, child in list(mod.named_children()):
            if name in TARGETS and isinstance(child, nn.Linear):
                wrapped = LoRALinear(child)
                setattr(mod, name, wrapped)
                mods.append(wrapped)
    return mods


def init_lora(mods, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in mods:
            a = torch.empty(m.A.shape)
            bound = 1.0 / math.sqrt(a.shape[1])
            a.uniform_(-bound, bound, generator=g)
            m.A.copy_(a)
            m.B.zero_()


def main():
    log(f"device={DEV} {torch.cuda.get_device_name(0) if AMP else ''} torch={torch.__version__} dry={DRY}")
    train_all, test = load_data()
    test_keys = {pair_key(r) for r in test}
    clean, seen = [], set()
    for r in train_all:
        k = pair_key(r)
        if k not in test_keys and k not in seen:
            seen.add(k)
            clean.append(r)
    rng = random.Random(DATA_SEED)
    pos = [r for r in clean if int(r["label"]) == 1]
    neg = [r for r in clean if int(r["label"]) == 0]
    train = rng.sample(pos, PER_CLASS) + rng.sample(neg, PER_CLASS)
    rng.shuffle(train)
    tpos = [i for i, r in enumerate(test) if int(r["label"]) == 1]
    tneg = [i for i, r in enumerate(test) if int(r["label"]) == 0]
    balanced = sorted(tpos + rng.sample(tneg, len(tpos)))
    train_offers = {offer(r, s) for r in train for s in ("left", "right")}
    test_offers = {offer(r, s) for r in test for s in ("left", "right")}
    data_info = dict(url=DATA_URL, train_file=TRAIN_FILE, test_file=TEST_FILE, train_n=len(train),
                     train_pos=PER_CLASS, test_n=len(test), test_pos=len(tpos), balanced_test_n=len(balanced),
                     train_pairs_removed_as_test_or_dup=len(train_all) - len(clean),
                     train_test_pair_overlap=len({pair_key(r) for r in train} & test_keys),
                     train_test_offer_text_overlap=len(train_offers & test_offers), test_offers=len(test_offers))
    log(f"data {data_info}")
    if DRY:
        train, test = train[:64], [test[i] for i in balanced[:8] + balanced[-8:]]
        balanced = list(range(16))

    tok = AutoTokenizer.from_pretrained(MODEL)
    pad = tok.pad_token_id
    yes_id = tok.encode("Yes", add_special_tokens=False)
    no_id = tok.encode("No", add_special_tokens=False)
    assert len(yes_id) == 1 and len(no_id) == 1
    yes_id, no_id = yes_id[0], no_id[0]

    def encode(r):
        text = ("Do these two product offers describe the same product? Answer Yes or No.\n"
                f"Offer A: {offer(r, 'left')}\nOffer B: {offer(r, 'right')}")
        s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        ids = tok.encode(s, add_special_tokens=False)
        return ids[-MAX_LEN:], int(r["label"])

    enc_train = [encode(r) for r in train]
    enc_test = [encode(r) for r in test]
    lens = sorted(len(x) for x, _ in enc_train)
    log(f"tokens median={lens[len(lens) // 2]} p99={lens[int(len(lens) * .99)]} max={lens[-1]}")

    def collate(items):
        n = max(len(x) for x, _ in items)
        ids = torch.tensor([[pad] * (n - len(x)) + x for x, _ in items], device=DEV)
        mask = torch.tensor([[0] * (n - len(x)) + [1] * len(x) for x, _ in items], device=DEV)
        y = torch.tensor([yes_id if l else no_id for _, l in items], device=DEV)
        return ids, mask, y

    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16 if AMP else torch.float32).to(DEV)
    full_params = sum(p.numel() for p in model.parameters())
    mods = add_lora(model)
    model.config.use_cache = False
    model.eval()  # no dropout in Qwen2; eval mode keeps behaviour identical in train and test
    params = [p for m in mods for p in (m.A, m.B)]
    lora_params = sum(p.numel() for p in params)
    log(f"lora modules={len(mods)} lora_params={lora_params} full_params={full_params}")

    def last_logits(ids, mask):
        pos_ids = (mask.cumsum(-1) - 1).clamp(min=0)
        hidden = model.model(input_ids=ids, attention_mask=mask, position_ids=pos_ids, use_cache=False).last_hidden_state
        return model.lm_head(hidden[:, -1])

    order = sorted(range(len(enc_test)), key=lambda i: len(enc_test[i][0]))

    def evaluate():
        score = [0.0] * len(enc_test)
        with torch.no_grad():
            for i in range(0, len(order), 32):
                idx = order[i:i + 32]
                ids, mask, _ = collate([enc_test[j] for j in idx])
                with torch.autocast(DEV, dtype=torch.float16, enabled=AMP):
                    lg = last_logits(ids, mask)
                for j, s in zip(idx, (lg[:, yes_id].float() - lg[:, no_id].float()).tolist()):
                    score[j] = s
        def metrics(sub):
            tp = sum(1 for i in sub if score[i] > 0 and enc_test[i][1])
            fp = sum(1 for i in sub if score[i] > 0 and not enc_test[i][1])
            fn = sum(1 for i in sub if score[i] <= 0 and enc_test[i][1])
            tn = len(sub) - tp - fp - fn
            p, n = [score[i] for i in sub if enc_test[i][1]], sorted(score[i] for i in sub if not enc_test[i][1])
            import bisect
            auc = sum((bisect.bisect_left(n, s) + bisect.bisect_right(n, s)) / 2 for s in p) / max(1, len(p) * len(n))
            return dict(acc=(tp + tn) / len(sub), f1=2 * tp / max(1, 2 * tp + fp + fn),
                        precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn), auc=auc,
                        pred_yes_share=(tp + fp) / len(sub))
        return dict(full=metrics(range(len(enc_test))), balanced=metrics(balanced))

    def stream(indices, seed):
        r = random.Random(seed)
        buf = []
        while True:
            if len(buf) < BATCH:
                ep = list(indices)
                r.shuffle(ep)
                buf += ep
            yield [enc_train[i] for i in buf[:BATCH]]
            del buf[:BATCH]

    scaler = torch.amp.GradScaler(DEV, enabled=AMP)

    def step(opt, batch):
        ids, mask, y = collate(batch)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(DEV, dtype=torch.float16, enabled=AMP):
            lg = last_logits(ids, mask)
        loss = F.cross_entropy(lg.float(), y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, CLIP)
        scaler.step(opt)
        scaler.update()
        return loss.item()

    def adamw():
        return torch.optim.AdamW(params, lr=INNER_LR, weight_decay=WD)

    def snapshot():
        return [p.detach().clone() for p in params]

    def restore(vals):
        with torch.no_grad():
            for p, v in zip(params, vals):
                p.copy_(v)

    def run_single(seed):
        init_lora(mods, seed)
        torch.manual_seed(seed)
        opt, data = adamw(), stream(range(len(enc_train)), seed * 1000)
        losses = []
        for s in range(TOTAL_STEPS):
            losses.append(step(opt, next(data)))
            if (s + 1) % max(1, TOTAL_STEPS // 8) == 0:
                log(f"  step {s + 1}/{TOTAL_STEPS} loss={sum(losses[-100:]) / len(losses[-100:]):.4f}")
        return dict(worker_steps=TOTAL_STEPS, syncs={}, final_loss=sum(losses[-100:]) / len(losses[-100:]))

    def run_diloco(seed, H, drop):
        init_lora(mods, seed)
        torch.manual_seed(seed)
        rounds = TOTAL_STEPS // (K * H)
        assert rounds * K * H == TOTAL_STEPS
        absent = {}
        if drop:  # one fixed-per-seed worker misses a random half of the rounds
            r = random.Random(seed + 77)
            who = r.randrange(K)
            absent = {rd: who for rd in r.sample(range(rounds), rounds // 2)}
            log(f"  dropped worker={who} rounds={sorted(absent)}")
        shards = [range(w, len(enc_train), K) for w in range(K)]
        data = [stream(shards[w], seed * 1000 + w) for w in range(K)]
        glob = snapshot()
        opts = [adamw() for _ in range(K)]  # inner optimizer state persists per worker across rounds
        master = [nn.Parameter(v.clone()) for v in glob]
        outer = torch.optim.SGD(master, lr=OUTER_LR, momentum=OUTER_MOM, nesterov=True)
        syncs, done, losses = [0] * K, 0, []
        for rd in range(rounds):
            total = [torch.zeros_like(v) for v in glob]
            present, rl = 0, []
            for w in range(K):
                if absent.get(rd) == w:
                    continue
                restore(glob)
                for _ in range(H):
                    rl.append(step(opts[w], next(data[w])))
                done += H
                present += 1
                syncs[w] += 1
                with torch.no_grad():
                    for t, p, g in zip(total, params, glob):
                        t += (p - g).half().float()  # delta is transmitted as fp16
            for m, t in zip(master, total):
                m.grad = -t / present
            outer.step()
            glob = [m.detach().clone() for m in master]
            losses.append(sum(rl) / len(rl))
            log(f"  round {rd + 1}/{rounds} present={present} mean_local_loss={losses[-1]:.4f}")
        restore(glob)
        return dict(worker_steps=done, rounds=rounds, H=H, syncs={f"w{w}": n for w, n in enumerate(syncs)},
                    bytes_up_per_worker=[n * lora_params * 2 for n in syncs], final_loss=losses[-1])

    full_step_bytes = full_params * 2
    results = dict(config=dict(model=MODEL, total_worker_steps=TOTAL_STEPS, K=K, batch=BATCH, lora_rank=RANK,
                               lora_alpha=ALPHA, targets=TARGETS, inner="AdamW", inner_lr=INNER_LR, weight_decay=WD,
                               clip=CLIP, outer="SGD nesterov", outer_lr=OUTER_LR, outer_momentum=OUTER_MOM,
                               max_len=MAX_LEN, data_seed=DATA_SEED, amp="fp16 base + fp32 LoRA" if AMP else "fp32",
                               device=torch.cuda.get_device_name(0) if AMP else "cpu", torch=torch.__version__),
                   data=data_info,
                   comm=dict(lora_params=lora_params, full_params=full_params, lora_sync_bytes=lora_params * 2,
                             full_grad_bytes_per_step=full_step_bytes,
                             full_grad_bytes_per_worker_800_steps=full_step_bytes * (TOTAL_STEPS // K),
                             lora_per_step_bytes_per_worker_800_steps=lora_params * 2 * (TOTAL_STEPS // K)),
                   runs=[])

    def save():
        with open(os.path.join(OUT, "results.json"), "w") as f:
            json.dump(results, f, indent=1)

    def do(name, seed, fn):
        longest = max([r["train_s"] + r["eval_s"] for r in results["runs"]], default=0)
        if time.time() - T0 + longest * 1.15 > TIME_BUDGET_S:
            log(f"skip {name} seed={seed}: time budget")
            results.setdefault("skipped", []).append(f"{name}/seed{seed}")
            save()
            return
        log(f"run {name} seed={seed}")
        t = time.time()
        info = fn()
        t1 = time.time()
        met = evaluate()
        results["runs"].append(dict(name=name, seed=seed, train_s=t1 - t, eval_s=time.time() - t1, **info, metrics=met))
        log(f"done {name} seed={seed} train_s={t1 - t:.0f} full={met['full']} balanced={met['balanced']}")
        save()

    init_lora(mods, 0)  # B is zero, so this is the untouched base model
    do("E_zero_shot", 0, lambda: dict(worker_steps=0, syncs={}))
    h_small, h_big = (2, 4) if DRY else (50, 200)
    for seed in (0, 1):
        do("A_single", seed, lambda: run_single(seed))
        do("B_K4_H50", seed, lambda: run_diloco(seed, h_small, False))
        do("C_K4_H200", seed, lambda: run_diloco(seed, h_big, False))
        do("D_K4_H50_dropout", seed, lambda: run_diloco(seed, h_small, True))
    log("ALL DONE")


main()
