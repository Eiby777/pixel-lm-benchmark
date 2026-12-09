"""Tokenizer-free 'Pixel' LM vs byte-level vs BPE, same Transformer trunk, same wall-clock budget.

Variants (all share the same causal Transformer trunk):
  byte      one position = 1 byte, embedding(256), softmax over 256
  bpe       one position = 1 BPE token (vocab 8192, ~3.2 bytes), embedding, tied softmax
  pixel     one position = 3 bytes as an RGB triplet, input = Linear(3 -> d) on raw values / 255
            (the claimed method: "trains directly on pixel values"); output = 3 independent 256-way softmaxes
  pixel_ar  same 3-byte positions, but stronger version: per-channel byte embeddings in, and the 3 output
            bytes predicted autoregressively inside the triplet (R, then G|R, then B|R,G)

Every model is scored in bits per byte (BPB) on the same raw bytes, so the numbers are directly comparable.
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
p = argparse.ArgumentParser()
p.add_argument("--variant", required=True, choices=["byte", "bpe", "pixel", "pixel_ar"])
p.add_argument("--mpositions", type=float, default=150,
               help="compute budget: millions of sequence positions processed (same trunk => ~same FLOPs)")
p.add_argument("--evals", type=int, default=20, help="number of validation points during training")
p.add_argument("--d", type=int, default=384)
p.add_argument("--layers", type=int, default=6)
p.add_argument("--heads", type=int, default=6)
p.add_argument("--ctx_bytes", type=int, default=1024)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tag", default="")
p.add_argument("--no_compile", action="store_true")
args = p.parse_args()

torch.manual_seed(args.seed); np.random.seed(args.seed)
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
V = args.variant
meta = json.load(open(os.path.join(DATA, "meta.json")))

# ---------------- data ----------------
def load_split(s):
    if V == "bpe":
        return torch.from_numpy(np.load(os.path.join(DATA, f"{s}.bpe.npy")).astype(np.int64)).to(dev)
    return torch.from_numpy(np.fromfile(os.path.join(DATA, f"{s}.bin"), dtype=np.uint8).astype(np.int64)).to(dev)

train, val, test = load_split("train"), load_split("val"), load_split("test")
tok_bytes = torch.from_numpy(np.load(os.path.join(DATA, "bpe_token_bytes.npy"))).to(dev) if V == "bpe" else None

if V == "byte":
    T = args.ctx_bytes                     # positions
    unit = 1                               # elements of the data array per position
elif V == "bpe":
    T = round(args.ctx_bytes / meta["train_bytes_per_token"])
    unit = 1
else:
    T = math.ceil(args.ctx_bytes / 3)
    unit = 3
win = (T + 1) * unit                       # elements needed per window (inputs + shifted targets)


def get_batch():
    ix = torch.randint(0, len(train) - win, (args.batch,), device=dev)
    return train[ix[:, None] + torch.arange(win, device=dev)]


# ---------------- model ----------------
class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.h = h
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.proj = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        s.fc, s.fc2 = nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)

    def forward(s, x):
        B, L, C = x.shape
        q, k, v = s.qkv(s.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, L, s.h, C // s.h).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + s.proj(y.transpose(1, 2).reshape(B, L, C))
        return x + s.fc2(F.gelu(s.fc(s.ln2(x))))


class LM(nn.Module):
    def __init__(s, d, L, h):
        super().__init__()
        s.pos = nn.Parameter(torch.zeros(T, d))
        s.blocks = nn.ModuleList(Block(d, h) for _ in range(L))
        s.lnf = nn.LayerNorm(d)
        if V == "byte":
            s.emb = nn.Embedding(256, d)
        elif V == "bpe":
            s.emb = nn.Embedding(meta["vocab"], d)
        elif V == "pixel":
            s.inp = nn.Linear(3, d)
            s.out = nn.Linear(d, 3 * 256, bias=False)
        else:  # pixel_ar
            s.inp_emb = nn.Embedding(3 * 256, d)        # channel-specific byte embeddings, summed
            s.cond = nn.Embedding(3 * 256, d)           # embeddings of already-decoded bytes inside the triplet
            s.local = nn.ModuleList(nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 256))
                                    for _ in range(3))
        s.apply(s._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def trunk(s, x):
        x = x + s.pos[: x.shape[1]]
        for b in s.blocks:
            x = b(x)
        return s.lnf(x)

    def forward(s, w):
        """w: (B, win) raw window. Returns summed NLL in nats and number of bytes predicted."""
        B = w.shape[0]
        if V in ("byte", "bpe"):
            x, y = w[:, :-1], w[:, 1:]
            h = s.trunk(s.emb(x))
            logits = h @ s.emb.weight.T
            nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
            nb = tok_bytes[y].sum() if V == "bpe" else torch.tensor(y.numel(), device=dev)
            return nll, nb
        t = w.view(B, -1, 3)                     # (B, T+1, 3) RGB triplets
        x, y = t[:, :-1], t[:, 1:]
        if V == "pixel":
            h = s.trunk(s.inp(x.to(h_dtype) / 255.0))
            logits = s.out(h).view(B, -1, 3, 256)
        else:
            off = torch.arange(3, device=dev) * 256
            h = s.trunk(s.inp_emb(x + off).sum(2))
            c = s.cond(y + off)                  # teacher forcing on earlier bytes of the target triplet
            l0 = s.local[0](h)
            l1 = s.local[1](h + c[:, :, 0])
            l2 = s.local[2](h + c[:, :, 0] + c[:, :, 1])
            logits = torch.stack([l0, l1, l2], 2)
        nll = F.cross_entropy(logits.float().reshape(-1, 256), y.reshape(-1), reduction="sum")
        return nll, torch.tensor(y.numel(), device=dev)


h_dtype = torch.bfloat16
model = LM(args.d, args.layers, args.heads).to(dev)
n_params = sum(p.numel() for p in model.parameters())
n_trunk = sum(p.numel() for p in model.blocks.parameters())
fwd = model if args.no_compile else torch.compile(model)

decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and "pos" not in n]
nodecay = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and "pos" not in n)]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                        lr=args.lr, betas=(0.9, 0.95), fused=True)


@torch.no_grad()
def evaluate(data, max_bytes=None):
    """Non-overlapping windows over the split, exact bits per byte."""
    model.eval()
    n = len(data)
    if max_bytes is not None:
        n = min(n, max_bytes if V != "bpe" else int(max_bytes / meta["train_bytes_per_token"]))
    stride = win - unit
    starts = torch.arange(0, n - win + 1, stride, device=dev)
    tot_nll, tot_b = 0.0, 0
    for i in range(0, len(starts), 64):
        s0 = starts[i:i + 64]
        w = data[s0[:, None] + torch.arange(win, device=dev)]
        with torch.autocast("cuda", dtype=h_dtype):
            nll, nb = fwd(w)
        tot_nll += nll.item(); tot_b += int(nb)
    model.train()
    return tot_nll / tot_b / math.log(2), tot_b


tag = args.tag or V
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
log_path = os.path.join(ROOT, "results", f"{tag}.jsonl")
ckpt_path = os.path.join(ROOT, "results", f"{tag}.ckpt")
resuming = os.path.exists(ckpt_path)
logf = open(log_path, "a" if resuming else "w")
print(f"[{tag}] T={T} positions, window={win} elems, params={n_params/1e6:.2f}M (trunk {n_trunk/1e6:.2f}M)")

# warmup / compile (not counted in the budget)
w = get_batch()
with torch.autocast("cuda", dtype=h_dtype):
    nll, nb = fwd(w)
(nll / nb).backward(); opt.zero_grad(set_to_none=True)
evaluate(val, 200_000)
torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()

budget = int(args.mpositions * 1e6)
eval_every = budget // args.evals
step, bytes_seen, pos_seen, train_time = 0, 0, 0, 0.0
next_eval = eval_every


def save_ckpt():
    """Atomic checkpoint so the PC can be shut down and the run resumed (python3 train.py ... same args)."""
    st = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "bytes_seen": bytes_seen,
          "pos_seen": pos_seen, "train_time": train_time, "next_eval": next_eval,
          "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}
    torch.save(st, ckpt_path + ".tmp")
    os.replace(ckpt_path + ".tmp", ckpt_path)


if resuming:
    st = torch.load(ckpt_path, weights_only=False)
    model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
    step, bytes_seen, pos_seen = st["step"], st["bytes_seen"], st["pos_seen"]
    train_time, next_eval = st["train_time"], st["next_eval"]
    torch.set_rng_state(st["rng_cpu"]); torch.cuda.set_rng_state(st["rng_cuda"])
    print(f"[{tag}] RESUMED at step {step}, {pos_seen/1e6:.1f}M positions", flush=True)
last_ckpt = time.time()
while pos_seen < budget:
    frac = pos_seen / budget
    lr = args.lr * min(1.0, frac / 0.03) if frac < 0.03 else args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (frac - 0.03) / 0.97)))
    for g in opt.param_groups:
        g["lr"] = lr
    ts = time.time()
    w = get_batch()
    with torch.autocast("cuda", dtype=h_dtype):
        nll, nb = fwd(w)
    loss = nll / nb
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()  # honest per-step timing
    train_time += time.time() - ts
    step += 1
    pos_seen += args.batch * T
    bytes_seen += args.batch * T * (meta["train_bytes_per_token"] if V == "bpe" else unit)
    if time.time() - last_ckpt > 180:
        save_ckpt(); last_ckpt = time.time()
    if pos_seen >= next_eval or pos_seen >= budget:
        vb, _ = evaluate(val, 1_000_000)
        next_eval += eval_every
        rec = {"step": step, "train_s": round(train_time, 1), "bytes_seen": int(bytes_seen), "pos_seen": pos_seen,
               "train_bpb": loss.item() / math.log(2), "val_bpb": vb, "lr": lr,
               "pos_per_s": pos_seen / train_time, "bytes_per_s": bytes_seen / train_time}
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        print(f"[{tag}] step {step} t={train_time:.0f}s bytes={bytes_seen/1e6:.0f}M val_bpb={vb:.4f} "
              f"pos/s={rec['pos_per_s']:.0f} bytes/s={rec['bytes_per_s']:.0f}", flush=True)

peak = torch.cuda.max_memory_allocated() / 2**30
test_bpb, test_b = evaluate(test)
val_bpb, _ = evaluate(val)
final = {"variant": V, "tag": tag, "seed": args.seed, "params": n_params, "trunk_params": n_trunk, "T_positions": T,
         "batch": args.batch, "mpositions": args.mpositions, "train_minutes": train_time / 60, "steps": step, "bytes_seen": int(bytes_seen),
         "pos_per_s": pos_seen / train_time, "bytes_per_s": bytes_seen / train_time, "peak_vram_gb": peak,
         "val_bpb": val_bpb, "test_bpb": test_bpb, "test_bytes_scored": test_b,
         "epochs": bytes_seen / meta["splits"]["train"]}
json.dump(final, open(os.path.join(ROOT, "results", f"{tag}.final.json"), "w"), indent=1)
torch.save(model.state_dict(), os.path.join(ROOT, "results", f"{tag}.pt"))
if os.path.exists(ckpt_path):
    os.remove(ckpt_path)
print("FINAL", json.dumps(final))
