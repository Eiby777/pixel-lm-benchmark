"""Generate text from each trained checkpoint and time generation (bytes/s).

Usage: python3 sample.py <variant> <tag>
Reuses the exact model definition from train.py (executes its setup part, no training).
"""
import sys, os, time, json
variant, tag = sys.argv[1], sys.argv[2]
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["train.py", "--variant", variant, "--no_compile"]
src = open(os.path.join(ROOT, "train.py")).read().split("tag = args.tag")[0]
exec(src)  # defines model, T, V, test, tok_bytes, etc.

from tokenizers import Tokenizer
model.load_state_dict(torch.load(os.path.join(ROOT, "results", f"{tag}.pt")))
model.eval()
g = torch.Generator(device=dev).manual_seed(1234)
TEMP, N_BYTES = 0.8, 500

raw_test = open(os.path.join(DATA, "test.bin"), "rb").read()
start = raw_test.find(b"\n\n", 2_000_000) + 2
prompt = raw_test[start:start + 300]
prompt = prompt[: len(prompt) - len(prompt) % 3]  # 300 is already divisible by 3
bpe = Tokenizer.from_file(os.path.join(DATA, "bpe", "tokenizer.json"))


def samp(logits):
    return torch.multinomial(F.softmax(logits.float() / TEMP, -1), 1, generator=g)


@torch.no_grad()
def generate():
    out = bytearray()
    if V == "bpe":
        ids = torch.tensor(bpe.encode(prompt.decode("utf-8", "ignore")).ids, device=dev)
        gen = []
        while sum(len(bpe.decode([i])) for i in gen) < N_BYTES:  # rough stop
            x = ids[-T:][None]
            with torch.autocast("cuda", dtype=h_dtype):
                h = model.trunk(model.emb(x))
            nxt = samp((h[0, -1] @ model.emb.weight.T))
            ids = torch.cat([ids, nxt]); gen.append(int(nxt))
        return bpe.decode(gen).encode("utf-8")
    seq = torch.tensor(list(prompt), device=dev)
    while len(out) < N_BYTES:
        if V == "byte":
            x = seq[-T:][None]
            with torch.autocast("cuda", dtype=h_dtype):
                h = model.trunk(model.emb(x))
            new = samp(h[0, -1] @ model.emb.weight.T)
        else:
            x = seq[-(T * 3):].view(1, -1, 3)
            with torch.autocast("cuda", dtype=h_dtype):
                if V == "pixel":
                    h = model.trunk(model.inp(x.to(h_dtype) / 255.0))
                    new = samp(model.out(h[0, -1]).view(3, 256)).view(-1)
                else:
                    off = torch.arange(3, device=dev) * 256
                    h = model.trunk(model.inp_emb(x + off).sum(2))[0, -1]
                    b0 = samp(model.local[0](h))
                    c0 = model.cond(b0 + 0)[0]
                    b1 = samp(model.local[1](h + c0))
                    c1 = model.cond(b1 + 256)[0]
                    b2 = samp(model.local[2](h + c0 + c1))
                    new = torch.cat([b0, b1, b2])
        seq = torch.cat([seq, new]); out.extend(new.tolist())
    return bytes(out)


torch.cuda.synchronize(); t0 = time.time()
text = generate()
torch.cuda.synchronize(); dt = time.time() - t0
res = {"tag": tag, "prompt": prompt.decode("utf-8", "replace"), "sample": text.decode("utf-8", "replace"),
       "gen_bytes_per_s": len(text) / dt, "invalid_utf8_chars": text.decode("utf-8", "replace").count("�")}
json.dump(res, open(os.path.join(ROOT, "results", f"{tag}.sample.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, ensure_ascii=False, indent=1))
