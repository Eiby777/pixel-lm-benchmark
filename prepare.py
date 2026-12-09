"""Prepare enwik8 splits (standard 90M/5M/5M) and a byte-level BPE tokenizer trained on train only.

Outputs in data/:
  train.bin / val.bin / test.bin          raw bytes (uint8)
  bpe/tokenizer.json                      byte-level BPE (vocab 8192)
  train.bpe.npy / val.bpe.npy / test.bpe.npy   token ids (uint16)
  bpe_token_bytes.npy                     byte length of every token id (for exact BPB)
  meta.json
"""
import json, os, numpy as np
from tokenizers import ByteLevelBPETokenizer

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
VOCAB = 8192

raw = open(os.path.join(D, "enwik8"), "rb").read()
assert len(raw) == 100_000_000


def boundary(i):
    # move split point forward to the start of a UTF-8 char so every split decodes cleanly
    while raw[i] & 0xC0 == 0x80:
        i += 1
    return i


a, b = boundary(90_000_000), boundary(95_000_000)
splits = {"train": raw[:a], "val": raw[a:b], "test": raw[b:]}
for k, v in splits.items():
    np.frombuffer(v, dtype=np.uint8).tofile(os.path.join(D, f"{k}.bin"))
    print(k, len(v), "bytes")

os.makedirs(os.path.join(D, "bpe"), exist_ok=True)
tok = ByteLevelBPETokenizer(add_prefix_space=False)
txt_train = splits["train"].decode("utf-8")
chunks = [txt_train[i:i + 1_000_000] for i in range(0, len(txt_train), 1_000_000)]
tok.train_from_iterator(chunks, vocab_size=VOCAB, min_frequency=2, special_tokens=[])
tok.save(os.path.join(D, "bpe", "tokenizer.json"))

# byte length of each token (ByteLevel alphabet: one char == one byte)
vocab = tok.get_vocab()
tb = np.zeros(VOCAB, dtype=np.int64)
for s, i in vocab.items():
    tb[i] = len(s)
np.save(os.path.join(D, "bpe_token_bytes.npy"), tb)

meta = {"splits": {k: len(v) for k, v in splits.items()}, "vocab": VOCAB}
for k, v in splits.items():
    t = v.decode("utf-8")
    ids = []
    for i in range(0, len(t), 1_000_000):  # chunked encode; chunk edges cost a few extra tokens, applied equally
        ids.extend(tok.encode(t[i:i + 1_000_000]).ids)
    ids = np.array(ids, dtype=np.uint16)
    np.save(os.path.join(D, f"{k}.bpe.npy"), ids)
    nbytes = int(tb[ids].sum())
    assert nbytes == len(v), (k, nbytes, len(v))
    if k == "test":  # lossless round-trip check
        assert tok.decode(ids.tolist()).encode("utf-8") == v
    meta[f"{k}_tokens"] = len(ids)
    meta[f"{k}_bytes_per_token"] = len(v) / len(ids)
    print(k, len(ids), "tokens,", round(len(v) / len(ids), 3), "bytes/token")

json.dump(meta, open(os.path.join(D, "meta.json"), "w"), indent=1)
