# Does "Pixel" (tokenizer-free, UTF-8 bytes as RGB triplets) beat a normal LLM? A compute-matched test

**Short answer:** no. At equal compute, the method as described predicts text worse than bzip2.
Grouping 3 bytes per position does work when it is done properly, but a normal BPE tokenizer still wins.
The "8× to 37× faster" figures come from comparing tokens/s across different model sizes and different units.

![Test bits per byte for each variant](charts/1_quality.png)

## The claim
Viral posts (Dec 2026) describe "Pixel": UTF-8 bytes are grouped into RGB triplets (3 bytes per position) and a
small causal Transformer is trained directly on those pixel values, with no BPE. Reported numbers: ~80k tokens/s
on a GTX 1660 Super, and up to ~2.98M tokens/s for a 4.7M-param variant, versus ~26k tokens/s for a "normal 71M LLM".
No code or quality metric (loss, perplexity, bits per byte) was published with those numbers.

## Setup
- **Data:** enwik8 (100 MB of Wikipedia XML; SHA1 57b8363b…), standard 90/5/5 MB split. Every model is scored on
  the same raw test bytes.
- **Metric:** bits per byte (BPB), the only fair metric across tokenizations: total negative log-likelihood of the
  test text divided by its size in bytes. Lower is better.
- **Model:** the same causal Transformer trunk for every variant: 6 layers, d=384, 6 heads, 10.63M trunk params,
  1024 bytes of context, batch 32, AdamW lr 1e-3 with cosine decay, bf16.
- **Budget:** equal compute, meaning 150M sequence positions through the same trunk for every variant. This is not a
  wall-clock budget, because the laptop GPU (RTX 3060 Laptop, 6 GB) thermally throttles at ~89 °C.
- **Speed:** measured in separate short runs on a cool GPU.
- **Compressor baselines:** Python's `gzip` (level 9), `bz2` (level 9) and `lzma` (preset 9 extreme) on the same
  5 MB test split.

| Variant | One position = | Input | Output |
|---|---|---|---|
| **Pixel (as described)** | 3 bytes (RGB triplet) | raw values / 255 → Linear(3→d) | 3 independent 256-way softmaxes |
| **Pixel, done right** | 3 bytes | per-channel byte embeddings | the 3 bytes predicted autoregressively (R, G\|R, B\|R,G) |
| **BPE (normal LLM)** | 1 BPE token (vocab 8192, ~3.2 bytes) | embedding | tied softmax |
| **Byte-level** | 1 byte | embedding | 256-way softmax |

## Results

| Variant | Params | **Test BPB** | Train tokens/s | **Train bytes of text/s** | Peak VRAM | Epochs |
|---|---|---|---|---|---|---|
| Pixel (as described) | 11.05M | **2.414** | 138k | 414k | 1.81 GB | 5.00 |
| Pixel, done right | 12.09M | **1.468** | 124k | 373k | 1.93 GB | 5.00 |
| BPE (normal LLM) | 13.89M | **1.284** | 116k | 374k | 1.41 GB | 5.37 |
| Byte-level | 11.12M | **1.421** | 175k | 175k | 3.56 GB | 1.67 |
| gzip -9 (no training) | — | 2.818 | — | — | — | — |
| bzip2 -9 (no training) | — | 2.254 | — | — | — | — |
| xz -9e (no training) | — | 2.171 | — | — | — | — |

![Validation bits per byte over training](charts/2_curves.png)

![Training speed in tokens/s and in bytes of text/s](charts/3_speed.png)

Speed comes from short runs on a cool GPU (`results/speed_*`). The long runs throttled, so their wall-clock times
are not comparable and are not used for speed.

### Findings
1. **The speed is a change of units.** One Pixel position holds 3 bytes, and one BPE token holds ~3.2 bytes on
   this data. In bytes of text per second, Pixel is only ~1.1× faster than BPE. By the post's own metric
   (tokens/s), the "fastest" model would be plain byte-level (175k/s), which shows that tokens/s cannot compare
   models that tokenize differently. The viral table also compares a 71M model against 4.7M to 48M models.
2. **The method as described learns poorly: 2.41 BPB, worse than bzip2 and xz** (and those compressors never saw
   the 90 MB of training data). Two design choices explain it:
   - Bytes go in as numbers (value/255), so "a" (97) and "b" (98) look almost the same to the model.
   - The 3 bytes of a triplet are predicted independently, so the second byte does not know the first.
3. **Grouping 3 bytes is fine when it is done properly.** With embeddings and autoregressive bytes, the same
   grouping reaches 1.47 BPB at the same speed. This idea already exists in the literature (MegaByte, BLT).
4. **BPE still wins.** At equal compute and nearly equal bytes/s, BPE reaches 1.28 BPB, about 13% better than the
   best tokenizer-free variant.

### Text samples (same prompt, temperature 0.8)
- **Pixel (as described):** `Dnmootets whotheo cleriing ln 'tmagle of musulllinge is &nt;br&gt; rimarn hoes…`
- **Pixel, done right:** `This hypothesis is processed through a form of being a higher edge between man and a particular clause…`
- **BPE:** `The map '''X''' of the atom is a [[set]] in '''R''' is a group linear from that of two points…`
- **Byte-level:** `Temperate has one caused a cause of economic economic devices that make it economic approaches…`

Full samples: `results/*_s0.sample.json`.

## Limitations (read before quoting)
- **Not the author's code.** No code was published, so "Pixel (as described)" is my reconstruction from the posts:
  pixel values fed in directly, triplets predicted. If the original uses embeddings or predicts bytes in order,
  it is closer to "Pixel, done right", which this test also covers.
- **One seed per variant.** The gap between Pixel (2.41) and the rest is far beyond seed noise. The gap between
  "Pixel, done right" (1.47) and byte-level (1.42) is small and would need more seeds before calling a winner.
- **Small scale.** 11M params, 150M positions, English Wikipedia XML only. Rankings can change at 1B+ params or
  on other languages, where tokenizer-free models have a known advantage.
- **Hyperparameters were not tuned per variant.** All variants share one learning-rate setting.
- **Compute is matched per position, not per exact FLOP.** Byte-level pays more attention FLOPs (1024 positions vs
  ~340), and BPE pays for a larger softmax. Both differences slightly favor those two baselines.
- **Unequal data exposure.** At equal compute, the 3-byte variants and BPE see ~5 epochs of the training data,
  while byte-level sees 1.67.

## Reproduce
Requirements: Python 3.12, PyTorch 2.x with CUDA, `numpy`, `tokenizers`, `matplotlib`. Any GPU with 4 GB or more
should work.

```
mkdir -p data && curl -L http://mattmahoney.net/dc/enwik8.zip -o data/enwik8.zip && unzip data/enwik8.zip -d data
python3 prepare.py                 # splits + BPE tokenizer (~1 min)
./run_all.sh                       # speed tests + 4 compute-matched runs (~3-4 h on a 6 GB laptop GPU)
./resume.sh                        # only if interrupted: resumes from checkpoints saved every 3 minutes
python3 sample.py pixel pixel_s0   # text sample (needs results/pixel_s0.pt)
python3 analyze.py                 # results/summary.md + charts/
```

The trained weights (`*_s0.pt`) are attached to the GitHub release. Put them in `results/` to run `sample.py`
without training.

## Files
| File | What it does |
|---|---|
| `prepare.py` | enwik8 splits, BPE tokenizer trained on the train split only, lossless round-trip check |
| `train.py` | the four variants, compute-budgeted training, exact BPB evaluation, checkpoint/resume |
| `sample.py` | text generation from a trained model, using the same model code as `train.py` |
| `analyze.py` | summary table and charts |
| `results/` | per-run logs (`.jsonl` learning curves, `.final.json` final metrics, `.sample.json` samples) |
