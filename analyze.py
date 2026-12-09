"""Build the summary table + X-ready charts (dark, 1600x900) from results/."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "charts")
os.makedirs(OUT, exist_ok=True)

# dark-mode palette (validated reference categorical slots 1-4) + text inks
SURF, TXT, TXT2, GRID = "#191919", "#efefef", "#9c9c9c", "#333333"
COL = {"pixel": "#e76624", "pixel_ar": "#00a888", "bpe": "#338ced", "byte": "#d28e05"}
NAME = {"pixel": "Pixel (as described)", "pixel_ar": "Pixel, done right", "bpe": "BPE (normal LLM)", "byte": "Byte-level"}
ORDER = ["pixel", "pixel_ar", "bpe", "byte"]
COMPRESSORS = {"gzip -9": 2.818, "bzip2 -9": 2.254, "xz -9e": 2.171}  # same test split, computed locally

plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "text.color": TXT, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.edgecolor": GRID, "font.size": 15,
                     "axes.spines.top": False, "axes.spines.right": False})

fin = {v: json.load(open(os.path.join(R, f"{v}_s0.final.json"))) for v in ORDER
       if os.path.exists(os.path.join(R, f"{v}_s0.final.json"))}
speed = {v: json.load(open(os.path.join(R, f"speed_{v}.final.json"))) for v in ORDER}
curves = {v: [json.loads(l) for l in open(os.path.join(R, f"{v}_s0.jsonl"))] for v in fin}
vs = [v for v in ORDER if v in fin]


def foot(fig, split="test"):
    fig.text(0.01, 0.015, f"enwik8 {split} split · same 10.6M-param Transformer · same compute (150M positions) · RTX 3060 6GB",
             color=TXT2, fontsize=11)


# 1) quality: test BPB, lower is better, with classic compressors as reference lines
fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
y = [fin[v]["test_bpb"] for v in vs]
bars = ax.bar([NAME[v] for v in vs], y, color=[COL[v] for v in vs], width=0.6, edgecolor=SURF, linewidth=2)
for b, val in zip(bars, y):
    ax.text(b.get_x() + b.get_width() / 2, val + 0.03, f"{val:.2f}", ha="center", color=TXT, fontsize=20, weight="bold")
for name, val in COMPRESSORS.items():
    ax.axhline(val, color=TXT2, ls="--", lw=1.2)
    ax.text(len(vs) - 0.45, val + 0.02, name, color=TXT2, fontsize=12, ha="right")
ax.set_ylabel("bits per byte on unseen text  (lower = better)")
ax.set_ylim(0, max(y + list(COMPRESSORS.values())) * 1.15)
ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_title("How well does each model predict text?", loc="left", fontsize=24, weight="bold", pad=20)
foot(fig); fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(os.path.join(OUT, "1_quality.png")); plt.close(fig)

# 2) learning curves vs compute
fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
for v in vs:
    xs = [r["pos_seen"] / 1e6 for r in curves[v]]; ys = [r["val_bpb"] for r in curves[v]]
    ax.plot(xs, ys, color=COL[v], lw=2.5, marker="o", ms=8, markeredgecolor=SURF, markeredgewidth=2)
    nudge = {"pixel_ar": 0.035, "byte": -0.035}.get(v, 0)  # keep the two close end labels apart
    ax.text(xs[-1] + 2, ys[-1] + nudge, NAME[v], color=TXT, fontsize=14, va="center")
ax.set_xlabel("compute spent (millions of positions through the same model)")
ax.set_ylabel("validation bits per byte (lower = better)")
ax.set_xlim(0, 185); ax.yaxis.grid(True, color=GRID, lw=0.8)
ax.set_title("Same compute, very different learning", loc="left", fontsize=24, weight="bold", pad=20)
foot(fig, "validation (1 MB)"); fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(os.path.join(OUT, "2_curves.png")); plt.close(fig)

# 3) speed: the metric in the viral post (tokens/s) vs what matters (bytes of text/s). Two panels, no dual axis.
fig, axs = plt.subplots(1, 2, figsize=(16, 9), dpi=100)
for ax, key, title in [(axs[0], "pos_per_s", "Tokens / s  (what the post reports)"),
                       (axs[1], "bytes_per_s", "Bytes of text / s  (what matters)")]:
    vals = [speed[v][key] / 1e3 for v in ORDER]
    bs = ax.barh([NAME[v] for v in ORDER][::-1], vals[::-1], color=[COL[v] for v in ORDER][::-1], height=0.6,
                 edgecolor=SURF, linewidth=2)
    for b, val in zip(bs, vals[::-1]):
        ax.text(val + max(vals) * 0.02, b.get_y() + b.get_height() / 2, f"{val:.0f}k", va="center", color=TXT, fontsize=16)
    ax.set_xlim(0, max(vals) * 1.25); ax.set_title(title, loc="left", fontsize=17, weight="bold")
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
axs[1].set_yticklabels([])
fig.suptitle("Training speed, same model size, cool GPU", x=0.01, ha="left", fontsize=24, weight="bold")
foot(fig); fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(os.path.join(OUT, "3_speed.png")); plt.close(fig)

# summary table (markdown)
lines = ["| variant | params | test BPB | val BPB | train tok/s | train bytes/s | peak VRAM GB | epochs |",
         "|---|---|---|---|---|---|---|---|"]
for v in ORDER:
    f, s = fin.get(v), speed[v]
    lines.append(f"| {NAME[v]} | {(f or s)['params']/1e6:.2f}M | {f['test_bpb']:.3f} | {f['val_bpb']:.3f} | "
                 if f else f"| {NAME[v]} | {s['params']/1e6:.2f}M | - | - | ")
    lines[-1] += f"{s['pos_per_s']/1e3:.0f}k | {s['bytes_per_s']/1e3:.0f}k | {s['peak_vram_gb']:.2f} | " + \
                 (f"{f['epochs']:.2f} |" if f else "- |")
for n, val in COMPRESSORS.items():
    lines.append(f"| {n} (no training) | - | {val:.3f} | - | - | - | - | - |")
open(os.path.join(ROOT, "results", "summary.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
