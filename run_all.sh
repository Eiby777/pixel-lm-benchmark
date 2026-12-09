#!/bin/bash
# 1) Speed test: each variant on a cool GPU (<=70C; this laptop idles at ~65C), 6M positions, used only for throughput numbers.
# 2) Main benchmark: equal COMPUTE budget (150M positions through the same 10.6M-param trunk), seed 0.
cd "$(dirname "$0")"
cool() { while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -gt 70 ]; do sleep 10; done; }
for v in byte bpe pixel pixel_ar; do
  cool
  python3 -u train.py --variant $v --mpositions 6 --evals 1 --tag speed_$v > results/speed_$v.log 2>&1
done
for v in pixel pixel_ar bpe byte; do
  cool
  python3 -u train.py --variant $v --mpositions 150 --seed 0 --tag ${v}_s0 > results/${v}_s0.log 2>&1
done
echo ALLDONE
