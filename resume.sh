#!/bin/bash
# Resume the main benchmark after a shutdown: skips finished variants, resumes a half-done one from its .ckpt.
cd "$(dirname "$0")"
for v in pixel pixel_ar bpe byte; do
  if [ -f results/${v}_s0.final.json ]; then echo "skip $v (done)"; continue; fi
  python3 -u train.py --variant $v --mpositions 150 --seed 0 --tag ${v}_s0 >> results/${v}_s0.log 2>&1
done
echo ALLDONE
