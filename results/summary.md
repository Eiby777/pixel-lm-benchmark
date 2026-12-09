| variant | params | test BPB | val BPB | train tok/s | train bytes/s | peak VRAM GB | epochs |
|---|---|---|---|---|---|---|---|
| Pixel (as described) | 11.05M | 2.414 | 2.457 | 138k | 414k | 1.81 | 5.00 |
| Pixel, done right | 12.09M | 1.468 | 1.491 | 124k | 373k | 1.93 | 5.00 |
| BPE (normal LLM) | 13.89M | 1.284 | 1.288 | 116k | 374k | 1.41 | 5.37 |
| Byte-level | 11.12M | 1.421 | 1.456 | 175k | 175k | 3.56 | 1.67 |
| gzip -9 (no training) | - | 2.818 | - | - | - | - | - |
| bzip2 -9 (no training) | - | 2.254 | - | - | - | - | - |
| xz -9e (no training) | - | 2.171 | - | - | - | - | - |
