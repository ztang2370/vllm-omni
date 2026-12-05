# Committed H200 production matrix

Runtime: `fbe864bfb1406fa2a1dfb614c981b5460f2bded9`; physical GPUs `0,1` (host alias L20X, confirmed H200).

One deployment per cell, three serial rounds of12; outputs32 text/48 audio cap. Warmup and output samples excluded.

All means are request-weighted, milliseconds. Each row has18 hot and18 overflow requests.

| Prefix | Mode | Requests | Hot TTFT | Overflow TTFT | Mean TTFT | Audio TTFP | E2E |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | local | 36 | 35.80 | 127.29 | 81.54 | 180.45 | 442.28 |
| 4K | mooncake | 36 | 103.63 | 102.98 | 103.31 | 197.83 | 459.32 |
| 4K | two_level | 36 | 33.36 | 115.06 | 74.21 | 165.79 | 426.35 |
| 8K | local | 36 | 75.61 | 245.88 | 160.74 | 322.22 | 592.68 |
| 8K | mooncake | 36 | 191.13 | 192.28 | 191.71 | 348.08 | 615.06 |
| 8K | two_level | 36 | 63.60 | 215.27 | 139.43 | 290.35 | 561.43 |
| 16K | local | 36 | 143.64 | 535.28 | 339.46 | 650.72 | 921.00 |
| 16K | mooncake | 36 | 389.90 | 391.01 | 390.45 | 735.89 | 1005.03 |
| 16K | two_level | 36 | 121.91 | 401.88 | 261.89 | 603.59 | 872.02 |

TTFT P50/P100 across36 requests. E2E/audio P50 only available per12-request round; P100 is maximum across all36.

Per-stage durations unavailable in this SSE path; native KV/HS/joint operation timings are available separately.

## Round variability and tails

| Prefix | Mode | Round | TTFT mean | TTFT P50 | TTFT P100 | E2E mean | E2E P50 | E2E P100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | local | 1 | 82.07 | 83.22 | 132.36 | 442.44 | 448.88 | 491.66 |
| 4K | local | 2 | 80.19 | 80.09 | 128.84 | 438.68 | 439.10 | 495.91 |
| 4K | local | 3 | 82.38 | 81.38 | 134.13 | 445.71 | 440.48 | 538.58 |
| 4K | mooncake | 1 | 102.96 | 101.02 | 113.85 | 458.23 | 457.67 | 473.40 |
| 4K | mooncake | 2 | 103.39 | 102.08 | 110.15 | 461.42 | 458.74 | 496.67 |
| 4K | mooncake | 3 | 103.57 | 102.00 | 108.49 | 458.30 | 457.69 | 465.55 |
| 4K | two_level | 1 | 74.39 | 73.48 | 119.46 | 426.60 | 427.32 | 471.88 |
| 4K | two_level | 2 | 73.78 | 72.86 | 124.45 | 424.92 | 424.19 | 472.29 |
| 4K | two_level | 3 | 74.45 | 73.61 | 122.91 | 427.52 | 426.50 | 477.26 |
| 8K | local | 1 | 160.18 | 159.43 | 250.49 | 594.31 | 634.10 | 688.06 |
| 8K | local | 2 | 162.04 | 160.52 | 252.18 | 594.64 | 591.06 | 735.58 |
| 8K | local | 3 | 160.02 | 158.61 | 248.48 | 589.08 | 592.12 | 695.45 |
| 8K | mooncake | 1 | 194.98 | 193.95 | 203.91 | 623.81 | 619.00 | 656.29 |
| 8K | mooncake | 2 | 185.57 | 184.47 | 194.63 | 608.73 | 599.84 | 694.00 |
| 8K | mooncake | 3 | 194.58 | 190.88 | 238.90 | 612.63 | 609.85 | 660.69 |
| 8K | two_level | 1 | 134.48 | 133.61 | 216.16 | 555.09 | 580.21 | 637.19 |
| 8K | two_level | 2 | 139.43 | 138.55 | 227.19 | 567.49 | 602.59 | 656.88 |
| 8K | two_level | 3 | 144.39 | 143.39 | 228.22 | 561.71 | 558.25 | 650.95 |
| 16K | local | 1 | 339.96 | 338.67 | 561.23 | 922.82 | 919.96 | 1190.82 |
| 16K | local | 2 | 340.18 | 340.02 | 542.41 | 919.86 | 919.12 | 1152.31 |
| 16K | local | 3 | 338.23 | 339.29 | 537.57 | 920.31 | 934.07 | 1151.54 |
| 16K | mooncake | 1 | 384.50 | 380.13 | 406.36 | 948.07 | 946.63 | 966.96 |
| 16K | mooncake | 2 | 393.52 | 395.20 | 408.16 | 1003.84 | 1026.67 | 1060.06 |
| 16K | mooncake | 3 | 393.34 | 390.75 | 402.62 | 1063.19 | 1058.11 | 1101.67 |
| 16K | two_level | 1 | 262.88 | 263.54 | 415.38 | 875.44 | 877.47 | 1017.58 |
| 16K | two_level | 2 | 251.05 | 250.64 | 394.47 | 856.00 | 863.01 | 1005.97 |
| 16K | two_level | 3 | 271.74 | 274.44 | 419.09 | 884.63 | 886.04 | 1033.56 |
