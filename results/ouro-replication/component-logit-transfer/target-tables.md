# Linear transfer: target-domain test

Macro mean over target's benchmarks and 2 seeds × 3 loop training recipes. Accuracy, %.

## aqua → arc

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| hidden_to_logits | 1 | 50.70 | 50.92 | 52.65 | — |
| hidden_to_logits | 2 | 81.85 | 80.57 | 81.53 | — |
| hidden_to_logits | 3 | 86.15 | 86.76 | 85.99 | -25.6% |
| hidden_to_logits | 4 | 87.04 | 87.87 | 86.87 | -20.7% |
| hidden_to_logits_target_dev | 1 | 50.70 | 50.92 | 52.36 | — |
| hidden_to_logits_target_dev | 2 | 81.85 | 80.57 | 81.37 | — |
| hidden_to_logits_target_dev | 3 | 86.15 | 86.76 | 85.64 | -83.7% |
| hidden_to_logits_target_dev | 4 | 87.04 | 87.87 | 86.83 | -25.9% |
| logits_affine | 1 | 50.70 | 50.92 | 52.15 | — |
| logits_affine | 2 | 81.85 | 80.57 | 81.16 | — |
| logits_affine | 3 | 86.15 | 86.76 | 85.96 | -30.2% |
| logits_affine | 4 | 87.04 | 87.87 | 86.89 | -19.0% |

## aqua → medqa

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| hidden_to_logits | 1 | 34.24 | 33.94 | 32.51 | — |
| hidden_to_logits | 2 | 49.29 | 51.02 | 47.30 | -115.2% |
| hidden_to_logits | 3 | 55.23 | 58.82 | 53.66 | -43.8% |
| hidden_to_logits | 4 | 56.34 | 60.39 | 54.99 | -33.2% |
| hidden_to_logits_target_dev | 1 | 34.24 | 33.94 | 31.59 | — |
| hidden_to_logits_target_dev | 2 | 49.29 | 51.02 | 47.92 | -79.0% |
| hidden_to_logits_target_dev | 3 | 55.23 | 58.82 | 54.14 | -30.5% |
| hidden_to_logits_target_dev | 4 | 56.34 | 60.39 | 54.55 | -44.2% |
| logits_affine | 1 | 34.24 | 33.94 | 32.62 | — |
| logits_affine | 2 | 49.29 | 51.02 | 47.88 | -81.5% |
| logits_affine | 3 | 55.23 | 58.82 | 53.87 | -38.2% |
| logits_affine | 4 | 56.34 | 60.39 | 55.14 | -29.7% |

## aqua → mixed

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| hidden_to_logits | 1 | 34.37 | 34.00 | 33.69 | — |
| hidden_to_logits | 2 | 54.60 | 54.67 | 54.38 | — |
| hidden_to_logits | 3 | 62.83 | 62.70 | 61.68 | — |
| hidden_to_logits | 4 | 64.28 | 64.33 | 63.40 | — |
| logits_affine | 1 | 34.37 | 34.00 | 33.88 | — |
| logits_affine | 2 | 54.60 | 54.67 | 54.69 | — |
| logits_affine | 3 | 62.83 | 62.70 | 62.24 | — |
| logits_affine | 4 | 64.28 | 64.33 | 63.79 | — |

## arc → aqua

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| hidden_to_logits | 1 | 26.42 | 26.34 | 26.09 | — |
| hidden_to_logits | 2 | 45.05 | 46.28 | 44.46 | -48.5% |
| hidden_to_logits | 3 | 56.43 | 58.77 | 55.40 | -44.3% |
| hidden_to_logits | 4 | 59.38 | 60.84 | 57.64 | -119.9% |
| hidden_to_logits_target_dev | 1 | 26.42 | 26.34 | 26.13 | — |
| hidden_to_logits_target_dev | 2 | 45.05 | 46.28 | 45.17 | 9.7% |
| hidden_to_logits_target_dev | 3 | 56.43 | 58.77 | 55.67 | -32.7% |
| hidden_to_logits_target_dev | 4 | 59.38 | 60.84 | 57.83 | -106.3% |
| logits_affine | 1 | 26.42 | 26.34 | 24.94 | — |
| logits_affine | 2 | 45.05 | 46.28 | 43.97 | -88.4% |
| logits_affine | 3 | 56.43 | 58.77 | 56.71 | 11.7% |
| logits_affine | 4 | 59.38 | 60.84 | 58.91 | -32.4% |

## arc → medqa

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| hidden_to_logits | 1 | 36.09 | 33.94 | 32.17 | — |
| hidden_to_logits | 2 | 49.92 | 51.02 | 47.30 | -237.6% |
| hidden_to_logits | 3 | 56.03 | 58.82 | 53.74 | -82.4% |
| hidden_to_logits | 4 | 57.00 | 60.39 | 55.25 | -52.0% |
| hidden_to_logits_target_dev | 1 | 36.09 | 33.94 | 32.71 | — |
| hidden_to_logits_target_dev | 2 | 49.92 | 51.02 | 46.26 | -332.4% |
| hidden_to_logits_target_dev | 3 | 56.03 | 58.82 | 53.05 | -106.8% |
| hidden_to_logits_target_dev | 4 | 57.00 | 60.39 | 54.87 | -63.2% |
| logits_affine | 1 | 36.09 | 33.94 | 32.15 | — |
| logits_affine | 2 | 49.92 | 51.02 | 48.50 | -128.4% |
| logits_affine | 3 | 56.03 | 58.82 | 54.87 | -41.8% |
| logits_affine | 4 | 57.00 | 60.39 | 56.21 | -23.4% |

## arc → mixed

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| hidden_to_logits | 1 | 35.19 | 34.00 | 33.51 | — |
| hidden_to_logits | 2 | 54.10 | 54.67 | 53.68 | -75.9% |
| hidden_to_logits | 3 | 62.34 | 62.70 | 60.83 | — |
| hidden_to_logits | 4 | 64.13 | 64.33 | 62.21 | — |
| logits_affine | 1 | 35.19 | 34.00 | 33.35 | — |
| logits_affine | 2 | 54.10 | 54.67 | 54.06 | -8.5% |
| logits_affine | 3 | 62.34 | 62.70 | 62.19 | — |
| logits_affine | 4 | 64.13 | 64.33 | 63.56 | — |

## medqa → aqua

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| hidden_to_logits | 1 | 27.21 | 26.34 | 26.63 | — |
| hidden_to_logits | 2 | 45.66 | 46.28 | 44.65 | -164.4% |
| hidden_to_logits | 3 | 56.14 | 58.77 | 56.05 | -3.5% |
| hidden_to_logits | 4 | 58.90 | 60.84 | 58.24 | -34.2% |
| hidden_to_logits_target_dev | 1 | 27.21 | 26.34 | 26.88 | — |
| hidden_to_logits_target_dev | 2 | 45.66 | 46.28 | 44.90 | -123.5% |
| hidden_to_logits_target_dev | 3 | 56.14 | 58.77 | 55.99 | -5.7% |
| hidden_to_logits_target_dev | 4 | 58.90 | 60.84 | 58.65 | -12.9% |
| logits_affine | 1 | 27.21 | 26.34 | 26.43 | — |
| logits_affine | 2 | 45.66 | 46.28 | 44.47 | -192.9% |
| logits_affine | 3 | 56.14 | 58.77 | 55.66 | -18.5% |
| logits_affine | 4 | 58.90 | 60.84 | 58.34 | -29.0% |

## medqa → arc

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| hidden_to_logits | 1 | 49.53 | 50.92 | 53.27 | 268.4% |
| hidden_to_logits | 2 | 81.88 | 80.57 | 82.45 | — |
| hidden_to_logits | 3 | 87.76 | 86.76 | 87.64 | — |
| hidden_to_logits | 4 | 88.85 | 87.87 | 88.79 | — |
| hidden_to_logits_target_dev | 1 | 49.53 | 50.92 | 52.70 | 227.6% |
| hidden_to_logits_target_dev | 2 | 81.88 | 80.57 | 82.48 | — |
| hidden_to_logits_target_dev | 3 | 87.76 | 86.76 | 87.86 | — |
| hidden_to_logits_target_dev | 4 | 88.85 | 87.87 | 88.98 | — |
| logits_affine | 1 | 49.53 | 50.92 | 52.36 | 203.1% |
| logits_affine | 2 | 81.88 | 80.57 | 82.42 | — |
| logits_affine | 3 | 87.76 | 86.76 | 87.80 | — |
| logits_affine | 4 | 88.85 | 87.87 | 88.54 | — |

## medqa → mixed

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| hidden_to_logits | 1 | 34.37 | 34.00 | 34.56 | — |
| hidden_to_logits | 2 | 55.05 | 54.67 | 55.28 | — |
| hidden_to_logits | 3 | 63.54 | 62.70 | 63.20 | — |
| hidden_to_logits | 4 | 65.49 | 64.33 | 64.71 | — |
| logits_affine | 1 | 34.37 | 34.00 | 34.54 | — |
| logits_affine | 2 | 55.05 | 54.67 | 54.91 | — |
| logits_affine | 3 | 63.54 | 62.70 | 63.01 | — |
| logits_affine | 4 | 65.49 | 64.33 | 64.64 | — |

## mixed → aqua

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| hidden_to_logits | 1 | 25.83 | 26.34 | 26.22 | 76.6% |
| hidden_to_logits | 2 | 44.67 | 46.28 | 44.81 | 8.4% |
| hidden_to_logits | 3 | 56.36 | 58.77 | 56.04 | -13.5% |
| hidden_to_logits | 4 | 59.13 | 60.84 | 59.03 | -6.0% |
| hidden_to_logits_target_dev | 1 | 25.83 | 26.34 | 26.07 | 47.6% |
| hidden_to_logits_target_dev | 2 | 44.67 | 46.28 | 45.37 | 43.2% |
| hidden_to_logits_target_dev | 3 | 56.36 | 58.77 | 56.79 | 17.7% |
| hidden_to_logits_target_dev | 4 | 59.13 | 60.84 | 59.57 | 25.9% |
| logits_affine | 1 | 25.83 | 26.34 | 25.67 | -30.9% |
| logits_affine | 2 | 44.67 | 46.28 | 44.27 | -25.3% |
| logits_affine | 3 | 56.36 | 58.77 | 56.10 | -11.0% |
| logits_affine | 4 | 59.13 | 60.84 | 58.46 | -39.4% |

## mixed → arc

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| hidden_to_logits | 1 | 50.28 | 50.92 | 52.32 | 317.8% |
| hidden_to_logits | 2 | 82.84 | 80.57 | 82.01 | — |
| hidden_to_logits | 3 | 88.37 | 86.76 | 87.90 | — |
| hidden_to_logits | 4 | 89.33 | 87.87 | 89.22 | — |
| hidden_to_logits_target_dev | 1 | 50.28 | 50.92 | 52.53 | 351.1% |
| hidden_to_logits_target_dev | 2 | 82.84 | 80.57 | 82.35 | — |
| hidden_to_logits_target_dev | 3 | 88.37 | 86.76 | 88.13 | — |
| hidden_to_logits_target_dev | 4 | 89.33 | 87.87 | 89.21 | — |
| logits_affine | 1 | 50.28 | 50.92 | 52.40 | 331.1% |
| logits_affine | 2 | 82.84 | 80.57 | 82.45 | — |
| logits_affine | 3 | 88.37 | 86.76 | 88.32 | — |
| logits_affine | 4 | 89.33 | 87.87 | 89.38 | — |

## mixed → medqa

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| hidden_to_logits | 1 | 34.02 | 33.94 | 32.27 | — |
| hidden_to_logits | 2 | 50.57 | 51.02 | 47.58 | — |
| hidden_to_logits | 3 | 56.20 | 58.82 | 54.26 | -74.1% |
| hidden_to_logits | 4 | 57.03 | 60.39 | 55.78 | -37.4% |
| hidden_to_logits_target_dev | 1 | 34.02 | 33.94 | 33.26 | — |
| hidden_to_logits_target_dev | 2 | 50.57 | 51.02 | 48.98 | — |
| hidden_to_logits_target_dev | 3 | 56.20 | 58.82 | 54.78 | -54.3% |
| hidden_to_logits_target_dev | 4 | 57.03 | 60.39 | 56.78 | -7.4% |
| logits_affine | 1 | 34.02 | 33.94 | 31.32 | — |
| logits_affine | 2 | 50.57 | 51.02 | 47.61 | — |
| logits_affine | 3 | 56.20 | 58.82 | 54.71 | -57.0% |
| logits_affine | 4 | 57.03 | 60.39 | 56.44 | -17.7% |
