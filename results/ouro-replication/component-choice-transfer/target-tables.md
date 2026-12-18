# Linear transfer: target-domain test

Macro mean over target's benchmarks and 2 seeds × 3 loop training recipes. Accuracy, %.

## aqua → arc

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| supervised_target_dev | 1 | 50.70 | 50.92 | 50.73 | — |
| supervised_target_dev | 2 | 81.85 | 80.57 | 80.49 | — |
| supervised_target_dev | 3 | 86.15 | 86.76 | 86.02 | -20.9% |
| supervised_target_dev | 4 | 87.04 | 87.87 | 87.04 | 0.0% |
| teacher_kl_hidden | 1 | 50.70 | 50.92 | 52.36 | — |
| teacher_kl_hidden | 2 | 81.85 | 80.57 | 80.79 | — |
| teacher_kl_hidden | 3 | 86.15 | 86.76 | 86.09 | -9.3% |
| teacher_kl_hidden | 4 | 87.04 | 87.87 | 86.43 | -74.1% |
| teacher_kl_logits | 1 | 50.70 | 50.92 | 51.86 | — |
| teacher_kl_logits | 2 | 81.85 | 80.57 | 81.16 | — |
| teacher_kl_logits | 3 | 86.15 | 86.76 | 85.72 | -69.8% |
| teacher_kl_logits | 4 | 87.04 | 87.87 | 86.90 | -17.2% |

## aqua → medqa

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| supervised_target_dev | 1 | 34.24 | 33.94 | 32.12 | — |
| supervised_target_dev | 2 | 49.29 | 51.02 | 48.39 | -52.1% |
| supervised_target_dev | 3 | 55.23 | 58.82 | 55.23 | 0.0% |
| supervised_target_dev | 4 | 56.34 | 60.39 | 55.71 | -15.6% |
| teacher_kl_hidden | 1 | 34.24 | 33.94 | 32.64 | — |
| teacher_kl_hidden | 2 | 49.29 | 51.02 | 47.00 | -132.4% |
| teacher_kl_hidden | 3 | 55.23 | 58.82 | 52.92 | -64.7% |
| teacher_kl_hidden | 4 | 56.34 | 60.39 | 54.05 | -56.5% |
| teacher_kl_logits | 1 | 34.24 | 33.94 | 32.73 | — |
| teacher_kl_logits | 2 | 49.29 | 51.02 | 48.36 | -53.5% |
| teacher_kl_logits | 3 | 55.23 | 58.82 | 54.45 | -22.0% |
| teacher_kl_logits | 4 | 56.34 | 60.39 | 55.12 | -30.1% |

## aqua → mixed

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| supervised_target_dev | 1 | 34.37 | 34.00 | 34.86 | — |
| supervised_target_dev | 2 | 54.60 | 54.67 | 54.82 | — |
| supervised_target_dev | 3 | 62.83 | 62.70 | 62.57 | — |
| supervised_target_dev | 4 | 64.28 | 64.33 | 64.12 | — |
| teacher_kl_hidden | 1 | 34.37 | 34.00 | 33.27 | — |
| teacher_kl_hidden | 2 | 54.60 | 54.67 | 53.91 | — |
| teacher_kl_hidden | 3 | 62.83 | 62.70 | 61.55 | — |
| teacher_kl_hidden | 4 | 64.28 | 64.33 | 62.60 | — |
| teacher_kl_logits | 1 | 34.37 | 34.00 | 33.50 | — |
| teacher_kl_logits | 2 | 54.60 | 54.67 | 54.57 | — |
| teacher_kl_logits | 3 | 62.83 | 62.70 | 62.11 | — |
| teacher_kl_logits | 4 | 64.28 | 64.33 | 63.44 | — |

## arc → aqua

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| supervised_target_dev | 1 | 26.42 | 26.34 | 25.02 | — |
| supervised_target_dev | 2 | 45.05 | 46.28 | 44.01 | -85.2% |
| supervised_target_dev | 3 | 56.43 | 58.77 | 53.98 | -105.2% |
| supervised_target_dev | 4 | 59.38 | 60.84 | 56.81 | -176.9% |
| teacher_kl_hidden | 1 | 26.42 | 26.34 | 26.19 | — |
| teacher_kl_hidden | 2 | 45.05 | 46.28 | 43.49 | -128.3% |
| teacher_kl_hidden | 3 | 56.43 | 58.77 | 54.60 | -78.4% |
| teacher_kl_hidden | 4 | 59.38 | 60.84 | 56.79 | -178.4% |
| teacher_kl_logits | 1 | 26.42 | 26.34 | 25.04 | — |
| teacher_kl_logits | 2 | 45.05 | 46.28 | 45.06 | 0.8% |
| teacher_kl_logits | 3 | 56.43 | 58.77 | 57.13 | 30.1% |
| teacher_kl_logits | 4 | 59.38 | 60.84 | 58.81 | -39.0% |

## arc → medqa

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| supervised_target_dev | 1 | 36.09 | 33.94 | 31.61 | — |
| supervised_target_dev | 2 | 49.92 | 51.02 | 44.60 | -483.5% |
| supervised_target_dev | 3 | 56.03 | 58.82 | 46.97 | -325.3% |
| supervised_target_dev | 4 | 57.00 | 60.39 | 47.63 | -277.1% |
| teacher_kl_hidden | 1 | 36.09 | 33.94 | 32.71 | — |
| teacher_kl_hidden | 2 | 49.92 | 51.02 | 47.27 | -240.3% |
| teacher_kl_hidden | 3 | 56.03 | 58.82 | 53.04 | -107.5% |
| teacher_kl_hidden | 4 | 57.00 | 60.39 | 54.20 | -82.9% |
| teacher_kl_logits | 1 | 36.09 | 33.94 | 32.34 | — |
| teacher_kl_logits | 2 | 49.92 | 51.02 | 49.01 | -82.2% |
| teacher_kl_logits | 3 | 56.03 | 58.82 | 54.83 | -43.0% |
| teacher_kl_logits | 4 | 57.00 | 60.39 | 56.56 | -13.1% |

## arc → mixed

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| supervised_target_dev | 1 | 35.19 | 34.00 | 35.07 | — |
| supervised_target_dev | 2 | 54.10 | 54.67 | 51.82 | -405.4% |
| supervised_target_dev | 3 | 62.34 | 62.70 | 60.10 | — |
| supervised_target_dev | 4 | 64.13 | 64.33 | 61.34 | — |
| teacher_kl_hidden | 1 | 35.19 | 34.00 | 33.35 | — |
| teacher_kl_hidden | 2 | 54.10 | 54.67 | 52.64 | -260.1% |
| teacher_kl_hidden | 3 | 62.34 | 62.70 | 59.61 | — |
| teacher_kl_hidden | 4 | 64.13 | 64.33 | 61.71 | — |
| teacher_kl_logits | 1 | 35.19 | 34.00 | 32.88 | — |
| teacher_kl_logits | 2 | 54.10 | 54.67 | 54.25 | 25.2% |
| teacher_kl_logits | 3 | 62.34 | 62.70 | 62.01 | — |
| teacher_kl_logits | 4 | 64.13 | 64.33 | 63.33 | — |

## medqa → aqua

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| supervised_target_dev | 1 | 27.21 | 26.34 | 27.21 | — |
| supervised_target_dev | 2 | 45.66 | 46.28 | 45.66 | 0.0% |
| supervised_target_dev | 3 | 56.14 | 58.77 | 52.71 | -130.8% |
| supervised_target_dev | 4 | 58.90 | 60.84 | 58.42 | -25.3% |
| teacher_kl_hidden | 1 | 27.21 | 26.34 | 26.11 | — |
| teacher_kl_hidden | 2 | 45.66 | 46.28 | 44.65 | -164.1% |
| teacher_kl_hidden | 3 | 56.14 | 58.77 | 55.69 | -17.4% |
| teacher_kl_hidden | 4 | 58.90 | 60.84 | 58.00 | -47.0% |
| teacher_kl_logits | 1 | 27.21 | 26.34 | 26.66 | — |
| teacher_kl_logits | 2 | 45.66 | 46.28 | 44.90 | -123.4% |
| teacher_kl_logits | 3 | 56.14 | 58.77 | 55.70 | -16.9% |
| teacher_kl_logits | 4 | 58.90 | 60.84 | 58.70 | -10.5% |

## medqa → arc

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| supervised_target_dev | 1 | 49.53 | 50.92 | 49.03 | -35.7% |
| supervised_target_dev | 2 | 81.88 | 80.57 | 81.98 | — |
| supervised_target_dev | 3 | 87.76 | 86.76 | 86.76 | — |
| supervised_target_dev | 4 | 88.85 | 87.87 | 87.67 | — |
| teacher_kl_hidden | 1 | 49.53 | 50.92 | 53.47 | 282.7% |
| teacher_kl_hidden | 2 | 81.88 | 80.57 | 82.17 | — |
| teacher_kl_hidden | 3 | 87.76 | 86.76 | 87.41 | — |
| teacher_kl_hidden | 4 | 88.85 | 87.87 | 88.62 | — |
| teacher_kl_logits | 1 | 49.53 | 50.92 | 52.35 | 202.0% |
| teacher_kl_logits | 2 | 81.88 | 80.57 | 82.27 | — |
| teacher_kl_logits | 3 | 87.76 | 86.76 | 87.77 | — |
| teacher_kl_logits | 4 | 88.85 | 87.87 | 88.82 | — |

## medqa → mixed

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| supervised_target_dev | 1 | 34.37 | 34.00 | 34.37 | — |
| supervised_target_dev | 2 | 55.05 | 54.67 | 55.48 | — |
| supervised_target_dev | 3 | 63.54 | 62.70 | 63.00 | — |
| supervised_target_dev | 4 | 65.49 | 64.33 | 65.30 | — |
| teacher_kl_hidden | 1 | 34.37 | 34.00 | 34.18 | — |
| teacher_kl_hidden | 2 | 55.05 | 54.67 | 54.16 | — |
| teacher_kl_hidden | 3 | 63.54 | 62.70 | 62.73 | — |
| teacher_kl_hidden | 4 | 65.49 | 64.33 | 64.38 | — |
| teacher_kl_logits | 1 | 34.37 | 34.00 | 34.21 | — |
| teacher_kl_logits | 2 | 55.05 | 54.67 | 54.83 | — |
| teacher_kl_logits | 3 | 63.54 | 62.70 | 63.13 | — |
| teacher_kl_logits | 4 | 65.49 | 64.33 | 64.87 | — |

## mixed → aqua

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| supervised_target_dev | 1 | 25.83 | 26.34 | 25.83 | 0.0% |
| supervised_target_dev | 2 | 44.67 | 46.28 | 43.74 | -58.2% |
| supervised_target_dev | 3 | 56.36 | 58.77 | 55.60 | -31.7% |
| supervised_target_dev | 4 | 59.13 | 60.84 | 58.72 | -24.0% |
| teacher_kl_hidden | 1 | 25.83 | 26.34 | 26.27 | 85.0% |
| teacher_kl_hidden | 2 | 44.67 | 46.28 | 44.16 | -32.1% |
| teacher_kl_hidden | 3 | 56.36 | 58.77 | 56.41 | 2.0% |
| teacher_kl_hidden | 4 | 59.13 | 60.84 | 58.83 | -17.8% |
| teacher_kl_logits | 1 | 25.83 | 26.34 | 25.60 | -43.9% |
| teacher_kl_logits | 2 | 44.67 | 46.28 | 45.25 | 36.2% |
| teacher_kl_logits | 3 | 56.36 | 58.77 | 56.87 | 21.1% |
| teacher_kl_logits | 4 | 59.13 | 60.84 | 58.95 | -10.8% |

## mixed → arc

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| supervised_target_dev | 1 | 50.28 | 50.92 | 49.80 | -75.6% |
| supervised_target_dev | 2 | 82.84 | 80.57 | 81.67 | — |
| supervised_target_dev | 3 | 88.37 | 86.76 | 88.37 | — |
| supervised_target_dev | 4 | 89.33 | 87.87 | 89.22 | — |
| teacher_kl_hidden | 1 | 50.28 | 50.92 | 52.65 | 368.9% |
| teacher_kl_hidden | 2 | 82.84 | 80.57 | 81.67 | — |
| teacher_kl_hidden | 3 | 88.37 | 86.76 | 88.01 | — |
| teacher_kl_hidden | 4 | 89.33 | 87.87 | 89.35 | — |
| teacher_kl_logits | 1 | 50.28 | 50.92 | 52.36 | 324.4% |
| teacher_kl_logits | 2 | 82.84 | 80.57 | 82.66 | — |
| teacher_kl_logits | 3 | 88.37 | 86.76 | 88.21 | — |
| teacher_kl_logits | 4 | 89.33 | 87.87 | 89.43 | — |

## mixed → medqa

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| supervised_target_dev | 1 | 34.02 | 33.94 | 31.89 | — |
| supervised_target_dev | 2 | 50.57 | 51.02 | 49.56 | — |
| supervised_target_dev | 3 | 56.20 | 58.82 | 54.87 | -51.0% |
| supervised_target_dev | 4 | 57.03 | 60.39 | 54.20 | -84.5% |
| teacher_kl_hidden | 1 | 34.02 | 33.94 | 32.94 | — |
| teacher_kl_hidden | 2 | 50.57 | 51.02 | 47.33 | — |
| teacher_kl_hidden | 3 | 56.20 | 58.82 | 53.34 | -109.3% |
| teacher_kl_hidden | 4 | 57.03 | 60.39 | 55.10 | -57.7% |
| teacher_kl_logits | 1 | 34.02 | 33.94 | 31.72 | — |
| teacher_kl_logits | 2 | 50.57 | 51.02 | 48.31 | — |
| teacher_kl_logits | 3 | 56.20 | 58.82 | 55.86 | -12.9% |
| teacher_kl_logits | 4 | 57.03 | 60.39 | 57.42 | 11.6% |
