# Linear transfer: target-domain test

Macro mean over target's benchmarks and included training runs. Accuracy, %.

## aqua → arc

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_hidden_large | 1 | 52.94 | 50.26 | 54.52 | — |
| affine_hidden_large | 2 | 82.38 | 81.40 | 81.06 | — |
| affine_hidden_large | 3 | 86.73 | 86.90 | 86.69 | — |
| affine_hidden_large | 4 | 87.63 | 87.88 | 87.84 | — |
| letter_ridge_large | 1 | 52.94 | 50.26 | 54.69 | — |
| letter_ridge_large | 2 | 82.38 | 81.40 | 81.36 | — |
| letter_ridge_large | 3 | 86.73 | 86.90 | 86.56 | — |
| letter_ridge_large | 4 | 87.63 | 87.88 | 87.54 | — |
| scalar_large | 1 | 52.94 | 50.26 | 51.92 | — |
| scalar_large | 2 | 82.38 | 81.40 | 82.30 | — |
| scalar_large | 3 | 86.73 | 86.90 | 86.56 | — |
| scalar_large | 4 | 87.63 | 87.88 | 87.76 | — |
| supervised_ce_large | 1 | 52.94 | 50.26 | 54.86 | — |
| supervised_ce_large | 2 | 82.38 | 81.40 | 82.76 | — |
| supervised_ce_large | 3 | 86.73 | 86.90 | 86.90 | — |
| supervised_ce_large | 4 | 87.63 | 87.88 | 87.24 | — |
| teacher_kl_large | 1 | 52.94 | 50.26 | 54.78 | — |
| teacher_kl_large | 2 | 82.38 | 81.40 | 82.00 | — |
| teacher_kl_large | 3 | 86.73 | 86.90 | 86.82 | — |
| teacher_kl_large | 4 | 87.63 | 87.88 | 87.67 | — |

## aqua → medqa

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_hidden_large | 1 | 35.17 | 31.98 | 29.87 | — |
| affine_hidden_large | 2 | 50.32 | 50.37 | 47.51 | — |
| affine_hidden_large | 3 | 56.78 | 58.97 | 54.45 | -106.4% |
| affine_hidden_large | 4 | 57.63 | 60.98 | 56.34 | -38.6% |
| letter_ridge_large | 1 | 35.17 | 31.98 | 29.71 | — |
| letter_ridge_large | 2 | 50.32 | 50.37 | 47.34 | — |
| letter_ridge_large | 3 | 56.78 | 58.97 | 54.63 | -98.4% |
| letter_ridge_large | 4 | 57.63 | 60.98 | 56.40 | -36.9% |
| scalar_large | 1 | 35.17 | 31.98 | 35.38 | — |
| scalar_large | 2 | 50.32 | 50.37 | 50.23 | — |
| scalar_large | 3 | 56.78 | 58.97 | 56.76 | -0.9% |
| scalar_large | 4 | 57.63 | 60.98 | 58.22 | 17.4% |
| supervised_ce_large | 1 | 35.17 | 31.98 | 30.94 | — |
| supervised_ce_large | 2 | 50.32 | 50.37 | 49.04 | — |
| supervised_ce_large | 3 | 56.78 | 58.97 | 55.38 | -64.2% |
| supervised_ce_large | 4 | 57.63 | 60.98 | 56.67 | -28.8% |
| teacher_kl_large | 1 | 35.17 | 31.98 | 30.02 | — |
| teacher_kl_large | 2 | 50.32 | 50.37 | 47.83 | — |
| teacher_kl_large | 3 | 56.78 | 58.97 | 55.28 | -68.8% |
| teacher_kl_large | 4 | 57.63 | 60.98 | 56.99 | -19.2% |

## aqua → mixed

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_hidden_large | 1 | 35.36 | 33.41 | 33.39 | — |
| affine_hidden_large | 2 | 55.92 | 54.79 | 54.83 | — |
| affine_hidden_large | 3 | 63.90 | 63.64 | 62.56 | — |
| affine_hidden_large | 4 | 65.02 | 65.76 | 64.39 | -84.4% |
| letter_ridge_large | 1 | 35.36 | 33.41 | 33.37 | — |
| letter_ridge_large | 2 | 55.92 | 54.79 | 55.09 | — |
| letter_ridge_large | 3 | 63.90 | 63.64 | 62.78 | — |
| letter_ridge_large | 4 | 65.02 | 65.76 | 64.49 | -71.5% |
| scalar_large | 1 | 35.36 | 33.41 | 35.48 | — |
| scalar_large | 2 | 55.92 | 54.79 | 55.59 | — |
| scalar_large | 3 | 63.90 | 63.64 | 63.96 | — |
| scalar_large | 4 | 65.02 | 65.76 | 65.26 | 32.2% |
| supervised_ce_large | 1 | 35.36 | 33.41 | 37.19 | — |
| supervised_ce_large | 2 | 55.92 | 54.79 | 55.98 | — |
| supervised_ce_large | 3 | 63.90 | 63.64 | 63.96 | — |
| supervised_ce_large | 4 | 65.02 | 65.76 | 64.79 | -30.3% |
| teacher_kl_large | 1 | 35.36 | 33.41 | 33.41 | — |
| teacher_kl_large | 2 | 55.92 | 54.79 | 54.41 | — |
| teacher_kl_large | 3 | 63.90 | 63.64 | 62.41 | — |
| teacher_kl_large | 4 | 65.02 | 65.76 | 64.32 | -94.1% |

## arc → aqua

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_hidden_large | 1 | 26.10 | 26.76 | 25.17 | -140.4% |
| affine_hidden_large | 2 | 44.78 | 48.30 | 44.88 | 2.9% |
| affine_hidden_large | 3 | 56.35 | 59.60 | 55.84 | -15.7% |
| affine_hidden_large | 4 | 58.88 | 61.10 | 58.09 | -35.1% |
| letter_ridge_large | 1 | 26.10 | 26.76 | 25.03 | -162.4% |
| letter_ridge_large | 2 | 44.78 | 48.30 | 44.48 | -8.5% |
| letter_ridge_large | 3 | 56.35 | 59.60 | 56.80 | 13.8% |
| letter_ridge_large | 4 | 58.88 | 61.10 | 59.62 | 33.6% |
| scalar_large | 1 | 26.10 | 26.76 | 25.58 | -78.9% |
| scalar_large | 2 | 44.78 | 48.30 | 45.69 | 25.8% |
| scalar_large | 3 | 56.35 | 59.60 | 56.75 | 12.1% |
| scalar_large | 4 | 58.88 | 61.10 | 58.83 | -2.1% |
| supervised_ce_large | 1 | 26.10 | 26.76 | 26.77 | 102.3% |
| supervised_ce_large | 2 | 44.78 | 48.30 | 43.61 | -33.3% |
| supervised_ce_large | 3 | 56.35 | 59.60 | 56.51 | 4.9% |
| supervised_ce_large | 4 | 58.88 | 61.10 | 58.26 | -27.4% |
| teacher_kl_large | 1 | 26.10 | 26.76 | 25.75 | -53.5% |
| teacher_kl_large | 2 | 44.78 | 48.30 | 43.88 | -25.6% |
| teacher_kl_large | 3 | 56.35 | 59.60 | 56.22 | -4.2% |
| teacher_kl_large | 4 | 58.88 | 61.10 | 59.55 | 30.2% |

## arc → medqa

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_hidden_large | 1 | 36.33 | 31.98 | 28.79 | — |
| affine_hidden_large | 2 | 49.57 | 50.37 | 45.89 | -462.5% |
| affine_hidden_large | 3 | 56.38 | 58.97 | 52.37 | -155.1% |
| affine_hidden_large | 4 | 57.48 | 60.98 | 55.33 | -61.5% |
| letter_ridge_large | 1 | 36.33 | 31.98 | 29.01 | — |
| letter_ridge_large | 2 | 49.57 | 50.37 | 45.72 | -483.7% |
| letter_ridge_large | 3 | 56.38 | 58.97 | 52.53 | -148.9% |
| letter_ridge_large | 4 | 57.48 | 60.98 | 55.42 | -58.8% |
| scalar_large | 1 | 36.33 | 31.98 | 35.90 | — |
| scalar_large | 2 | 49.57 | 50.37 | 49.84 | 34.6% |
| scalar_large | 3 | 56.38 | 58.97 | 56.56 | 6.8% |
| scalar_large | 4 | 57.48 | 60.98 | 57.52 | 1.1% |
| supervised_ce_large | 1 | 36.33 | 31.98 | 29.09 | — |
| supervised_ce_large | 2 | 49.57 | 50.37 | 44.11 | -685.9% |
| supervised_ce_large | 3 | 56.38 | 58.97 | 51.43 | -191.6% |
| supervised_ce_large | 4 | 57.48 | 60.98 | 52.87 | -131.8% |
| teacher_kl_large | 1 | 36.33 | 31.98 | 28.91 | — |
| teacher_kl_large | 2 | 49.57 | 50.37 | 47.18 | -300.9% |
| teacher_kl_large | 3 | 56.38 | 58.97 | 53.27 | -120.5% |
| teacher_kl_large | 4 | 57.48 | 60.98 | 56.09 | -39.6% |

## arc → mixed

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_hidden_large | 1 | 35.02 | 33.41 | 32.35 | — |
| affine_hidden_large | 2 | 54.02 | 54.79 | 52.21 | -234.6% |
| affine_hidden_large | 3 | 62.48 | 63.64 | 60.31 | -185.7% |
| affine_hidden_large | 4 | 64.12 | 65.76 | 62.25 | -113.9% |
| letter_ridge_large | 1 | 35.02 | 33.41 | 32.27 | — |
| letter_ridge_large | 2 | 54.02 | 54.79 | 52.21 | -234.2% |
| letter_ridge_large | 3 | 62.48 | 63.64 | 61.16 | -113.1% |
| letter_ridge_large | 4 | 64.12 | 65.76 | 62.69 | -86.8% |
| scalar_large | 1 | 35.02 | 33.41 | 35.00 | — |
| scalar_large | 2 | 54.02 | 54.79 | 54.23 | 26.8% |
| scalar_large | 3 | 62.48 | 63.64 | 62.42 | -4.8% |
| scalar_large | 4 | 64.12 | 65.76 | 64.16 | 2.3% |
| supervised_ce_large | 1 | 35.02 | 33.41 | 34.61 | — |
| supervised_ce_large | 2 | 54.02 | 54.79 | 53.25 | -99.7% |
| supervised_ce_large | 3 | 62.48 | 63.64 | 62.09 | -33.4% |
| supervised_ce_large | 4 | 64.12 | 65.76 | 62.92 | -72.9% |
| teacher_kl_large | 1 | 35.02 | 33.41 | 32.22 | — |
| teacher_kl_large | 2 | 54.02 | 54.79 | 53.22 | -103.8% |
| teacher_kl_large | 3 | 62.48 | 63.64 | 60.96 | -129.6% |
| teacher_kl_large | 4 | 64.12 | 65.76 | 62.58 | -93.4% |

## medqa → aqua

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_hidden_large | 1 | 27.30 | 26.76 | 27.98 | — |
| affine_hidden_large | 2 | 47.08 | 48.30 | 44.62 | -202.2% |
| affine_hidden_large | 3 | 58.23 | 59.60 | 55.03 | -234.2% |
| affine_hidden_large | 4 | 60.22 | 61.10 | 58.93 | -145.6% |
| letter_ridge_large | 1 | 27.30 | 26.76 | 27.58 | — |
| letter_ridge_large | 2 | 47.08 | 48.30 | 45.05 | -166.8% |
| letter_ridge_large | 3 | 58.23 | 59.60 | 57.04 | -87.4% |
| letter_ridge_large | 4 | 60.22 | 61.10 | 59.20 | -114.8% |
| scalar_large | 1 | 27.30 | 26.76 | 27.12 | — |
| scalar_large | 2 | 47.08 | 48.30 | 47.19 | 9.1% |
| scalar_large | 3 | 58.23 | 59.60 | 57.66 | -41.6% |
| scalar_large | 4 | 60.22 | 61.10 | 59.77 | -50.3% |
| supervised_ce_large | 1 | 27.30 | 26.76 | 27.41 | — |
| supervised_ce_large | 2 | 47.08 | 48.30 | 45.31 | -144.8% |
| supervised_ce_large | 3 | 58.23 | 59.60 | 58.55 | 23.5% |
| supervised_ce_large | 4 | 60.22 | 61.10 | 58.74 | -166.5% |
| teacher_kl_large | 1 | 27.30 | 26.76 | 27.38 | — |
| teacher_kl_large | 2 | 47.08 | 48.30 | 45.49 | -130.7% |
| teacher_kl_large | 3 | 58.23 | 59.60 | 55.84 | -175.3% |
| teacher_kl_large | 4 | 60.22 | 61.10 | 58.76 | -164.2% |

## medqa → arc

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_hidden_large | 1 | 48.21 | 50.26 | 53.71 | 268.8% |
| affine_hidden_large | 2 | 81.53 | 81.40 | 82.72 | — |
| affine_hidden_large | 3 | 87.93 | 86.90 | 88.35 | — |
| affine_hidden_large | 4 | 89.21 | 87.88 | 89.16 | — |
| letter_ridge_large | 1 | 48.21 | 50.26 | 55.08 | 335.4% |
| letter_ridge_large | 2 | 81.53 | 81.40 | 82.72 | — |
| letter_ridge_large | 3 | 87.93 | 86.90 | 89.25 | — |
| letter_ridge_large | 4 | 89.21 | 87.88 | 89.04 | — |
| scalar_large | 1 | 48.21 | 50.26 | 48.34 | 6.2% |
| scalar_large | 2 | 81.53 | 81.40 | 81.83 | — |
| scalar_large | 3 | 87.93 | 86.90 | 88.05 | — |
| scalar_large | 4 | 89.21 | 87.88 | 89.51 | — |
| supervised_ce_large | 1 | 48.21 | 50.26 | 53.33 | 250.0% |
| supervised_ce_large | 2 | 81.53 | 81.40 | 83.19 | — |
| supervised_ce_large | 3 | 87.93 | 86.90 | 88.14 | — |
| supervised_ce_large | 4 | 89.21 | 87.88 | 89.12 | — |
| teacher_kl_large | 1 | 48.21 | 50.26 | 54.27 | 295.8% |
| teacher_kl_large | 2 | 81.53 | 81.40 | 82.85 | — |
| teacher_kl_large | 3 | 87.93 | 86.90 | 88.61 | — |
| teacher_kl_large | 4 | 89.21 | 87.88 | 89.76 | — |

## medqa → mixed

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_hidden_large | 1 | 33.35 | 33.41 | 33.81 | — |
| affine_hidden_large | 2 | 55.28 | 54.79 | 55.27 | — |
| affine_hidden_large | 3 | 64.47 | 63.64 | 62.41 | — |
| affine_hidden_large | 4 | 66.32 | 65.76 | 64.92 | — |
| letter_ridge_large | 1 | 33.35 | 33.41 | 33.89 | — |
| letter_ridge_large | 2 | 55.28 | 54.79 | 55.57 | — |
| letter_ridge_large | 3 | 64.47 | 63.64 | 63.11 | — |
| letter_ridge_large | 4 | 66.32 | 65.76 | 64.91 | — |
| scalar_large | 1 | 33.35 | 33.41 | 33.48 | — |
| scalar_large | 2 | 55.28 | 54.79 | 55.52 | — |
| scalar_large | 3 | 64.47 | 63.64 | 64.24 | — |
| scalar_large | 4 | 66.32 | 65.76 | 66.10 | — |
| supervised_ce_large | 1 | 33.35 | 33.41 | 37.29 | — |
| supervised_ce_large | 2 | 55.28 | 54.79 | 55.65 | — |
| supervised_ce_large | 3 | 64.47 | 63.64 | 64.15 | — |
| supervised_ce_large | 4 | 66.32 | 65.76 | 66.40 | — |
| teacher_kl_large | 1 | 33.35 | 33.41 | 33.82 | — |
| teacher_kl_large | 2 | 55.28 | 54.79 | 55.28 | — |
| teacher_kl_large | 3 | 64.47 | 63.64 | 63.46 | — |
| teacher_kl_large | 4 | 66.32 | 65.76 | 65.23 | — |

## mixed → aqua

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_hidden_large | 1 | 26.06 | 26.76 | 26.38 | 45.3% |
| affine_hidden_large | 2 | 44.54 | 48.30 | 44.99 | 12.0% |
| affine_hidden_large | 3 | 57.14 | 59.60 | 56.57 | -23.2% |
| affine_hidden_large | 4 | 60.76 | 61.10 | 59.15 | — |
| letter_ridge_large | 1 | 26.06 | 26.76 | 26.16 | 14.3% |
| letter_ridge_large | 2 | 44.54 | 48.30 | 44.51 | -1.0% |
| letter_ridge_large | 3 | 57.14 | 59.60 | 56.64 | -20.4% |
| letter_ridge_large | 4 | 60.76 | 61.10 | 59.53 | — |
| scalar_large | 1 | 26.06 | 26.76 | 26.18 | 17.5% |
| scalar_large | 2 | 44.54 | 48.30 | 45.73 | 31.7% |
| scalar_large | 3 | 57.14 | 59.60 | 56.81 | -13.4% |
| scalar_large | 4 | 60.76 | 61.10 | 60.56 | — |
| supervised_ce_large | 1 | 26.06 | 26.76 | 27.26 | 171.8% |
| supervised_ce_large | 2 | 44.54 | 48.30 | 44.12 | -11.3% |
| supervised_ce_large | 3 | 57.14 | 59.60 | 58.13 | 40.3% |
| supervised_ce_large | 4 | 60.76 | 61.10 | 60.70 | — |
| teacher_kl_large | 1 | 26.06 | 26.76 | 26.37 | 44.6% |
| teacher_kl_large | 2 | 44.54 | 48.30 | 45.43 | 23.7% |
| teacher_kl_large | 3 | 57.14 | 59.60 | 56.38 | -30.8% |
| teacher_kl_large | 4 | 60.76 | 61.10 | 59.59 | — |

## mixed → arc

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_hidden_large | 1 | 48.12 | 50.26 | 52.39 | 200.0% |
| affine_hidden_large | 2 | 83.45 | 81.40 | 82.55 | — |
| affine_hidden_large | 3 | 88.65 | 86.90 | 88.69 | — |
| affine_hidden_large | 4 | 89.89 | 87.88 | 89.80 | — |
| letter_ridge_large | 1 | 48.12 | 50.26 | 52.35 | 198.0% |
| letter_ridge_large | 2 | 83.45 | 81.40 | 82.55 | — |
| letter_ridge_large | 3 | 88.65 | 86.90 | 88.82 | — |
| letter_ridge_large | 4 | 89.89 | 87.88 | 89.68 | — |
| scalar_large | 1 | 48.12 | 50.26 | 47.78 | -16.0% |
| scalar_large | 2 | 83.45 | 81.40 | 82.89 | — |
| scalar_large | 3 | 88.65 | 86.90 | 88.69 | — |
| scalar_large | 4 | 89.89 | 87.88 | 89.97 | — |
| supervised_ce_large | 1 | 48.12 | 50.26 | 51.96 | 180.0% |
| supervised_ce_large | 2 | 83.45 | 81.40 | 82.85 | — |
| supervised_ce_large | 3 | 88.65 | 86.90 | 88.87 | — |
| supervised_ce_large | 4 | 89.89 | 87.88 | 89.76 | — |
| teacher_kl_large | 1 | 48.12 | 50.26 | 52.52 | 206.0% |
| teacher_kl_large | 2 | 83.45 | 81.40 | 82.38 | — |
| teacher_kl_large | 3 | 88.65 | 86.90 | 88.61 | — |
| teacher_kl_large | 4 | 89.89 | 87.88 | 89.93 | — |

## mixed → medqa

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_hidden_large | 1 | 33.39 | 31.98 | 29.36 | — |
| affine_hidden_large | 2 | 50.71 | 50.37 | 49.14 | — |
| affine_hidden_large | 3 | 57.64 | 58.97 | 56.85 | -59.8% |
| affine_hidden_large | 4 | 58.71 | 60.98 | 58.34 | -16.4% |
| letter_ridge_large | 1 | 33.39 | 31.98 | 29.45 | — |
| letter_ridge_large | 2 | 50.71 | 50.37 | 49.27 | — |
| letter_ridge_large | 3 | 57.64 | 58.97 | 56.87 | -58.6% |
| letter_ridge_large | 4 | 58.71 | 60.98 | 58.38 | -14.6% |
| scalar_large | 1 | 33.39 | 31.98 | 34.29 | — |
| scalar_large | 2 | 50.71 | 50.37 | 51.06 | — |
| scalar_large | 3 | 57.64 | 58.97 | 58.34 | 52.8% |
| scalar_large | 4 | 58.71 | 60.98 | 58.63 | -3.3% |
| supervised_ce_large | 1 | 33.39 | 31.98 | 31.15 | — |
| supervised_ce_large | 2 | 50.71 | 50.37 | 49.67 | — |
| supervised_ce_large | 3 | 57.64 | 58.97 | 57.64 | 0.0% |
| supervised_ce_large | 4 | 58.71 | 60.98 | 57.29 | -62.5% |
| teacher_kl_large | 1 | 33.39 | 31.98 | 29.55 | — |
| teacher_kl_large | 2 | 50.71 | 50.37 | 49.10 | — |
| teacher_kl_large | 3 | 57.64 | 58.97 | 56.70 | -71.3% |
| teacher_kl_large | 4 | 58.71 | 60.98 | 58.03 | -29.8% |
