# Linear transfer: target-domain test

Macro mean over target's benchmarks and 2 seeds × 3 loop training recipes. Accuracy, %.

## aqua → arc

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_delta | 1 | 50.70 | 50.92 | 51.52 | — |
| affine_delta | 2 | 81.85 | 80.57 | 79.62 | — |
| affine_delta | 3 | 86.15 | 86.76 | 84.34 | -295.3% |
| affine_delta | 4 | 87.04 | 87.87 | 85.03 | -244.8% |
| affine_hidden | 1 | 50.70 | 50.92 | 51.72 | — |
| affine_hidden | 2 | 81.85 | 80.57 | 79.41 | — |
| affine_hidden | 3 | 86.15 | 86.76 | 84.81 | -218.6% |
| affine_hidden | 4 | 87.04 | 87.87 | 85.01 | -246.6% |
| affine_hidden_shuffle | 1 | 50.70 | 50.92 | 49.49 | — |
| affine_hidden_shuffle | 2 | 81.85 | 80.57 | 74.29 | — |
| affine_hidden_shuffle | 3 | 86.15 | 86.76 | 76.48 | -1581.4% |
| affine_hidden_shuffle | 4 | 87.04 | 87.87 | 75.65 | -1381.0% |
| affine_hidden_target_dev | 1 | 50.70 | 50.92 | 52.05 | — |
| affine_hidden_target_dev | 2 | 81.85 | 80.57 | 80.28 | — |
| affine_hidden_target_dev | 3 | 86.15 | 86.76 | 84.83 | -216.3% |
| affine_hidden_target_dev | 4 | 87.04 | 87.87 | 85.55 | -181.0% |
| pca32_delta | 1 | 50.70 | 50.92 | 51.08 | — |
| pca32_delta | 2 | 81.85 | 80.57 | 80.33 | — |
| pca32_delta | 3 | 86.15 | 86.76 | 85.82 | -53.5% |
| pca32_delta | 4 | 87.04 | 87.87 | 86.52 | -63.8% |
| scalar_delta | 1 | 50.70 | 50.92 | 49.12 | — |
| scalar_delta | 2 | 81.85 | 80.57 | 81.83 | — |
| scalar_delta | 3 | 86.15 | 86.76 | 86.15 | 0.0% |
| scalar_delta | 4 | 87.04 | 87.87 | 87.09 | 5.2% |

## aqua → medqa

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_delta | 1 | 34.24 | 33.94 | 32.17 | — |
| affine_delta | 2 | 49.29 | 51.02 | 45.86 | -198.6% |
| affine_delta | 3 | 55.23 | 58.82 | 49.68 | -155.1% |
| affine_delta | 4 | 56.34 | 60.39 | 51.46 | -120.6% |
| affine_hidden | 1 | 34.24 | 33.94 | 32.31 | — |
| affine_hidden | 2 | 49.29 | 51.02 | 45.71 | -206.9% |
| affine_hidden | 3 | 55.23 | 58.82 | 50.55 | -130.8% |
| affine_hidden | 4 | 56.34 | 60.39 | 51.48 | -120.0% |
| affine_hidden_shuffle | 1 | 34.24 | 33.94 | 31.84 | — |
| affine_hidden_shuffle | 2 | 49.29 | 51.02 | 46.48 | -162.6% |
| affine_hidden_shuffle | 3 | 55.23 | 58.82 | 51.62 | -100.8% |
| affine_hidden_shuffle | 4 | 56.34 | 60.39 | 50.94 | -133.4% |
| affine_hidden_target_dev | 1 | 34.24 | 33.94 | 31.44 | — |
| affine_hidden_target_dev | 2 | 49.29 | 51.02 | 45.66 | -210.0% |
| affine_hidden_target_dev | 3 | 55.23 | 58.82 | 49.70 | -154.3% |
| affine_hidden_target_dev | 4 | 56.34 | 60.39 | 50.47 | -144.9% |
| pca32_delta | 1 | 34.24 | 33.94 | 34.71 | — |
| pca32_delta | 2 | 49.29 | 51.02 | 48.36 | -53.6% |
| pca32_delta | 3 | 55.23 | 58.82 | 53.99 | -34.7% |
| pca32_delta | 4 | 56.34 | 60.39 | 54.96 | -34.1% |
| scalar_delta | 1 | 34.24 | 33.94 | 34.39 | — |
| scalar_delta | 2 | 49.29 | 51.02 | 49.40 | 6.5% |
| scalar_delta | 3 | 55.23 | 58.82 | 55.35 | 3.2% |
| scalar_delta | 4 | 56.34 | 60.39 | 56.43 | 2.2% |

## aqua → mixed

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_delta | 1 | 34.37 | 34.00 | 33.35 | — |
| affine_delta | 2 | 54.60 | 54.67 | 52.54 | — |
| affine_delta | 3 | 62.83 | 62.70 | 59.24 | — |
| affine_delta | 4 | 64.28 | 64.33 | 60.33 | — |
| affine_hidden | 1 | 34.37 | 34.00 | 33.71 | — |
| affine_hidden | 2 | 54.60 | 54.67 | 52.26 | — |
| affine_hidden | 3 | 62.83 | 62.70 | 58.50 | — |
| affine_hidden | 4 | 64.28 | 64.33 | 59.96 | — |
| affine_hidden_shuffle | 1 | 34.37 | 34.00 | 33.61 | — |
| affine_hidden_shuffle | 2 | 54.60 | 54.67 | 52.10 | — |
| affine_hidden_shuffle | 3 | 62.83 | 62.70 | 58.40 | — |
| affine_hidden_shuffle | 4 | 64.28 | 64.33 | 58.91 | — |
| pca32_delta | 1 | 34.37 | 34.00 | 35.24 | — |
| pca32_delta | 2 | 54.60 | 54.67 | 54.96 | — |
| pca32_delta | 3 | 62.83 | 62.70 | 62.69 | — |
| pca32_delta | 4 | 64.28 | 64.33 | 63.70 | — |
| scalar_delta | 1 | 34.37 | 34.00 | 34.36 | — |
| scalar_delta | 2 | 54.60 | 54.67 | 54.65 | — |
| scalar_delta | 3 | 62.83 | 62.70 | 62.88 | — |
| scalar_delta | 4 | 64.28 | 64.33 | 64.35 | — |

## arc → aqua

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_delta | 1 | 26.42 | 26.34 | 25.35 | — |
| affine_delta | 2 | 45.05 | 46.28 | 42.39 | -218.2% |
| affine_delta | 3 | 56.43 | 58.77 | 55.59 | -36.3% |
| affine_delta | 4 | 59.38 | 60.84 | 57.50 | -129.3% |
| affine_hidden | 1 | 26.42 | 26.34 | 26.45 | — |
| affine_hidden | 2 | 45.05 | 46.28 | 42.43 | -214.6% |
| affine_hidden | 3 | 56.43 | 58.77 | 53.19 | -138.9% |
| affine_hidden | 4 | 59.38 | 60.84 | 55.36 | -276.0% |
| affine_hidden_shuffle | 1 | 26.42 | 26.34 | 25.75 | — |
| affine_hidden_shuffle | 2 | 45.05 | 46.28 | 40.39 | -382.2% |
| affine_hidden_shuffle | 3 | 56.43 | 58.77 | 51.03 | -231.7% |
| affine_hidden_shuffle | 4 | 59.38 | 60.84 | 53.69 | -391.0% |
| affine_hidden_target_dev | 1 | 26.42 | 26.34 | 26.17 | — |
| affine_hidden_target_dev | 2 | 45.05 | 46.28 | 43.31 | -142.9% |
| affine_hidden_target_dev | 3 | 56.43 | 58.77 | 52.66 | -161.6% |
| affine_hidden_target_dev | 4 | 59.38 | 60.84 | 55.48 | -268.3% |
| pca32_delta | 1 | 26.42 | 26.34 | 27.17 | — |
| pca32_delta | 2 | 45.05 | 46.28 | 45.04 | -0.8% |
| pca32_delta | 3 | 56.43 | 58.77 | 57.07 | 27.5% |
| pca32_delta | 4 | 59.38 | 60.84 | 59.60 | 14.9% |
| scalar_delta | 1 | 26.42 | 26.34 | 26.01 | — |
| scalar_delta | 2 | 45.05 | 46.28 | 45.83 | 63.5% |
| scalar_delta | 3 | 56.43 | 58.77 | 56.76 | 14.2% |
| scalar_delta | 4 | 59.38 | 60.84 | 59.49 | 7.6% |

## arc → medqa

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_delta | 1 | 36.09 | 33.94 | 32.95 | — |
| affine_delta | 2 | 49.92 | 51.02 | 44.97 | -449.6% |
| affine_delta | 3 | 56.03 | 58.82 | 50.93 | -183.0% |
| affine_delta | 4 | 57.00 | 60.39 | 52.25 | -140.7% |
| affine_hidden | 1 | 36.09 | 33.94 | 31.98 | — |
| affine_hidden | 2 | 49.92 | 51.02 | 45.67 | -385.9% |
| affine_hidden | 3 | 56.03 | 58.82 | 51.73 | -154.5% |
| affine_hidden | 4 | 57.00 | 60.39 | 52.46 | -134.5% |
| affine_hidden_shuffle | 1 | 36.09 | 33.94 | 33.01 | — |
| affine_hidden_shuffle | 2 | 49.92 | 51.02 | 45.49 | -402.3% |
| affine_hidden_shuffle | 3 | 56.03 | 58.82 | 50.21 | -209.1% |
| affine_hidden_shuffle | 4 | 57.00 | 60.39 | 52.32 | -138.6% |
| affine_hidden_target_dev | 1 | 36.09 | 33.94 | 31.93 | — |
| affine_hidden_target_dev | 2 | 49.92 | 51.02 | 45.28 | -421.2% |
| affine_hidden_target_dev | 3 | 56.03 | 58.82 | 50.31 | -205.2% |
| affine_hidden_target_dev | 4 | 57.00 | 60.39 | 50.56 | -190.4% |
| pca32_delta | 1 | 36.09 | 33.94 | 34.48 | — |
| pca32_delta | 2 | 49.92 | 51.02 | 48.73 | -107.6% |
| pca32_delta | 3 | 56.03 | 58.82 | 54.85 | -42.4% |
| pca32_delta | 4 | 57.00 | 60.39 | 56.48 | -15.6% |
| scalar_delta | 1 | 36.09 | 33.94 | 35.57 | — |
| scalar_delta | 2 | 49.92 | 51.02 | 50.12 | 18.8% |
| scalar_delta | 3 | 56.03 | 58.82 | 56.15 | 4.2% |
| scalar_delta | 4 | 57.00 | 60.39 | 57.03 | 0.7% |

## arc → mixed

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_delta | 1 | 35.19 | 34.00 | 33.08 | — |
| affine_delta | 2 | 54.10 | 54.67 | 51.85 | -401.6% |
| affine_delta | 3 | 62.34 | 62.70 | 58.79 | — |
| affine_delta | 4 | 64.13 | 64.33 | 60.55 | — |
| affine_hidden | 1 | 35.19 | 34.00 | 33.28 | — |
| affine_hidden | 2 | 54.10 | 54.67 | 51.47 | -469.1% |
| affine_hidden | 3 | 62.34 | 62.70 | 58.25 | — |
| affine_hidden | 4 | 64.13 | 64.33 | 59.89 | — |
| affine_hidden_shuffle | 1 | 35.19 | 34.00 | 33.68 | — |
| affine_hidden_shuffle | 2 | 54.10 | 54.67 | 51.04 | -545.2% |
| affine_hidden_shuffle | 3 | 62.34 | 62.70 | 57.79 | — |
| affine_hidden_shuffle | 4 | 64.13 | 64.33 | 60.15 | — |
| pca32_delta | 1 | 35.19 | 34.00 | 35.32 | — |
| pca32_delta | 2 | 54.10 | 54.67 | 54.51 | 72.2% |
| pca32_delta | 3 | 62.34 | 62.70 | 62.50 | — |
| pca32_delta | 4 | 64.13 | 64.33 | 64.19 | — |
| scalar_delta | 1 | 35.19 | 34.00 | 35.04 | — |
| scalar_delta | 2 | 54.10 | 54.67 | 54.31 | 36.6% |
| scalar_delta | 3 | 62.34 | 62.70 | 62.42 | — |
| scalar_delta | 4 | 64.13 | 64.33 | 64.24 | — |

## medqa → aqua

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_delta | 1 | 27.21 | 26.34 | 24.85 | — |
| affine_delta | 2 | 45.66 | 46.28 | 40.48 | -842.7% |
| affine_delta | 3 | 56.14 | 58.77 | 53.98 | -82.5% |
| affine_delta | 4 | 58.90 | 60.84 | 55.42 | -180.4% |
| affine_hidden | 1 | 27.21 | 26.34 | 27.46 | — |
| affine_hidden | 2 | 45.66 | 46.28 | 41.82 | -624.9% |
| affine_hidden | 3 | 56.14 | 58.77 | 52.52 | -138.2% |
| affine_hidden | 4 | 58.90 | 60.84 | 55.75 | -163.1% |
| affine_hidden_shuffle | 1 | 27.21 | 26.34 | 26.84 | — |
| affine_hidden_shuffle | 2 | 45.66 | 46.28 | 41.20 | -724.8% |
| affine_hidden_shuffle | 3 | 56.14 | 58.77 | 50.01 | -233.7% |
| affine_hidden_shuffle | 4 | 58.90 | 60.84 | 52.93 | -309.1% |
| affine_hidden_target_dev | 1 | 27.21 | 26.34 | 26.52 | — |
| affine_hidden_target_dev | 2 | 45.66 | 46.28 | 41.31 | -706.9% |
| affine_hidden_target_dev | 3 | 56.14 | 58.77 | 52.73 | -130.2% |
| affine_hidden_target_dev | 4 | 58.90 | 60.84 | 55.73 | -164.1% |
| pca32_delta | 1 | 27.21 | 26.34 | 27.52 | — |
| pca32_delta | 2 | 45.66 | 46.28 | 44.02 | -265.9% |
| pca32_delta | 3 | 56.14 | 58.77 | 55.19 | -36.5% |
| pca32_delta | 4 | 58.90 | 60.84 | 56.88 | -104.6% |
| scalar_delta | 1 | 27.21 | 26.34 | 26.80 | — |
| scalar_delta | 2 | 45.66 | 46.28 | 46.00 | 55.3% |
| scalar_delta | 3 | 56.14 | 58.77 | 55.85 | -11.1% |
| scalar_delta | 4 | 58.90 | 60.84 | 58.33 | -29.7% |

## medqa → arc

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_delta | 1 | 49.53 | 50.92 | 51.15 | 116.3% |
| affine_delta | 2 | 81.88 | 80.57 | 80.08 | — |
| affine_delta | 3 | 87.76 | 86.76 | 85.14 | — |
| affine_delta | 4 | 88.85 | 87.87 | 85.85 | — |
| affine_hidden | 1 | 49.53 | 50.92 | 52.39 | 205.1% |
| affine_hidden | 2 | 81.88 | 80.57 | 79.76 | — |
| affine_hidden | 3 | 87.76 | 86.76 | 85.15 | — |
| affine_hidden | 4 | 88.85 | 87.87 | 86.53 | — |
| affine_hidden_shuffle | 1 | 49.53 | 50.92 | 46.46 | -220.4% |
| affine_hidden_shuffle | 2 | 81.88 | 80.57 | 69.48 | — |
| affine_hidden_shuffle | 3 | 87.76 | 86.76 | 72.84 | — |
| affine_hidden_shuffle | 4 | 88.85 | 87.87 | 72.81 | — |
| affine_hidden_target_dev | 1 | 49.53 | 50.92 | 52.60 | 220.4% |
| affine_hidden_target_dev | 2 | 81.88 | 80.57 | 81.13 | — |
| affine_hidden_target_dev | 3 | 87.76 | 86.76 | 86.16 | — |
| affine_hidden_target_dev | 4 | 88.85 | 87.87 | 87.74 | — |
| pca32_delta | 1 | 49.53 | 50.92 | 50.57 | 74.5% |
| pca32_delta | 2 | 81.88 | 80.57 | 81.29 | — |
| pca32_delta | 3 | 87.76 | 86.76 | 87.40 | — |
| pca32_delta | 4 | 88.85 | 87.87 | 88.18 | — |
| scalar_delta | 1 | 49.53 | 50.92 | 48.44 | -78.6% |
| scalar_delta | 2 | 81.88 | 80.57 | 81.97 | — |
| scalar_delta | 3 | 87.76 | 86.76 | 87.90 | — |
| scalar_delta | 4 | 88.85 | 87.87 | 88.98 | — |

## medqa → mixed

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_delta | 1 | 34.37 | 34.00 | 34.12 | — |
| affine_delta | 2 | 55.05 | 54.67 | 52.98 | — |
| affine_delta | 3 | 63.54 | 62.70 | 60.95 | — |
| affine_delta | 4 | 65.49 | 64.33 | 61.83 | — |
| affine_hidden | 1 | 34.37 | 34.00 | 33.98 | — |
| affine_hidden | 2 | 55.05 | 54.67 | 53.16 | — |
| affine_hidden | 3 | 63.54 | 62.70 | 60.49 | — |
| affine_hidden | 4 | 65.49 | 64.33 | 62.20 | — |
| affine_hidden_shuffle | 1 | 34.37 | 34.00 | 34.66 | — |
| affine_hidden_shuffle | 2 | 55.05 | 54.67 | 49.59 | — |
| affine_hidden_shuffle | 3 | 63.54 | 62.70 | 56.05 | — |
| affine_hidden_shuffle | 4 | 65.49 | 64.33 | 57.99 | — |
| pca32_delta | 1 | 34.37 | 34.00 | 35.49 | — |
| pca32_delta | 2 | 55.05 | 54.67 | 54.88 | — |
| pca32_delta | 3 | 63.54 | 62.70 | 62.70 | — |
| pca32_delta | 4 | 65.49 | 64.33 | 64.21 | — |
| scalar_delta | 1 | 34.37 | 34.00 | 34.21 | — |
| scalar_delta | 2 | 55.05 | 54.67 | 55.06 | — |
| scalar_delta | 3 | 63.54 | 62.70 | 63.40 | — |
| scalar_delta | 4 | 65.49 | 64.33 | 65.30 | — |

## mixed → aqua

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_delta | 1 | 25.83 | 26.34 | 25.24 | -112.6% |
| affine_delta | 2 | 44.67 | 46.28 | 42.60 | -129.5% |
| affine_delta | 3 | 56.36 | 58.77 | 54.89 | -61.3% |
| affine_delta | 4 | 59.13 | 60.84 | 57.96 | -68.6% |
| affine_hidden | 1 | 25.83 | 26.34 | 27.01 | 228.1% |
| affine_hidden | 2 | 44.67 | 46.28 | 43.71 | -60.1% |
| affine_hidden | 3 | 56.36 | 58.77 | 53.77 | -108.0% |
| affine_hidden | 4 | 59.13 | 60.84 | 57.01 | -124.5% |
| affine_hidden_shuffle | 1 | 25.83 | 26.34 | 26.09 | 50.7% |
| affine_hidden_shuffle | 2 | 44.67 | 46.28 | 40.90 | -235.5% |
| affine_hidden_shuffle | 3 | 56.36 | 58.77 | 53.14 | -134.4% |
| affine_hidden_shuffle | 4 | 59.13 | 60.84 | 55.86 | -192.1% |
| affine_hidden_target_dev | 1 | 25.83 | 26.34 | 26.36 | 102.6% |
| affine_hidden_target_dev | 2 | 44.67 | 46.28 | 44.14 | -33.1% |
| affine_hidden_target_dev | 3 | 56.36 | 58.77 | 54.67 | -70.4% |
| affine_hidden_target_dev | 4 | 59.13 | 60.84 | 57.30 | -107.5% |
| pca32_delta | 1 | 25.83 | 26.34 | 27.72 | 366.1% |
| pca32_delta | 2 | 44.67 | 46.28 | 43.76 | -57.0% |
| pca32_delta | 3 | 56.36 | 58.77 | 55.53 | -34.5% |
| pca32_delta | 4 | 59.13 | 60.84 | 58.03 | -64.6% |
| scalar_delta | 1 | 25.83 | 26.34 | 26.10 | 52.2% |
| scalar_delta | 2 | 44.67 | 46.28 | 44.91 | 14.8% |
| scalar_delta | 3 | 56.36 | 58.77 | 56.55 | 7.9% |
| scalar_delta | 4 | 59.13 | 60.84 | 58.95 | -10.6% |

## mixed → arc

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_delta | 1 | 50.28 | 50.92 | 51.46 | 184.4% |
| affine_delta | 2 | 82.84 | 80.57 | 81.29 | — |
| affine_delta | 3 | 88.37 | 86.76 | 86.62 | — |
| affine_delta | 4 | 89.33 | 87.87 | 87.50 | — |
| affine_hidden | 1 | 50.28 | 50.92 | 52.30 | 315.6% |
| affine_hidden | 2 | 82.84 | 80.57 | 80.28 | — |
| affine_hidden | 3 | 88.37 | 86.76 | 86.69 | — |
| affine_hidden | 4 | 89.33 | 87.87 | 87.41 | — |
| affine_hidden_shuffle | 1 | 50.28 | 50.92 | 48.59 | -264.4% |
| affine_hidden_shuffle | 2 | 82.84 | 80.57 | 77.35 | — |
| affine_hidden_shuffle | 3 | 88.37 | 86.76 | 82.76 | — |
| affine_hidden_shuffle | 4 | 89.33 | 87.87 | 83.36 | — |
| affine_hidden_target_dev | 1 | 50.28 | 50.92 | 51.78 | 233.3% |
| affine_hidden_target_dev | 2 | 82.84 | 80.57 | 81.57 | — |
| affine_hidden_target_dev | 3 | 88.37 | 86.76 | 87.26 | — |
| affine_hidden_target_dev | 4 | 89.33 | 87.87 | 88.08 | — |
| pca32_delta | 1 | 50.28 | 50.92 | 50.68 | 62.2% |
| pca32_delta | 2 | 82.84 | 80.57 | 82.04 | — |
| pca32_delta | 3 | 88.37 | 86.76 | 88.00 | — |
| pca32_delta | 4 | 89.33 | 87.87 | 88.88 | — |
| scalar_delta | 1 | 50.28 | 50.92 | 49.02 | -197.8% |
| scalar_delta | 2 | 82.84 | 80.57 | 82.66 | — |
| scalar_delta | 3 | 88.37 | 86.76 | 88.31 | — |
| scalar_delta | 4 | 89.33 | 87.87 | 89.36 | — |

## mixed → medqa

| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |
|---|---:|---:|---:|---:|---:|
| affine_delta | 1 | 34.02 | 33.94 | 32.64 | — |
| affine_delta | 2 | 50.57 | 51.02 | 46.78 | — |
| affine_delta | 3 | 56.20 | 58.82 | 51.38 | -184.0% |
| affine_delta | 4 | 57.03 | 60.39 | 53.19 | -114.5% |
| affine_hidden | 1 | 34.02 | 33.94 | 32.33 | — |
| affine_hidden | 2 | 50.57 | 51.02 | 46.48 | — |
| affine_hidden | 3 | 56.20 | 58.82 | 51.41 | -183.1% |
| affine_hidden | 4 | 57.03 | 60.39 | 52.88 | -123.8% |
| affine_hidden_shuffle | 1 | 34.02 | 33.94 | 30.16 | — |
| affine_hidden_shuffle | 2 | 50.57 | 51.02 | 46.35 | — |
| affine_hidden_shuffle | 3 | 56.20 | 58.82 | 51.11 | -194.3% |
| affine_hidden_shuffle | 4 | 57.03 | 60.39 | 52.44 | -136.9% |
| affine_hidden_target_dev | 1 | 34.02 | 33.94 | 32.28 | — |
| affine_hidden_target_dev | 2 | 50.57 | 51.02 | 47.17 | — |
| affine_hidden_target_dev | 3 | 56.20 | 58.82 | 51.85 | -166.2% |
| affine_hidden_target_dev | 4 | 57.03 | 60.39 | 53.55 | -103.7% |
| pca32_delta | 1 | 34.02 | 33.94 | 34.64 | — |
| pca32_delta | 2 | 50.57 | 51.02 | 48.85 | — |
| pca32_delta | 3 | 56.20 | 58.82 | 54.84 | -51.9% |
| pca32_delta | 4 | 57.03 | 60.39 | 56.42 | -18.3% |
| scalar_delta | 1 | 34.02 | 33.94 | 34.65 | — |
| scalar_delta | 2 | 50.57 | 51.02 | 50.51 | — |
| scalar_delta | 3 | 56.20 | 58.82 | 56.77 | 21.8% |
| scalar_delta | 4 | 57.03 | 60.39 | 57.47 | 13.1% |
