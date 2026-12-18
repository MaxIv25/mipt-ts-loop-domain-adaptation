# Проверка выбора общей размерности и доменного остатка

Завершено 18.12.2026 в 11:09 МСК. Использованы сохранённые
post-norm состояния всех 24 expanded LoRA и Base на всех 4473 test
вопросах. Head заморожен, interventions применяются отдельно на
каждом exit. Новых forward passes через backbone нет.

## Rank sweep

Общее uncentered подпространство fitted на dev-средних шести специалистов,
размерности 1, 2, 4, 8, 16, 32, 64, вложенные направления. Проверены
full-vector common и orthogonal residual на том же exit readout.
Rank32 воспроизводит прежний результат с max accuracy difference
0.000854 (дискретность около одного вопроса) и full P difference 0.000123.

| Rank | Common energy, L4 | Accuracy gain common | Accuracy gain residual |
|---|---:|---:|---:|
| 1 | 59.0% | -0.71 | +6.48 |
| 2 | 64.7% | +0.17 | +6.16 |
| 4 | 70.5% | +0.50 | +5.10 |
| 8 | 74.4% | +0.29 | +4.41 |
| 16 | 78.4% | +5.10 | -0.83 |
| 32 | 81.5% | +6.11 | -1.34 |
| 64 | 84.3% | +5.83 | -2.11 |

Macro mean по пяти тестовым наборам, собственным специалистам,
2 seed × 3 recipes. Full LoRA +6.52 п.п. Фактический useful readout signal
переходит в PCA между rank8 и rank16; доля энергии сама по себе плохо
описывает вклад в accuracy.

## Cross-seed residual swap

Для каждого fixed method, seed, вопроса и выхода:
`c_s = (delta_med,s + delta_math,s + delta_science,s)/3`,
`r_a,s = delta_a,s - c_s`. Используем anchor `h_base+c_other_seed`
и добавляем полный или частичный остаток из donor seed. Wrong — среднее
двух других специалистов на том же наборе вопросов, с тем же anchor.
Таким образом common фиксируется при сравнении own/wrong.

| Вмешательство, L4 | Own gain, п.п. | Wrong gain, п.п. | Own−wrong, п.п. |
|---|---:|---:|---:|
| Common anchor | +6.73 | — | — |
| Cross-seed full residual | +5.61 | +3.88 | +1.73 |
| Half residual | +6.91 | +5.92 | +0.99 |
| Residual inside PCA32 | +6.13 | +4.65 | +1.48 |
| Residual outside PCA32 | +6.50 | +6.24 | +0.26 |

Paired question bootstrap, 4000 resamples, fixed seeds/recipes,
exploratory 95% intervals. Own−wrong: full +1.73 [0.94,2.52],
inside +1.48 [0.71,2.24], outside +0.26 [-0.25,0.75].
Inside−outside difference +1.21 [0.24,2.18].
MedQA inside +4.31 [2.86,5.78], outside +0.18 [-0.49,0.86].
Таким образом значимая часть различий доменных адаптеров находится
в общем 32-dimensional подпространстве. Оно совместно для доменов,
но координаты в нём могут быть доменно-специфичными. Common anchor
является усреднённым выходом трёх экспертов, поэтому его высокий
score включает эффект ансамблирования. Сохранение собственного
остатка не гарантирует improvement над common anchor.

## Артефакты

`runs/component-rank-swap`: full-metrics.csv, rank-energy.csv,
manifest.json, rank32-verification.json, bootstrap-swap.json,
readouts/ (aggregates и компактные per-question CSV). Скрипты
`component_rank_swap.py` и `component_rank_swap_bootstrap.py`.
Full hidden data reused from `runs/component-readout/full_hidden`.
