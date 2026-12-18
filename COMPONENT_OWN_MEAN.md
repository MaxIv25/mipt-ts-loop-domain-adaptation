# Собственный средний сдвиг адаптера

Завершено 18.12.2026 в 11:34 МСК. Все 24 expanded adapters, 4473
тестовых вопроса, 4 выхода. Использованы сохранённые точные состояния,
без новых backbone forward passes.

Для каждого адаптера a, тестового корпуса d и выхода t
`mu[a,d,t] = avg(delta[a,t](x) for x in d)`. Head считывает отдельно
`h_base + mu` и `h_base + delta - mu`. Вмешательство после RMSNorm
не распространяется на дальнейшие лупы. Test-specific mean —
описательный transductive анализ. Leave-one-out исключает текущий
вопрос; dev-own-mean использует собственное среднее на dev соответствующего
домена (MedQA/AQuA dev для MMLU).

## MedQA, медицинские адаптеры

Accuracy %, macro по 2 seed и 3 loop training recipes.

| | L1 | L2 | L3 | L4 |
|---|---:|---:|---:|---:|
| Base | 26.32 | 34.25 | 40.53 | 41.08 |
| Full | 26.26 | 41.42 | 48.95 | 50.00 |
| Own test mean | 26.03 | 33.27 | 39.33 | 40.14 |
| Residual | 26.88 | 40.95 | 47.03 | 47.92 |
| Own dev mean | 25.67 | 33.54 | 39.43 | 40.51 |
| Dev residual | 27.01 | 41.19 | 47.36 | 48.01 |

На L4 остаток сохраняет 22.2% энергии. Mean alone повышает
full P(correct) с 19.73% до 29.27%, но accuracy и choice probability
не улучшаются. Residual повышает choice P до 38.14% (Full 37.45%).

## Все собственные domain specialist / 5 benchmarks

Прирост accuracy (п.п.; 2 seeds × 3 recipes, macro по benchmark):

| | L1 | L2 | L3 | L4 |
|---|---:|---:|---:|---:|
| Full | +1.81 | +4.55 | +6.48 | +6.52 |
| Own test mean | +0.91 | -0.49 | -0.47 | -0.61 |
| Test residual | +1.37 | +4.14 | +5.51 | +5.60 |
| LOO residual | +1.34 | +4.11 | +5.48 | +5.58 |
| Dev residual | +1.61 | +4.24 | +5.75 | +5.77 |

Средняя вероятность любой допустимой буквы (сумма full-vocabulary
вероятностей MCQ options; per-item `exp(choice_nll-full_nll)`):

| | L1 | L2 | L3 | L4 |
|---|---:|---:|---:|---:|
| Base | 45.08 | 76.42 | 75.62 | 73.11 |
| Full | 95.34 | 99.69 | 99.86 | 99.89 |
| Test mean only | 95.48 | 99.51 | 99.78 | 99.83 |
| Test residual | 45.58 | 82.34 | 86.92 | 86.86 |

На L4 residual сохраняет около 30.5% энергии и +5.60 из +6.52 п.п.
accuracy. Условный paired question bootstrap (4000 replicates,
fixed seeds/recipes) для mean gain -0.61 [-1.66,+0.39],
residual gain +5.60 [4.16,7.02]. Mean преимущественно передаёт
выходной формат, question-dependent variation сохраняет существенную
часть сигнала выбора правильной буквы. Это результат для независимого
readout intervention, остаток может содержать shared и domain components.

Артефакты: `runs/component-own-mean/full-metrics.csv`, `energy.csv`,
`mean-corpus-analysis.json`, `manifest.json`. Per-item predictions and
hidden caches remain on compute. Код `component_own_mean.py` использовал
исходный pinned snapshot, `runs/component-readout/full_hidden` и
`runs/geometry-study-two-seeds`.
