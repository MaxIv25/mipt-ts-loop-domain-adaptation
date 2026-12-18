# Additive readout общей и остаточной компонент

Проверено на всех 4473 тестовых вопросах пяти benchmarks, 4 выходах,
24 expanded адаптерах (2 seeds × 3 recipes × 4 train variants). Probe
из 960 тестовых вопросов использован первым для smoke. Полный запуск
завершился 18.12.2026 в 11:01 МСК.

## Протокол

Извлекаются post-norm last-token состояния base и адаптированного Ouro
на каждом лупе. Общая компонента C и остаток R удовлетворяют
`delta = C + R` с численной погрешностью FP32.
Оцениваем замороженный lm_head на `h_base`, `h_base + delta`,
`h_base + C` и `h_base + R`. Каждый выход независим, вмешательства
в состояние не передаются следующим лупам. Letter choice argmax,
арифметическая средняя full P(correct letter), choice P и NLL.

- pca32: проекция delta на общее uncentered 32-dimensional dev
  подпространство, fitted на средних возмущениях шести специалистов.
- dev_mean: фиксированный средний вектор по dev соответствующего
  input domain; для MMLU — MedQA/AQuA dev.
- query_mean: среднее delta трёх противоположного seed специалистов на
  данном вопросе. query_direction — проекция delta целевого адаптера
  на это направление. Оба варианта используют другие экспертные
  forward и могут реализовывать logit-ensembling.
- pca32_norm: sensitivity control, масштабирование состояния до нормы
  полной LoRA.

На 500 реконструированных base/full сочетаниях accuracy (включая
все выходы) в точности совпала с предыдущим mask eval.
Максимальное абсолютное расхождение full P 3.99e-5.

## Результаты собственного домена

Macro average по пяти benchmarks и для каждого своей domain-specialist
LoRA, шести конфигурациям (3 recipes × 2 seeds).
Разность accuracy относительно Base в процентных пунктах.

| Компонента | L1 | L2 | L3 | L4 |
|---|---:|---:|---:|---:|
| Full LoRA | +1.81 | +4.55 | +6.48 | +6.52 |
| PCA32 common | +2.02 | +4.30 | +6.28 | +6.11 |
| PCA32 residual | -0.95 | -1.06 | -1.40 | -1.34 |
| Dev mean common | +0.76 | +0.46 | +0.54 | +0.27 |
| Dev mean residual | +1.36 | +3.93 | +5.33 | +5.79 |
| Query mean common | +2.98 | +5.28 | +6.70 | +6.73 |
| Query projection common | +2.90 | +5.21 | +6.73 | +6.82 |
| PCA32 norm matched common | +2.04 | +4.35 | +6.30 | +6.02 |
| PCA32 norm matched residual | -0.93 | -0.96 | -1.44 | -1.33 |

На L4 условный paired question bootstrap (4000 replicates, resampling
within benchmark, averaged over fixed 2 seeds × 3 recipes):
common-minus-base +6.11 [4.71, 7.49] п.п.; residual-minus-base -1.34
[-2.60, -0.06]; common-minus-full -0.41 [-1.02, 0.19].
Интервалы exploratory, оценивают изменчивость тестовых вопросов,
а не популяцию seed; формальная equivalence не проверялась.

Full P(correct) на L4: full +22.77 п.п., PCA32 common +23.64,
residual +0.82. Dev mean +11.51 full P, +0.02 choice P и
+0.27 accuracy; фиксированный сдвиг влияет главным образом на
ответный формат, а question-dependent shared subspace сохраняет
выигрыш в выборе ответа.

Общее подпространство — общие направления, но коэффициенты конкретного
адаптера в них отличаются. Поэтому данные поддерживают локализацию
readout gains в общей low-dimensional геометрии, а не отсутствие
доменной специфичности. Интервенция не проверяет необходимость
residual внутри рекуррентных вычислений.

## Артефакты и воспроизводимость

Compute: `runs/component-readout` (манifest scopes, хеши исходных
дельт и кода, full-metrics.csv, probe-metrics.csv, full-readout-verification.json,
bootstrap-own-domain.json, gzip per-item predictions для base/full/pca).
Компактные таблицы и графики можно сформировать
`python component_readout_report.py --root runs/component-readout --scope full`.
Full hidden states (точное BF16 хранение) остаются на compute.

Скрипты `component_readout.py`, `component_readout_score.py`,
`component_readout_bootstrap.py`, `component_readout_report.py`.
Параметр --snapshot указывает исходный pinned Ouro snapshot.
