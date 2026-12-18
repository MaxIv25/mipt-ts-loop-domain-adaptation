# Перенос readout между обучающими доменами

Завершён 18.12.2026 в 11:54 МСК. Все карты применяются к post-norm
last-token состоянию отдельного выхода, с замороженным lm_head.
Состояния Base и исходных адаптеров сохранены в
`runs/component-readout/full_hidden`. Test включает 4473 вопроса,
5 benchmarks, 4 exits. Сравнение с actual source и actual target
по одинаковым вопросам.

## Малый перенос (24 expanded адаптера)

12 направленных пар, включая mixed, одинаковый recipe и seed, все
3 recipes, оба seed. Fit на 576 balanced dev state pairs,
или 192 target-domain dev для target-specific variants.
Обучены scalar delta, PCA32 ridge delta, full affine identity-residual
maps (hidden и delta), hidden shuffled null, logit MSE maps,
masked teacher KL (hidden/logits) и supervised gold CE на dev.
Выбор параметров choice maps на отложенной части dev, без test labels.

Macro по 6 направленным парам med/math/science и target benchmarks:
финальная Base 63.67%, Source 67.92%, Target 69.70%.
Scalar delta 67.89%, affine hidden 64.43%, logit affine 67.34%,
teacher KL logits 67.49%, supervised target-dev 65.55%.
При этом full affine hidden map объяснял около 92.1% энергии
изменения target на его test. Хорошая MSE реконструкция состояния
не обеспечивает восстановление accuracy.

## Масштабированный перенос (Standard, два seed)

Из immutable expanded pool отобраны 2048 train вопросов каждого исходного
домена (seed selection 2028 + domain index), всего 6144.
Исходные 576 dev для независимой валидации. Train state captures
из того же pinned Ouro/LoRA. Mixed включён в pairs.
Fit teacher paired states supervised with MSE, letter logit MSE,
teacher choice KL; supervised CE на 2048 target-train вопросах
(для mixed pooled 6144). Все heads линейные, output corrections,
без изменения backbone.

Macro target-domain accuracy, выход 4, Standard, два seed.
В скобках доля target gain над Base 63.67%.

| Model / map | Accuracy |
|---|---:|
| Actual source | 68.51% (76.6%) |
| Actual target | 69.99% (100%) |
| Scalar delta | 68.60% (78.0%) |
| Hidden affine MSE | 67.62% (62.5%) |
| Letter ridge | 67.87% (66.5%) |
| Teacher KL | 68.14% (70.7%) |
| Supervised target train CE | 67.15% (55.1%) |

Teacher KL paired question bootstrap (fixed two Standard seeds):
target−source +1.48 [0.48,2.47] п.п.,
mapped−source −0.37 [−1.02,0.30],
mapped−target −1.85 [−2.75,−0.93]. Exploratory 95% intervals.
Оценка восстановления target-source gap у scalar около 6%, при малых
различиях между source/target отношение нестабильно. Source уже имеет
значительную часть target gain; относить её к линейной карте нельзя.

| Pair | Source | Target | Scalar | Hidden MSE | Teacher KL | Supervised |
|---|---:|---:|---:|---:|---:|---:|
| Med→Math | 60.22 | 61.10 | 59.77 | 58.93 | 58.76 | 58.74 |
| Med→Science | 89.21 | 87.88 | 89.51 | 89.16 | 89.76 | 89.12 |
| Math→Med | 57.63 | 60.98 | 58.22 | 56.34 | 56.99 | 56.67 |
| Math→Science | 87.63 | 87.88 | 87.76 | 87.84 | 87.67 | 87.24 |
| Science→Med | 57.48 | 60.98 | 57.52 | 55.33 | 56.09 | 52.87 |
| Science→Math | 58.88 | 61.10 | 58.83 | 58.09 | 59.55 | 58.26 |

Для Med/Math target, benchmark macro равномерно по исходному и MMLU;
Science — ARC. Проверенные линейные карты не воспроизводят устойчивое
преимущество target specialists, несмотря на выраженную геометрическую
близость. Это заключение ограничено изученными линейными параметризациями
и objective/device/data protocol.

## Артефакты

Remote: `runs/component-linear-transfer`, `runs/component-logit-transfer`,
`runs/component-choice-transfer`, `runs/component-large-transfer`;
manifest, full-metrics.csv, transfer-energy/selected-fit, bootstrap.
`runs/component-large-transfer/train_hidden` содержит BF16 captures
6 144 train prompts (compute host only). Summary generation:
`component_linear_report.py --root ... --previous runs/component-readout`.
Own-mean results: `runs/component-own-mean`.
Router masks: `runs/router-study`, все 4 режима × final/intermediate
checkpoints. Финальный snapshot `runs/combined-summary`.
