# Доменная адаптация рекуррентных LLM

**Ouro-1.4B · LoRA · геометрия скрытых состояний**

Курсовой проект по анализу временных рядов, МФТИ, декабрь 2026.

**Максим Иванов · Арсений Гжибовский**

[Презентация (PDF)](presentation/main.pdf) · [Сценарий защиты](presentation/TALK.md) · [Итоговый аналитический отчёт](results/ouro-replication/analysis-report.md) · [Все результаты](results/ouro-study-final/README.md) · [Литература](LITERATURE.md)

---

Исследуем, как адаптация к предметной области изменяет внутреннюю траекторию рекуррентной языковой модели. Управляем положением LoRA в четырёх повторных проходах Ouro, сравниваем специалистов и смешанное обучение, а затем проверяем, какие направления изменений скрытого состояния влияют на выбор правильного ответа.

| Backbone | Обучение | Оценка | Анализ геометрии |
| :--- | :--- | :--- | :--- |
| Ouro-1.4B, 4 прохода | 24 expanded LoRA, 2 seed | 5 тестов, 4 473 вопроса | 1 536 общих вопросов, 576 dev + 960 test |

## Основные результаты

### 1. Положение LoRA влияет на качество

При одинаковом числе активных обновлений `1100` чаще выигрывает у `0011` — на **41 из 60** сочетаний конфигурации и теста accuracy выше в обоих seed. Средний эффект +1,64 п.п. Результат зависит от бенчмарка и метрики. Для mixed Standard разность эффекта MMLU Med и MMLU Math по полной вероятности правильной буквы составляет +2,01 п.п. (95% CI [0,91; 3,19]), по accuracy −2,82 п.п. (CI [−5,99; 0,26]).

### 2. Локальные действия доменно-специфичны, накопленные сдвиги сближаются

К четвёртому проходу cosine similarity между накопленными сдвигами специалистов разных доменов увеличивается с **0,636 до 0,894**. Cosine локальных действий LoRA на фиксированном входе базовой модели остаётся около 0,11–0,12. Для специалистов одного домена между seed соответствующие значения выше.

![Сходство накопленных сдвигов и локальных преобразований по проходам](presentation/figures/geometry.png)

*Средние по пяти тестовым наборам, трём режимам обучения и парам специалистов между seed. Оба адаптера получают одни и те же вопросы. Для локального действия фиксируется вход base.* [Матрицы по доменам и recipes](results/ouro-replication/geometry/domain-matrices-by-method.md).

### 3. Общий базис скрывает полезную доменную специфику

Замороженная `lm_head` считывает базовое состояние с добавленным полным сдвигом, его общим компонентом или остатком. Общий dev-базис из 32 направлений сохраняет почти весь прирост accuracy, а зависящие от домена коэффициенты внутри него оказываются функционально важны.

| Вмешательство на выходе 4 | Δ accuracy к Base |
| :--- | ---: |
| Full LoRA | +6,52 п.п. |
| Постоянный собственный средний вектор | −0,61 п.п. |
| Остаток после вычитания среднего | +5,60 п.п. |
| Общая PCA-32 проекция | +6,11 п.п. |
| Ортогональный остаток PCA-32 | −1,34 п.п. |

При замене своего остатка на остатки других специалистов с общим cross-seed anchor преимущество своего остатка составляет +1,73 п.п. Внутри PCA-32 эффект +1,48 п.п., снаружи +0,26 п.п. Напрямую оценённая разность этих эффектов составляет +1,21 п.п. (95% CI [0,24; 2,18]).

![Чувствительность к размерности общего базиса и перенос остатков между seed](presentation/figures/rank-swap.png)

*Макросредние по пяти тестам, двум seed и трём режимам обучения. Разложение, swap и rank sweep описаны в [COMPONENT_READOUT.md](COMPONENT_READOUT.md), [COMPONENT_OWN_MEAN.md](COMPONENT_OWN_MEAN.md) и [COMPONENT_RANK_SWAP.md](COMPONENT_RANK_SWAP.md).*

### 4. Линейное сходство ограниченно переносит качество

На отдельной выборке из 6 144 train-вопросов обучили линейные карты между состояниями разных экспертов. На четырёх проходах проверили MSE по состояниям, перенос по логитам, distillation и SFT коррекции. На выходе 4 средний исходный эксперт достигает 68,51%, целевой — 69,99%. Скалярный перенос достигает 68,60%, Hidden MSE — 67,62%, Teacher KL — 68,14%. Преимущество целевого эксперта в этих экспериментах сохраняется. [Подробности и все направленные пары](LINEAR_TRANSFER.md).

## Результаты на бенчмарках

Accuracy, финальный выход, обычный Standard LoRA, среднее двух expanded seed. Свой эксперт выбирается по заранее заданному домену теста. Mixed имеет сопоставимый бюджет входных токенов.

| Benchmark | N | Base | Свой эксперт | Mixed |
| :--- | ---: | ---: | ---: | ---: |
| MedQA USMLE | 1 273 | 41,08% | **50,55%** | 48,19% |
| AQuA-RAT | 254 | 46,46% | **54,72%** | 53,94% |
| ARC-Challenge | 1 172 | 84,30% | 87,88% | **89,89%** |
| MMLU Med | 710 | 65,92% | **71,41%** | 69,23% |
| MMLU Math | 1 064 | 59,96% | 67,48% | **67,58%** |

[Маски, четыре выхода и оба seed (CSV)](results/ouro-replication/replicated-metrics.csv) · [Разности early−late](results/ouro-replication/early-minus-late.csv) · [Статистическое приложение](results/ouro-replication/stats-appendix.md) · [Роутеры и их маски](results/ouro-replication/router-mask-tables.md).

## Экспериментальный протокол

### Четыре состава данных

| LoRA | Источники expanded train | Answer labels | Входные токены |
| :--- | :--- | ---: | ---: |
| Med | MedQA, MedMCQA | 5 247 | 720 133 |
| Math | AQuA-RAT, GSM8K (MCQ) | 7 861 | 720 119 |
| Science | ARC-Challenge, SciQ, OpenBookQA | 17 368 | 720 038 |
| Mixed | Смесь трёх доменов | 7 777 | 720 106 |

Источники и отбор данных закреплены в [baseline.json](baseline.json), [lora.json](lora.json) и [expanded_data.json](expanded_data.json). Фактические бюджеты см. в [training_runs.csv](results/ouro-study-final/training_runs.csv). Обучение использует только целевую букву, GSM8K преобразован в MCQ, тексты rationale не входят в промпт. Бюджет выровнен по входным токенам; различие числа размеченных ответов сохраняется. Base — закреплённая [ревизия Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1), rank 16, адаптируются только общие `q_proj` и `v_proj`.

### Три режима обучения и четыре основные тестовые маски

| Режим | Применение LoRA при SFT |
| :--- | :--- |
| Standard | Все четыре прохода |
| Loop Dropout | Независимое маскирование с p=0,5 и inverse-survival rescale |
| Fixed Pair | Ровно два активных прохода, пары варьируются при обучении |

| Маска | L1 | L2 | L3 | L4 |
| :--- | :---: | :---: | :---: | :---: |
| `0000` Base | · | · | · | · |
| `1111` Full | ● | ● | ● | ● |
| `1100` Early | ● | ● | · | · |
| `0011` Late | · | · | ● | ● |

Все четыре прохода backbone выполняются. При каждой маске после прохода t считывается нормализованное состояние последнего токена. Метрики — accuracy по допустимым буквам, средняя вероятность правильной буквы условно на вариантах (choice P) и по всему словарю (full P), NLL. В двухсидовой репликации меняется seed инициализации и случайности масок при фиксированном train pool и порядке примеров. Роутеры frozen/joint и ранний пилот составляют отдельные серии с seed 2026.

### Интерпретация

Состояния Ouro рассматриваются как короткая многомерная траектория по рекуррентной глубине. Помимо косинусов и линейного переноса измеряем эффекты intervention в readout. Выводы относятся к одному backbone, MCQ и двум фиксированным training seeds. Paired bootstrap оценивает изменчивость вопросов при фиксированных запусках. Для причинной интерпретации роли состояний в последующих проходах потребуется вмешательство до следующих вычислений, а для проверки конкретных шагов рассуждений — задачи с контролируемой композицией фактов.

## Воспроизведение

### Работа с опубликованными результатами

Для сборки графиков нужны Python, NumPy, pandas и Matplotlib. Для презентации — XeLaTeX с Beamer и пакетами из `presentation/brainlab-theme.tex`.

```bash
# Проверка лёгких CPU-тестов
python3 -m unittest discover -s tests -v

# Пересобрать фигуры из сохранённых CSV, JSON и PCA-координат
python3 presentation/figures/slide_figures.py

# Пересобрать PDF и оглавление
cd presentation
xelatex -halt-on-error main.tex
xelatex -halt-on-error main.tex
```

### Полный эксперимент на GPU

Python 3.11–3.12, `uv sync`, одна выделенная CUDA-карта (в экспериментах H200). Ревизии модели, источников и хеши проверяются загрузчиками.

```bash
uv sync
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1
.venv/bin/python evaluate.py --prepare-only
# Внутри выделения с одной GPU и соответствующим CUDA_VISIBLE_DEVICES
.venv/bin/python evaluate.py --out runs/base
python3 verify.py runs/base
```

Далее используйте следующие входные точки вместе с протоколами к ним.

| Этап | Код | Документация |
| :--- | :--- | :--- |
| Подготовка данных и базовая оценка | [`evaluate.py`](evaluate.py), [`mcq.py`](mcq.py), [`expanded_data.py`](expanded_data.py) | [BASELINE.md](BASELINE.md) |
| Пилот LoRA и мониторинг сходимости | [`train_lora.py`](train_lora.py), [`measure_convergence.py`](measure_convergence.py) | [LORA.md](LORA.md), [графики сходимости](results/ouro-1.4b-lora-pilot/convergence.md) |
| Expanded SFT, маски и повторение второго seed | [`run_mask_study.py`](run_mask_study.py), [`masked_eval.py`](masked_eval.py), [`seed_replication.py`](seed_replication.py) | [NEXT_RUNS.md](NEXT_RUNS.md), [GEOMETRY.md](GEOMETRY.md#репликация-с-seed-2027) |
| Frozen и joint router | [`router_study.py`](router_study.py), [`router_modules.py`](router_modules.py) | [ROUTER.md](ROUTER.md) |
| Захват состояний и геометрия | [`geometry_capture.py`](geometry_capture.py), [`geometry_second_seed.py`](geometry_second_seed.py), [`residual_geometry.py`](residual_geometry.py) | [GEOMETRY.md](GEOMETRY.md), [RESIDUAL_GEOMETRY.md](RESIDUAL_GEOMETRY.md) |
| Readout-интервенции | [`component_readout.py`](component_readout.py), [`component_own_mean.py`](component_own_mean.py), [`component_rank_swap.py`](component_rank_swap.py) | [COMPONENT_READOUT.md](COMPONENT_READOUT.md), [COMPONENT_RANK_SWAP.md](COMPONENT_RANK_SWAP.md) |
| Линейный перенос между экспертами | [`component_large_transfer.py`](component_large_transfer.py), [`component_large_choice_fit.py`](component_large_choice_fit.py) | [LINEAR_TRANSFER.md](LINEAR_TRANSFER.md) |

### Архив артефактов

| Путь | Содержимое |
| :--- | :--- |
| [`presentation/`](presentation/) | PDF защиты, сценарий, LaTeX, графики и исходные скрипты |
| [`results/ouro-study-final/`](results/ouro-study-final/) | Срез pilot/expanded/router, включая accuracy, probability, train logs, бюджеты и MMLU |
| [`results/ouro-replication/`](results/ouro-replication/) | Два seed, маски, матрицы сходства, bootstrap, PCA/readout, rank sweep и все варианты линейного переноса |
| [`results/ouro-1.4b-zero-shot/`](results/ouro-1.4b-zero-shot/) | Исходный замер base и per-item буквенные предсказания |
| [`results/ouro-1.4b-lora-pilot/`](results/ouro-1.4b-lora-pilot/) | Ранние пилотные адаптеры, loss и dev-метрики |

Манифесты и таблицы содержат ревизии кода, seed, хеши чекпоинтов и исходных предсказаний. Сохранены исходные отрицательные результаты и экспериментальные контролируемые сравнения. Большие чекпоинты, полные тензоры состояний, HF-кеш и рабочие каталоги `runs/` хранятся на compute host; в репозитории опубликованы компактные результаты, графики и код для их воспроизведения.

## Литература

- [Scaling Latent Reasoning via Looped Language Models (Ouro, 2025)](https://arxiv.org/abs/2510.25741) — повторное применение общего стека и масштабирование латентного вычисления.
- [Loop Dropout (2026)](https://arxiv.org/abs/2609.34218) — маскирование применений LoRA с rescale для более равномерной адаптации по проходам.
- [Do Loops Count as Reasoning Steps? (2026)](https://arxiv.org/abs/2612.25599) — более поздние проходы часто усиливают уже лидирующий токен.
- [Depth Without Composition (2026)](https://arxiv.org/abs/2612.17704) — рост качества извлечения отдельных фактов совместим с ограниченной two-hop композицией.
- [LoRA (2021)](https://arxiv.org/abs/2106.09685) — низкоранговые обновления весов.

[Развёрнутый обзор и связь работ с нашим протоколом](LITERATURE.md).
