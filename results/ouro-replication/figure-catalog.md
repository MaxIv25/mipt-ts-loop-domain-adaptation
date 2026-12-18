# Графики

- figures/geometry-domain-gap.png. Три панели: mean cosine δh,
  mean cosine ΔWx и explained energy скалярного переноса. Пары
  специалистов одного training recipe, macro mean test. Линия разного
  домена одного seed почти совпадает с линией разных seed. Разрыв
  накопленных эффектов уменьшается, локальное различие сохраняется.
  Нет полос CI между seed (всего два seed). Источники: geometry/hidden-similarity.csv,
  functional-summary.csv, hidden-linear-transfer.csv.
- figures/mixed-mask-replication.png. Разность финальной accuracy и full
  P(correct) между масками 1100 и 0011. Столбцы — средние двух seed,
  точки — отдельные seed. Для MMLU условные интервалы отдельно в
  bootstrap-mmlu-mixed.json; график не изображает доверительные интервалы.
- geometry/figures/two-seeds-{all,dropout,pair}-pca.png. Общий PCA dev,
  проекция held-out средних δh по вопросам. Линии — разные seed.
  Первые две компоненты сохраняют 32.4% центрированной dev дисперсии.
- geometry/figures/two-seeds-hidden-cosine.png. Cosine δh для одной
  конфигурации между seed, по тестам и выходам. Это проверка стабильности.
