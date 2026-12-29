# FUTURE C1. Графы поиска Industrial

[Модуль поиска](../../fedot_ind/core/models/future/search/graphs.py) переводит
базовую конфигурацию [интервальной модели](future_interval_model.md) в граф GOLEM
и обратно. Такой граф описывает одно общее представление для классификации и
прогноза. Industrial может менять операции и их параметры до обучения модели.
Импорт модели не создаёт каталог и не загружает поиск.

## Пример

```python
from fedot_ind.core.models.future.interval_config import IntervalModelConfig
from fedot_ind.core.models.future.search.graphs import (
    catalog, from_graph, graph_verifier, prepare, starting_graphs, to_graph,
)

config = IntervalModelConfig(tokenizer="rotate", family="film", mode="hybrid", mtf_states=4)
graph = to_graph(config)
verifier = graph_verifier()
assert verifier(graph), verifier.last_report
candidate = prepare(graph)
assert from_graph(candidate.graph) == config
assert len(catalog()) == 216
assert len(starting_graphs()) == 6
```

## Как устроен граф

```text
                 ┌─ токенизатор ─┐
ряд (режим SSL) ─┤               ├─ fusion ─ combined ─ Ridge + Huber–Ridge
                 └─ контекст ────┘
```

Обе ветви получают один и тот же узел источника. При разборе графа роли
определяются по операциям и связям. Порядок хранения узлов и порядок двух
входов fusion могут меняться. В графе ровно шесть узлов.

| Часть | Выбор в базовом каталоге v2 |
|---|---|
| Токенизатор | У Hydra четыре значения `layout`. Они соответствуют `hydra` → `counts_128`, `filter_events` → `counts_events_256`, `rotate` → `rotate`, `unit` → `unit`. Операции `hydra_lags` и `lags` не принимают `layout` |
| Контекст | Stats всегда включены. Флаги `mtf` и `gaf` независимо добавляют MTF с 4 состояниями и GAF с 8 бинами |
| Fusion | `film`, `residual`, `bottleneck` |
| Обучение | `initial` без SSL, `values` или `hybrid` до 40 эпох |

Итого 6 × 4 × 3 × 3 = 216 представлений. На этом этапе обе головы используют
чтение combined. Для графа с общей головой сохранён тип задачи Industrial
`classification` из v2. Голову прогноза задаёт та же запись конфигурации.

## Допустимость и идентичность

- `graph_verifier()` передаёт все десять операций, включая опциональный контекст,
  в [локальный каталог](optimizer_capability_index.md) до создания валидатора.
  Индекс доступен через `verifier.capability_index`. Регистрация в FEDOT не требуется.
- При замене операции GOLEM может оставить новый узел без параметров.
  Для каждого пропущенного ключа берётся первое значение из `GRIDS`.
  Для источника это `initial`, для Hydra — `counts_128`, для обоих флагов — `False`.
  Неизвестные ключи, неактивные параметры и значения другого типа отклоняются.
- `prepare()` создаёт отдельный граф с явными параметрами. Его
  `configuration_id` вычисляется из канонической JSON-записи v2. Например,
  вариант `rotate` кодируется как Hydra с модификатором `["rotate"]`.
  Порядок каталога влияет на разрешение равенств. Шесть стартов занимают
  позиции 0, 162, 205, 120, 140 и 52 при нумерации с нуля.
- `to_graph()` принимает только базовые настройки каталога. Например, модель
  поддерживает MTF с 6 состояниями, но один флаг `mtf` не передаёт их число.
  Попытка такого преобразования вызывает ошибку, чтобы две разные модели
  не получили один идентификатор. Параметры запуска, включая seed фолда,
  задаются после `from_graph()`. Для кэша оценок дополнительно нужны данные,
  разбиение, доступные метки и настройки запуска.

[Тесты C1](../../tests/unit/core/models/test_future_search_graphs.py) проверяют
порядок идентификаторов по экспорту v2 из коммита `c4e3c688`, стартовые графы,
обратимость и изоляцию операций. Допуск по данным, оценка на TRAIN и выбор
финальных голов выполняются за пределами этого модуля.
