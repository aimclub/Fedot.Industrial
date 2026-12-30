# FUTURE C2 и C2.1. Условные параметры и допуск кандидатов

[SearchSpace](../../fedot_ind/core/models/future/search/space.py) расширяет
[графы C1](future_search_graphs.md) для конкретного набора TRAIN-фолдов.
[SearchAdmission](../../fedot_ind/core/models/future/search/admission.py) проверяет
предложения до обучения. Оба объекта принадлежат одному запуску поиска FUTURE.
Общий каталог операций Industrial остаётся прежним.

## Пример

Для проверки SVD нужна та же зависимость aeon, что и для [токенизатора](future_local_tokens.md).
В примере один искусственный fit-блок. При подборе передайте fit-блоки всех внутренних фолдов.

```python
from dataclasses import replace

import torch

from fedot_ind.core.models.future.intervals import prepare_intervals
from fedot_ind.core.models.future.search.admission import SearchAdmission
from fedot_ind.core.models.future.search.space import SearchSpace

x = torch.randn(12, 128, generator=torch.Generator().manual_seed(42))
fit = prepare_intervals(x, torch.ones_like(x, dtype=torch.bool))
space = SearchSpace([fit], profile="full_series", seed=42)
graph = space.starting_graphs()[0]
config = replace(space.from_graph(graph), mtf_states=6)
tuned = space.to_graph(config)
assert space.verifier()(tuned)
assert space.from_graph(tuned) == config
assert space.prepare(tuned).configuration_id != space.prepare(graph).configuration_id

gate = SearchAdmission(space, limit=72)
candidate = gate.reserve(tuned)
assert candidate is not None and gate.reason(tuned) == "already_queued"
assert space.config(candidate) == config
gate.finish(candidate, success=False)  # Освобождаем резерв без обучения.
assert gate.eligible(tuned)
```

## Граница данных

Вызывающий код передаёт в `prepare_intervals` только доступные значения и маску
видимости строк **fit** каждого фолда на CPU. Исключите checkpoint, отложенные
строки и TEST. Метки и целевые суффиксы для построения пространства не нужны.
Сам адаптер не может определить происхождение переданных строк. В C3 при обучении
Hybrid передавайте в [модель](future_interval_model.md) исходный TRAIN-суффикс.
Модель сама нормирует его по префиксу.

Для `rotate` и `unit` выполняется штатный fit токенизатора с тем же seed.
Если хотя бы на одном фолде численный ранг ниже 128, соответствующий вариант
исключается из сетки, каталога и стартов. В `excluded_layouts` остаются номер
первого такого фолда (с единицы), размер fit и причина. Иные ошибки передаются
вызывающему коду. После проверки пространство не хранит тензоры фолдов.

## Профили и идентичность

| Профиль | Вход | Запись кандидата v2 |
| --- | --- | --- |
| `base` | Префикс, все три режима обучения | Исходная запись C1 с тем же ID |
| `joint` | Префикс с доступным TRAIN-суффиксом | Запись C1 плюс `base_ix` и `params` |
| `full_series` | Целый ряд для классификации, только initial и Values | Те же дополнительные поля, что в joint |

`catalog()` сначала выдаёт доступные базовые конфигурации в порядке v2,
затем варианты с изменениями. `base_ix` всегда указывает позицию в исходных
216 конфигурациях. После фильтрации она может отличаться от позиции в каталоге.
В расширенных профилях даже у базового варианта записывается `params=[]`.
Идентификатор описывает рецепт. Для кэша оценок нужны ещё данные, разбиение,
режим разметки и seed.

Только при создании шести стартов недоступная SVD заменяется случайной проекцией,
а Hybrid для целого ряда заменяется Values. Если два старта совпали, следующий
уникальный вариант берётся из базовых Values в порядке v2. При явном запросе
недоступной конфигурации возникает ошибка.

## Как работают параметры

[Сетки v2](../../fedot_ind/core/models/future/search/parameters.py) определяют
набор мутаций. Допустимые значения самой модели могут быть шире.

| Параметр | Когда меняется | Варианты помимо базового |
| --- | --- | --- |
| MTF и GAF | Только у включённой модальности | MTF 4 → 6 или 8, GAF 8 → 4 |
| Лаги | lags или hydra_lags, длина больше 32 | 2 лага, при длине больше 64 также 4 |
| FiLM | Только FiLM | Масштабы γ и β по 0,25, обе скрытые ширины по 64 |
| Residual | Только Residual | Скалярный α, обе скрытые ширины по 64 |
| Bottleneck | Только Bottleneck | 2 головы внимания, отношение ширин MLP 2 |
| Dropout | Values или Hybrid | 0,1 для FiLM и Residual, 0,2 для Bottleneck |
| Learning rate | Values или Hybrid | 0,0005 |
| Batch size | Values или Hybrid, по максимальному размеру fit | 8 при 9–16 строках, 16 при 17–32, 32 и 16 при большем размере |
| Маскирование | Values или Hybrid, если наборы масок различаются | 20% вместо 25% |

`compile()` проверяет структуру и значения, затем исключает неактивные
параметры. Например, после отключения MTF допустимый остаточный `hp_mtf="mtf8"`
не влияет на ID. Неизвестное значение отклоняется.

## C2.1. Как добавить параметр

В `search_parameters()` объявите параметр один раз. Например, для скорости
обучения используется следующая запись.

```python
from fedot_ind.core.models.future.search import graphs
from fedot_ind.core.models.future.search.parameters import SearchParameter, _ssl_enabled

lr = SearchParameter(
    operation=graphs._SOURCE,
    name="lr",
    target="ssl_config.learning_rate",
    choices=(("lower_lr", 0.0005),),
    active=_ssl_enabled,
)
assert lr.grid().parameter == "hp_lr"
assert lr.grid().values == ("", "lower_lr")
```

В графе пустая строка сохраняет базовое значение. Каждая пара в `choices`
связывает историческое имя с числом или флагом модели. `target` указывает
поле в `IntervalModelConfig.to_dict()`. Для связанной настройки задайте
кортеж путей, например `("fusion_options.gamma_scale", "fusion_options.beta_scale")`.
Оба поля получат одно значение. При обратном преобразовании должны совпасть оба.

Доступность по размеру fit или длине ряда проверяйте перед `yield` в
`search_parameters()`. Условие `active` зависит от базовой конфигурации.
Сохраняйте порядок объявлений для воспроизведения мутаций v2. У одновременно
активных параметров должны различаться имена вариантов и целевые поля.
Проверьте `from_graph(to_graph(config)) == config`, смену ID и отключение
параметра. Пример с `weight_decay` есть только в тестах. В сетку v2 он не входит.

## Допуск и бюджет

1. Передайте `gate.eligible` как `proposal_eligible` структурной мутации
   и `eligible` для `BoundedParameterMutation(space.grids, ...)`.
   Проверка соседей не расходует бюджет.
2. На координаторе вызовите `reserve(graph)` перед запуском оценки.
   При отказе возвращается `None`. Метод `reason(graph)` различает неверный
   граф, дубликат в очереди, готовую оценку, исчерпание бюджета и квот.
3. После оценки вызовите `finish(candidate, success=...)` ровно один раз.
   Ошибка освобождает резерв. Завершённый кандидат повторно не допускается.

Бюджет учитывает очередь и завершённые оценки. По умолчанию SSL-квоты нет.
При `limit=16, ssl_quota=8` допускаются до восьми Values и Hybrid суммарно
и до восьми initial. Отказ происходит до вычисления fitness.
Запуск оптимизатора и обработка исчерпания доступных соседей относятся к C4.

[Тесты C2](../../tests/unit/core/models/test_future_search_admission.py)
