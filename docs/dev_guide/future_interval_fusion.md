# FUTURE A4. Объединение локальных признаков

[IntervalContextFusion](../../fedot_ind/core/models/future/interval_fusion.py) принимает
[набор потоков A3](future_local_context.md) и возвращает общие токены формы
`[batch, 16, D]`. Ширина D берётся из `raw` и включает поля лагов, видимости
и дополнение. Например, у `lags` для ряда длиной 61 она равна 136.

```python
from fedot_ind.core.models.future.enums import IntervalFusionMethod
from fedot_ind.core.models.future.interval_fusion import IntervalContextFusion
from fedot_ind.core.models.future.intervals import prepare_intervals
from fedot_ind.core.models.future.local_context import prepare_local_bundle
from fedot_ind.core.models.future.local_tokens import LocalTokenizer

tokenizer = LocalTokenizer("lags")
inputs = prepare_intervals(x, visible)
streams = prepare_local_bundle(inputs, tokenizer, mtf_states=4, gaf_bins=8)
fusion = IntervalContextFusion(streams, family=IntervalFusionMethod.bottleneck, num_heads=4)
tokens = fusion.eval()(streams)
```

В примере используются начальные веса. Модуль создаётся один раз. Конструктор
запоминает порядок и формы потоков без самих наблюдений. При смене маски нужно
заново подготовить потоки с тем же токенизатором и вызвать тот же экземпляр fusion.

## Контракт

Порядок входов фиксирован для каждого экземпляра. За `raw` идут `stats`, затем
опциональные `mtf` и `gaf`. У каждого контекста своя линейная проекция в D.
Размер батча может меняться. Подмена MTF на GAF с той же шириной, перестановка
потоков или изменение числа интервалов приводят к ошибке. В расчёт входят только
тензоры модальностей. Метки и будущий горизонт не используются.

Параметр `family` принимает `IntervalFusionMethod` или его строковое значение.
В конфигурациях можно продолжать использовать строки из таблицы.

| `family` | Связь интервалов | Параметры блока |
|---|---|---|
| `film` | Контекст своего интервала задаёт масштаб и сдвиг основного токена | `context_hidden_dim`, `film_hidden_dim`, `gamma_scale`, `beta_scale`, `dropout` |
| `residual` | Контекст и основной токен задают поправку и её вес α в том же интервале | `context_hidden_dim`, `delta_hidden_dim`, `alpha_is_vector`, `dropout` |
| `bottleneck` (по умолчанию) | Основные токены обращаются ко всем контекстам видимого входа и взаимодействуют между собой | `num_heads`, `mlp_ratio`, `dropout` |

Для FiLM и Residual оси батча и интервалов временно объединяются. Для Bottleneck
к проекциям прибавляются синусоидальные позиции и обучаемые векторы модальностей.
Ключи и значения идут по интервалам, внутри каждого интервала — по модальностям.
Число голов внимания должно делить D. После блока применяется LayerNorm.
Внимание охватывает весь поданный префикс, поэтому прогнозируемый суффикс
нужно отсечь до [подготовки интервалов](future_intervals.md).

## Добавление метода

Добавьте значение в `IntervalFusionMethod` и запись в `_FUSIONS`.
Запись связывает инициализацию весов, расчёт выхода и при необходимости
проверку параметров до создания проекций. Блоки, обрабатывающие интервалы
независимо, могут переиспользовать `_pointwise`. Параметры и буферы
регистрируются на самом `IntervalContextFusion`, чтобы сохранить ключи весов.
Реестр глобальных методов `FusionMethod` остаётся отдельным.

## Совместимость с v2

Используются блоки из `fedot_ind.neural.fusion`. Только при создании локального
FiLM последние линейные слои γ, затем β получают веса из N(0, 0.001²) и нулевые
смещения. У Residual смещение последнего слоя α равно −4. Для восстановления
нужно сохранить параметры конструктора и схему потоков вместе с `state_dict`,
затем загрузить веса в экземпляр с той же конфигурацией. Это относится и к
режиму без SSL.

[Тесты](../../tests/unit/core/models/test_future_interval_fusion.py) проверяют
формы, порядок, область действия поправки, инициализацию, градиенты и загрузку
после шага оптимизатора. Критерий переноса из `c4e3c688` на эталонном CPU —
побайтное совпадение весов, состояния генератора, выходов, градиентов и
результата шага AdamW при совпадающих входах, настройках и seed.
