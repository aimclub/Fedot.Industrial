# FUTURE A6. Восстановление пропусков и прогноз будущего блока

Режим `hybrid` в [fit_interval_fusion](../../fedot_ind/core/models/future/interval_ssl.py)
расширяет [Values](future_interval_ssl.md). Один токенизатор и один fusion
обрабатывают два вида префикса. При обучении каждый вид получает свою временную
линейную голову.

| Вход fusion | Цель | Какие строки участвуют |
|---|---|---|
| Префикс с маской Values | Восстановить искусственно скрытые точки | Все строки батча |
| Префикс с исходной видимостью | По всем токенам в хронологическом порядке предсказать весь следующий блок | Строки с `valid=True` |

После обучения остаются токенизатор и fusion лучшей эпохи. Обе временные головы
и целевые значения в `IntervalFit` не входят. Для получения токенов нового ряда
достаточно префикса и его видимости.

## Пример с независимыми рядами TRAIN

```python
import torch

from fedot_ind.core.models.future.interval_ssl import HybridTarget, IntervalSSLConfig, fit_interval_fusion
from fedot_ind.core.models.future.intervals import prepare_intervals
from fedot_ind.core.models.future.local_context import prepare_local_bundle

train = torch.randn(12, 80, generator=torch.Generator().manual_seed(17))
prefix, suffix = train[:, :60], train[:, 60:]
visible = torch.ones_like(prefix, dtype=torch.bool)
valid = prefix.std(dim=1, correction=0) >= 1e-6
result = fit_interval_fusion(
    prefix, visible, fit=range(10), checkpoint=[10, 11],
    tokenizer="lags", family="film", mode="hybrid",
    hybrid_target=HybridTarget(suffix, valid),
    ssl_config=IntervalSSLConfig(epochs=4, batch_size=4),
)

query = torch.randn(2, 60, generator=torch.Generator().manual_seed(103))
with torch.no_grad():
    inputs = prepare_intervals(query, torch.ones_like(query, dtype=torch.bool))
    tokens = result.fusion(prepare_local_bundle(inputs, result.tokenizer))
assert tokens.shape == (2, 16, 136)
```

## Границы данных

- Подавайте только доступный префикс формы `[N, L]`. Полная длина со скрытым
  суффиксом изменила бы границы интервалов. В `HybridTarget` передайте отдельно
  исходные значения суффикса `[N, H]` и булев вектор `valid` длины N в исходном
  порядке строк. Входы и цели находятся на CPU. Метки классов не нужны.
- Пригодность строки задаёт протокол. В примере воспроизведено правило UCR для
  полных префиксов. Для окон Monash v2 использует `masking="observed"` и заранее
  отбирает окна с известным будущим блоком. Исходные пропуски префикса сохраняются.
- В каждой из непересекающихся частей TRAIN, `fit` и `checkpoint`, нужна хотя бы
  одна пригодная строка. Все H значений её цели должны быть конечными.
  Если в отдельном батче пригодных строк нет, работает только Values.
- Токенизатор подгоняется на `fit`. Центр и делитель для нормализации суффикса
  вычисляются по видимой части соответствующего префикса до искусственного
  маскирования. Суффикс участвует только в расчёте прогнозной ошибки.
- `checkpoint` влияет на выбор эпохи. До вызова функции отделите TEST, сгруппируйте
  дубликаты и исключите пересечение временных окон между частями TRAIN с учётом
  горизонта. По индексам строк функция проверяет только повторы и пересечения
  самих индексов. Режимы `initial` и `values` отклоняют `hybrid_target`.

## Балансировка и выбор весов

Для обеих целей используется Smooth L1. Общая ошибка равна
`L_values + λ × L_future`. Перед первым перемешиванием выбираются первые
`batch_size` пригодных строк `fit` или все пригодные строки, если их меньше.
На первом маскированном виде и исходном префиксе вычисляется
`λ = L_values / max(L_future, 1e-6)`. Этот проход выполняется без градиентов
в режиме обучения с активным dropout, как в v2. Коэффициент фиксируется на весь
запуск. Для выбора весов используется та же сумма на `checkpoint` в режиме оценки.

[Тесты](../../tests/unit/core/models/test_future_hybrid_ssl.py) включают
контрольный пример из `c4e3c688` без aeon, подмену суффиксов и проверку входов
fusion. Полная побайтная сверка с архивом v2 выполняется отдельно на CPU.
