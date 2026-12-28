# FUTURE A9. Одна модель для классификации и прогноза

[FutureIntervalModel](../../fedot_ind/core/models/future/interval_model.py)
обучает один интервальный энкодер. Оба чтения получают одни и те же замороженные
токены. У каждой головы свои параметры и свой набор обучающих строк.
Можно передать только метки, только суффиксы или обе цели. Выбор конфигурации,
разбиение и оценка метрик остаются у вызывающего кода.

## Пример с 20% меток

Пример работает на CPU без aeon. Для краткости взяты лаги и две эпохи Hybrid.
В рабочем протоколе сначала отделяют внешнюю проверку и только затем делят TRAIN.

```python
import tempfile
from pathlib import Path

import torch
from fedot_ind.core.models.future.enums import IntervalTokenizerKind
from fedot_ind.core.models.future.interval_config import IntervalModelConfig
from fedot_ind.core.models.future.interval_model import FutureIntervalModel
from fedot_ind.core.models.future.interval_ssl_config import IntervalSSLConfig

g = torch.Generator().manual_seed(17)
train = torch.randn(20, 64, generator=g)
query = torch.randn(3, 48, generator=g)
config = IntervalModelConfig(
    tokenizer=IntervalTokenizerKind.lags, family="film", mode="hybrid",
    ssl_config=IntervalSSLConfig(epochs=2), seed=17,
)
model = FutureIntervalModel.fit(
    train[:, :48], fit_rows=range(17), checkpoint_rows=[17, 18, 19],
    labeled_rows=[0, 4, 9, 18], labels=["a", "b", "a", "b"],
    suffix=train[:, 48:], config=config,
)
pred = model.predict(query)
assert pred.labels.shape == (3,) and pred.forecast.shape == (3, 16)
assert model.encode(query).shape == (3, 16, 136)

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "future.pt"
    model.save_checkpoint(path)
    restored = FutureIntervalModel.load_checkpoint(path)
    assert torch.equal(restored.encode(query), model.encode(query))
```

## Как выбрать параметры

Подсказки к полям собраны в [IntervalModelConfig](../../fedot_ind/core/models/future/interval_config.py).
В Cursor наведите указатель на класс или метод `fit`. Имена и строковые ключи
доступны в [enums.py](../../fedot_ind/core/models/future/enums.py). Для переноса
настроек через JSON используйте `config.to_dict()` и `IntervalModelConfig.from_dict(data)`.
Для перебора совместимых пар используйте `CLASSIFICATION_PAIRS` и `FORECAST_PAIRS`.

| Компонент | По умолчанию | Настройка |
| --- | --- | --- |
| [Токенизатор](future_local_tokens.md) | `rotate` | Шесть вариантов. Для подгонки Hydra нужен aeon. При недостаточном ранге SVD возвращается ошибка |
| [Модальности](future_local_context.md) | raw и Stats | `mtf_states` и `gaf_bins` независимо включают MTF и GAF. `max_lags` ограничивает число лагов |
| [Fusion](future_interval_fusion.md) | `bottleneck` | `family` и параметры выбранного блока в `fusion_options` |
| [Обучение](future_interval_ssl.md) | `values`, маски `edge` | `initial` сохраняет начальные веса fusion. [Hybrid](future_hybrid_ssl.md) добавляет цель на будущем блоке. Для пропусков используйте `observed` |
| [Классификация](future_interval_classification.md) | `combined` и `ridge` | 11 пар. `pooling_config` применим только к `linear` |
| [Прогноз](future_interval_forecasting.md) | `joint`, `combined` и `huber_ridge` | Четыре пары. Для `history` по умолчанию выбираются `ordered` и `ridge` |

## Границы данных

1. Передайте в `fit` только TRAIN текущего фолда. `prefix` имеет форму
   `[N, L]`, `visible` — булева маска той же формы. Без маски все отсчёты видимы.
   Для Hydra используется float32. В `encode` и `predict` сохраните длину и тип префикса.
2. `fit_rows` и `checkpoint_rows` должны быть непересекающимися и вместе покрывать
   все N строк. Токенизатор и обновления SSL используют только `fit_rows`.
   Остальные строки TRAIN выбирают эпоху. В `initial` можно передать все строки
   в `fit_rows` и пропустить `checkpoint_rows`.
3. После выбора эпохи обе головы обучаются на разрешённых строках всего TRAIN,
   включая строки выбора эпохи. Для частичной разметки передавайте только
   `labels` в порядке `labeled_rows`. В примере классификатор и его стандартизаторы
   видят 4 строки из 20. Отсутствие `labeled_rows` означает полную разметку.
4. `suffix` содержит исходные значения TRAIN формы `[N, H]`. В `initial` и
   `values` он используется только для прогноза. В `hybrid` он обязателен и также
   служит целью SSL. Нормализация использует статистики префикса. Будущие значения
   не входят в токены. `predict` принимает только префиксы и видимость.
5. Группы одинаковых объектов, принадлежность окон рядам и временные отсечки
   проверяйте при разбиении. Каждый обучающий горизонт должен заканчиваться
   не позже отсечки. По одним тензорам модель не может проверить происхождение строк.

`encode` возвращает тензор `[N, 16, D]`. В `predict` каждый пакет проходит через
fusion один раз. Поля `labels` и `forecast` содержат массивы NumPy, для отсутствующей
задачи возвращается `None`. В `joint` нужны полные префиксы, прогноз остаётся
в нормализованных единицах. В `history` прогноз возвращается в исходном масштабе.
Отбор окон для Monash, сезонный запасной прогноз и расчёт MASE выполняются отдельно.

## Сохранение и проверка

[Формат версии 2](../../fedot_ind/core/models/future/_interval_checkpoint.py)
содержит конфигурацию, сетку и масштабы, длину префикса, горизонт, порядок
модальностей, банк токенизатора, веса fusion, историю выбора эпохи, статистики
чтений, кодировку классов и параметры обученных голов. Сохраняются и веса
`initial`. Загрузка использует `torch.load(weights_only=True)` на CPU.
Метки классов сохраняются как байты с указанием типа NumPy. Для массивов
`object` используется список значений Python. Загрузчик также читает файлы
версии 1 со списками меток, совместимыми с `weights_only=True`.
Буферы токенизатора загружаются с сохранёнными типами независимо от
текущего значения `torch.get_default_dtype()`.
Для предсказания достаточно файла, совместимого окружения и новых префиксов.
Файл предназначен для инференса. Обучающие окна, декодеры SSL, состояние
оптимизатора и архив поиска в него не входят.

[Тесты](../../tests/unit/core/models/test_future_interval_model.py) проверяют
216 конфигураций, обе задачи, изоляцию целей, сохранение и загрузку в отдельном
процессе. При обновлении scikit-learn повторите проверку всех голов, включая
восстановление кодировки классов RidgeClassifier.
