# Локальный каталог операций для поиска Industrial

[IndustrialGraphVerifier](../../fedot_ind/core/optimizer/graph_validation/verifier.py)
принимает необязательный аргумент `capability_index`. Он позволяет проверять и
изменять графы GOLEM, операции которых известны только вызывающей стороне.
Каталог действует в рамках конкретного поиска. Подготовку графа к оценке и
вычисление fitness по-прежнему задаёт вызывающая сторона.

## Пример

Добавьте все варианты замены в каталог до создания `GraphGenerationParams`
и `IndustrialGraphVerifier`. Фабрика узлов получает список доступных имён,
а валидатор сохраняет копию каталога. В примере `encoder_alt` может заменить
`encoder`, поскольку их входы и выходы совместимы.

```python
from dataclasses import replace

from golem.core.adapter import IdentityAdapter
from golem.core.optimisers.advisor import DefaultChangeAdvisor
from golem.core.optimisers.graph import OptGraph, OptNode
from golem.core.optimisers.optimizer import GraphGenerationParams

from fedot_ind.core.optimizer.graph_validation import (
    IndustrialGraphVerifier, NodePosition, OperationCapabilities, OperationKind,
)

encoder = OperationCapabilities(
    'encoder', OperationKind.TRANSFORM, ('ts',), ('features',), ('classification',),
    allowed_positions=(NodePosition.PRIMARY,), max_parents=0,
)
head = OperationCapabilities(
    'predictor', OperationKind.MODEL, ('features',), ('predictions',), ('classification',),
    allowed_positions=(NodePosition.ROOT,), min_parents=1, max_parents=1,
)
alternative = replace(encoder, name='encoder_alt')
index = {op.name: op for op in (encoder, alternative, head)}
params = GraphGenerationParams(
    adapter=IdentityAdapter(), advisor=DefaultChangeAdvisor('classification'),
    available_node_types=tuple(index),
)
params.verifier = IndustrialGraphVerifier(
    adapter=params.adapter, task_type='classification', input_data_type='ts',
    capability_index=index,
)
graph = OptGraph(OptNode('predictor', nodes_from=[OptNode('encoder')]))
assert params.verifier(graph)
```

Передайте `params` оптимизатору как `graph_generation_params`. Если состав
каталога изменился, пересоздайте параметры генерации графа и валидатор.

## Правила разрешения операций

| Аргумент | Проверка графа | Планирование мутаций |
|---|---|---|
| Не передан или `None` | Штатные описания Industrial и метаданные узлов | Сохраняется поиск по каталогу Industrial и операциям FEDOT |
| Передано отображение | Локальные описания заменяют штатные. Для узлов с собственными метаданными сохраняются правила адаптера | Доступны только объявленные операции из пула фабрики узлов |
| Передан `{}` | У обычного `OptNode` без метаданных операция неизвестна | Пул предложений пуст |

Ключ должен совпадать с полем `name` объекта `OperationCapabilities`.
В локальных именах операций нельзя использовать `/`. При проверке графа
адаптер отбрасывает этот символ и всё после него, поэтому `encoder/a`
совпало бы с `encoder`. Для разных операций используйте, например, `encoder_a`
и `encoder_b`.

Валидатор сохраняет копию отображения и предоставляет её только для чтения.
Изменения исходного словаря после создания валидатора не влияют на поиск.

[Планировщик](../../fedot_ind/core/optimizer/mutation_runtime.py) использует
тот же каталог при подготовке графа и определении доступных замен. Ограничения
по позиции, типам входов и выходов и правила советника сохраняются.
Стандартный советник FEDOT получает доступные локальные операции в своей копии.
Пользовательский советник сохраняет собственную политику. Регистрация операций
в FEDOT и изменение глобальных настроек не требуются.

[Тесты](../../tests/unit/core/optimizer/test_optimizer_capability_index.py)
проверяют изоляцию каталогов, сериализацию, отклонение несовместимых графов,
состав пула предложений и замену узла без обучения модели.
