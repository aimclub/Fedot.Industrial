# Остановка поиска по числу оценок

Обычное условие `stop_optimization` проверяется между поколениями.
Если в популяции шесть графов, а осталось две оценки, одного такого условия
недостаточно. Возврат пустого списка после исчерпания лимита тоже не завершает
поиск надёжно. GOLEM может повторно попытаться набрать поколение.

## Как сообщить об исчерпании лимита

Код, который допускает графы к оценке, сам определяет, что расходует бюджет.
Например, он может считать только уникальные конфигурации после подготовки
графа. До отправки партии он исключает повторы, учитывает уже занятые места
и ограничивает партию остатком бюджета. После завершения последней оценки
он подаёт сигнал `CandidateBudgetExhausted` на стороне координатора.

Пример для последовательного поиска. Диспетчер вызывает `evaluate` для одной
партии и записывает результаты в архив оптимизатора до возврата. Функцию
`submit` можно вернуть из обёртки над `dispatch`. Здесь бюджет расходуется
при первой отправке каждого ключа, включая неуспешную попытку.

```python
from fedot_ind.core.optimizer.evaluation.budget import CandidateBudgetExhausted


def limit_candidates(evaluate, key, limit):
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("limit must be a positive integer")
    admitted = set()

    def submit(population):
        completed = []
        for individual in population:
            candidate = key(individual.graph)
            if candidate in admitted:
                continue
            admitted.add(candidate)
            completed.extend(evaluate([individual]))
            if len(admitted) == limit:
                raise CandidateBudgetExhausted
        return completed

    return submit
```

Для каждого поиска создайте новую обёртку с положительным целочисленным
`limit` и стабильной функцией `key`. При параллельной оценке резервируйте
места до отправки и дождитесь результатов всех допущенных заданий.
Сигнал внутри функции метрики может быть обработан как ошибка кандидата.

## Результат

[IndustrialEvoOptimizer](../../fedot_ind/core/optimizer/IndustrialEvoOptimizer.py)
обрабатывает сигнал и при начальной оценке, и при воспроизводстве. Он выбирает
лучшие завершённые графы из [архива](../../fedot_ind/core/optimizer/evaluation/archive.py),
включая последнюю партию. Если сигнал подан до передачи партии в GOLEM,
она не добавляется как поколение. Итог записывается как `final_choices`.
Если выбирать не из чего, исключение передаётся вызывающему коду, а поиск
переходит в состояние `FAILED`.

| Условие | `search_stop_reason.value` при успешном завершении |
|---|---|
| Координатор подал `CandidateBudgetExhausted` | `candidate_budget` |
| Истекло время поиска | `deadline` |
| Исчерпаны допустимые соседи, получен `ConservativeFrontierExhausted` | `frontier_exhausted` |
| Сработало обычное условие остановки без таймаута | `stop_criteria` |

Без нового сигнала оптимизатор не вводит лимит оценок и не меняет правила
допуска. Один повтор предложения ещё не означает исчерпания каталога.
Проверки покрывают [остановку при оценке](../../tests/unit/core/optimizer/evaluation/test_search_budget_termination.py)
и [переходы состояния поиска](../../tests/unit/core/optimizer/test_evolution_lifecycle.py).
