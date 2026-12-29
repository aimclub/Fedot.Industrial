# Остановка поиска по числу оценок

**Код, который отправляет кандидатов на оценку, считает их и решает, когда
остановиться. Industrial по сигналу `CandidateBudgetExhausted` завершает
поиск и возвращает лучшие графы из архива.** Без сигнала всё работает
по-прежнему. Сам по себе сигнал не ограничивает число вызовов метрики.

## Пример с лимитом в восемь оценок

Пусть в популяции шесть графов. Начальные графы A–F уже оценены, осталось
два места. Условие `stop_optimization` проверяется между поколениями.
Поскольку `6 < 8`, GOLEM начинает следующее поколение.

| Что делаем с предложенными графами G–L | Что произойдёт |
|---|---|
| Отправляем всю партию | К следующей проверке условия счётчик может достигнуть 12. |
| Оцениваем только G и H, затем возвращаем пустые списки | GOLEM может повторять попытки набрать поколение и завершиться с `EvaluationAttemptsError`. |
| Оцениваем G и H, ждём записи результатов и подаём сигнал | Industrial выбирает победителя среди A–H. Графы I–L не отправляются на оценку. |

**Почему H может победить, хотя поколение не завершено?**
[Диспетчер](../../fedot_ind/core/optimizer/evaluation/dispatcher.py) передаёт
успешные результаты в `CompletedEvaluationArchive` до возврата из `evaluate`.
Поэтому, если H оказался лучшим, он уже есть в архиве к моменту остановки.
Если лучшим остался B, оптимизатор вернёт B.

## Как подключить ограничение

В этом примере для последовательного поиска одна единица бюджета расходуется
при первой отправке каждого уникального графа, даже если его оценка завершится
ошибкой. Функция `key` определяет, какие графы считать одинаковыми.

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
            # Успешная оценка уже попала в архив. Следующий граф не запускаем.
            if len(admitted) == limit:
                raise CandidateBudgetExhausted
        return completed

    return submit
```

Подключите обёртку к созданному `IndustrialEvoOptimizer` перед вызовом
`optimise`. Штатный `dispatch` возвращает функцию оценки партии. Оборачиваем
её один раз на запуск, чтобы счётчик был общим для всех поколений.

```python
dispatch = optimizer.eval_dispatcher.dispatch


def limited_dispatch(objective, timer=None):
    evaluate = dispatch(objective, timer)
    return limit_candidates(evaluate, key=lambda graph: graph.descriptive_id, limit=8)


optimizer.eval_dispatcher.dispatch = limited_dispatch
graphs = optimizer.optimise(objective)
print(optimizer.search_stop_reason.value)
```

В примере ключом служит `graph.descriptive_id`. Если бюджет задан в уникальных
конфигурациях модели, используйте их стабильный идентификатор.

Подавайте сигнал в коде отправки **после** возврата из `evaluate`. Внутри
метрики его могут принять за ошибку отдельного кандидата. При параллельной
оценке заранее резервируйте места и дождитесь завершения допущенных заданий.

## Результат

[IndustrialEvoOptimizer](../../fedot_ind/core/optimizer/IndustrialEvoOptimizer.py)
обрабатывает сигнал даже во время оценки начальной популяции. В истории
незавершённая партия не считается поколением. Итоговый выбор из
[архива](../../fedot_ind/core/optimizer/evaluation/archive.py) записывается
как `final_choices`.

**Где смотреть победителя?** В примере при `keep_n_best=1` победивший граф
возвращается в `graphs[0]`, а его оценка доступна в
`optimizer.final_individuals[0].fitness.values`. Строка `HallOfFame` в логе
отражает завершённые поколения и может ещё показывать B, даже если победил H.

Если успешных оценок нет, поиск переходит в состояние `FAILED`, а вызывающий
код получает исключение `CandidateBudgetExhausted`.

| Условие | `search_stop_reason.value` при успешном завершении |
|---|---|
| Координатор подал `CandidateBudgetExhausted` | `candidate_budget` |
| Истекло время поиска | `deadline` |
| Исчерпаны допустимые соседи, получен `ConservativeFrontierExhausted` | `frontier_exhausted` |
| Сработало обычное условие остановки без таймаута | `stop_criteria` |

Проверки покрывают [остановку при оценке](../../tests/unit/core/optimizer/evaluation/test_search_budget_termination.py)
и [переходы состояния поиска](../../tests/unit/core/optimizer/test_evolution_lifecycle.py).
