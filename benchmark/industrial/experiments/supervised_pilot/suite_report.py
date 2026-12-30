"""Render the signed comparison receipts as an offline HTML and CSV report."""

import argparse
import base64
import csv
from html import escape
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from .data import canonical_bytes, digest
from fedot_ind.tools.graph_visualization import render_fedot_graph

from .execution import read_record
from .space import parse_graph
from .suite_data import DATASETS, TSER
from .suite_official import check_score_receipt
from .suite_search import ARMS, SEEDS
from .suite_structure import MODES

LABELS = {'control': 'Обычный поиск', 'expanded': 'Расширенный поиск', 'quantile': 'Квантили + модель',
          'minirocket': 'MiniRocket + модель', 'classical-dag': 'Классический DAG',
          'expanded-strongest-branch': 'Сильнейшая ветвь', 'tree': 'Дерево', 'shared': 'Общий узел',
          'bypass': 'Обход разрешён'}


def _read(path):
    return read_record(path) if path.is_file() else {}


def _number(value):
    return '—' if value is None else format(value, '.5g').replace('.', ',')


def _label(key):
    return LABELS.get(key, key)


def _table(headers, rows):
    def make_row(tag, cells):
        return '<tr>' + ''.join(f'<{tag}>{escape(str(cell))}</{tag}>' for cell in cells) + '</tr>'
    return ('<div class="table"><table><thead>' + make_row('th', headers) + '</thead><tbody>'
            + ''.join(make_row('td', row) for row in rows) + '</tbody></table></div>')


def _primary(dataset):
    return 'rmse' if dataset in TSER else 'balanced_accuracy'


def _experiment(root):
    paired, structures, official = [], [], []
    for data in DATASETS:
        for seed in SEEDS:
            for arm in ARMS:
                path = root / 'quality' / data / str(seed) / arm
                run = _read(path / 'search.json')
                status = run.get('status', 'failed' if (path / 'failure.json').exists() else 'missing')
                assess = _read(path / 'assessment.json') if status == 'complete' else {}
                results = {r['candidate_id']: r['value']['folds'][0] for r in assess.get('results', ())
                           if r['status'] == 'succeeded'}
                quantities = results.get('winner', {})
                single = results.get('strongest_branch', {})
                paired.append(dict(dataset=data, seed=seed, arm=arm,
                                   status=status,
                                   evaluated=sum(row.get('evaluated', 0) for row in run.get('generations', ())),
                                   internal_loss=(run.get('winner') or {}).get('loss'),
                                   heldout_metric=quantities.get(_primary(data)),
                                   strongest=single.get(_primary(data)),
                                   heldout_secondary=quantities.get('mae' if data in TSER else 'log_loss'),
                                   seconds=_read(path / 'elapsed.json').get('seconds')))
            for mode in MODES:
                path = root / 'structure' / data / str(seed) / mode
                row = _read(path / 'result.json')
                results = (row.get('assessment') or {}).get('folds', [{}])[0]
                structures.append(dict(dataset=data, seed=seed, mode=mode,
                                       status=row.get('status', 'failed' if (path / 'failure.json').exists()
                                                      else 'missing'),
                                       evaluated=row.get('candidates'), heldout_metric=results.get(_primary(data)),
                                       seconds=row.get('seconds'), visits=row.get('node_visits')))
        for path in sorted((root / 'official' / data).glob('*.json')):
            row = _read(path)
            if not row.get('official_test_used'):
                continue
            result = row['result']
            metrics = (result.get('value') or {}).get('folds', [{}])[0]
            official.append(dict(dataset=data, model=row['model'], seed=row['seed'], status=result['status'],
                                 test_rows=row['test_rows'], accuracy=metrics.get('accuracy'),
                                 balanced_accuracy=metrics.get('balanced_accuracy'), rmse=metrics.get('rmse'),
                                 mae=metrics.get('mae'), test_sha256=row['test_sha256'], record=row))
    return paired, structures, official


def _match(paired, data):
    rows = {(r['seed'], r['arm']): r for r in paired if r['dataset'] == data and r['status'] == 'complete'}
    result = []
    for seed in SEEDS:
        a = rows.get((seed, 'control'))
        b = rows.get((seed, 'expanded'))
        if a and b and a['heldout_metric'] is not None and b['heldout_metric'] is not None:
            result.append((a, b))
    return result


def _outcomes(deltas):
    return tuple(sum(predicate(value) for value in deltas) for predicate in (
        lambda value: value > 1e-10, lambda value: abs(value) <= 1e-10, lambda value: value < -1e-10))


def _interpret(paired, official):
    analysis = []
    for name, datasets in (('TSC', tuple(data for data in DATASETS if data not in TSER)), ('TSER', TSER)):
        sign = -1 if name == 'TSER' else 1
        matching = [pair for data in datasets for pair in _match(paired, data)]
        delta = [sign * (b['heldout_metric'] - a['heldout_metric']) for a, b in matching]
        branch_gap = [sign * (b['heldout_metric'] - b['strongest']) for _, b in matching
                      if b['strongest'] is not None]
        metric = 'rmse' if name == 'TSER' else 'accuracy'
        test = {(r['dataset'], r['model']): r[metric] for r in official
                if r['status'] == 'succeeded' and r['dataset'] in datasets}
        official_gap = [sign * (test[d, 'expanded'] - test[d, 'control']) for d in datasets
                        if (d, 'expanded') in test and (d, 'control') in test]
        analysis.append((name, len(matching), *(' / '.join(map(str, _outcomes(values)))
                                                for values in (delta, branch_gap, official_gap))))
    return _table(('Задача', 'Готовых пар TRAIN', 'Расширение против контроля',
                   'Победитель против своей сильнейшей ветви', 'TEST: расширение против контроля'), analysis)


def _structure_parity(root):
    rows = []
    for data in DATASETS:
        for seed in SEEDS:
            path = root / 'structure' / data / str(seed)
            a, b = [_read(path / mode / 'result.json') for mode in ('tree', 'shared')]
            if a.get('status') != 'complete' or b.get('status') != 'complete':
                continue
            matches = []
            for index in range(2):
                x, y = [read_record(path / mode / f'generation-{index:02d}.json') for mode in ('tree', 'shared')]
                for left, right in zip(x, y, strict=True):
                    folds = tuple(zip(left['value']['folds'], right['value']['folds'], strict=True))
                    matches.append(left['params'] == right['params'] and
                                   all(p['keys'] == q['keys'] and p['predictions'] == q['predictions']
                                       for p, q in folds))
            time_gain = 100. * (1 - b['seconds'] / a['seconds'])
            rows.append((data, seed, f'{sum(matches)}/{len(matches)}', a['node_visits'], b['node_visits'],
                         _number(time_gain)))
    return _table(('Набор', 'Seed', 'Совпавшие графы', 'Вызовы: дерево', 'Вызовы: общий узел',
                   'Сокращение времени, %'), rows)


def _references(path, dataset):
    with path.open(newline='', encoding='utf-8-sig') as source:
        return {r['model_name']: float(r['metric_value']) for r in csv.DictReader(source)
                if r['dataset_name'] == dataset and r['metric_name'] == 'accuracy'
                and r['split_protocol'] == 'standard_ucr'}


def _legacy_tser(path):
    if path is None:
        return []
    with path.open(newline='', encoding='utf-8-sig') as source:
        rows = [row for row in csv.DictReader(source, delimiter=';')
                if row['ds/type'] in TSER and row['algorithm'] == 'average']
    archive = []
    for row in rows:
        published = [(float(value.replace(',', '.')), name.removesuffix('_RMSE')) for name, value in row.items()
                     if name and name.endswith('_RMSE') and value]
        score, method = min(published)
        archive.append((row['ds/type'], row['Industrial_baseline_model'], row['Industrial_baseline features'],
                        f'{method}: {_number(score)}'))
    return archive


def _composition(root, data):
    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            path = root / 'quality' / data / str(seed) / arm
            results = [r for f in sorted(path.glob('generation-*.json')) for r in read_record(f)]
            counts = dict(cwt=0, both=0, learned=0, successful=0)
            for r in results:
                graph = r['graph']
                operations = {op for b in graph['branches'] for op in b['operations']}
                counts['cwt'] += 'cwt_image' in operations
                counts['both'] += {'cwt_image', 'recurrence_image'} <= operations
                counts['learned'] += graph.get('fusion') in ('weighted_mean', 'ridge', 'logistic')
                counts['successful'] += r['status'] == 'succeeded'
            winner = (_read(path / 'search.json').get('winner') or {}).get('graph', {})
            text = ' + '.join(' → '.join(b['operations']) for b in winner.get('branches', ()))
            if text and len(winner['branches']) > 1:
                text += f' ({winner.get("fusion", "mean")})'
            rows.append((seed, _label(arm), len(results), counts['successful'], counts['cwt'], counts['both'],
                         counts['learned'], text or '—'))
    return _table(('Seed', 'Вариант', 'Графов', 'Успешных', 'CWT', 'CWT и рекуррентная ветвь',
                   'С обучаемым объединителем', 'Победитель на поисковых разбиениях'), rows)


def _spd(root, dataset):
    record = _read(root / 'spd' / f'{dataset}.json')
    metric = _primary(dataset)
    rows = record.get('rows', ())
    if not rows:
        return '<p>Сопоставление SPD недоступно.</p>'
    outcomes = [(seed, metric, *(_number(median(row['metrics'][name][metric] for row in rows
                                                if row['seed'] == seed))
                                 for name in ('global', 'global_ensemble'))) for seed in SEEDS]
    return _table(('Seed', 'Метрика', 'Глобальная модель', 'Два режима с общей опорой'), outcomes)


def _render_graph(root, data, record):
    from .dag import parse_dag
    from golem.core.optimisers.opt_history_objects.opt_history import OptHistory

    spec = record['record']
    kind, graph = spec['kind'], spec['graph']
    if kind == 'branch':
        return ''
    try:
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        with TemporaryDirectory() as scratch:
            path = Path(scratch)
            value = (parse_dag if kind == 'dag' else parse_graph)(graph).to_history_graph()
            images = [('Итоговый граф FEDOT', render_fedot_graph(value, dpi=135))]
            if kind == 'graph':
                history = root / 'quality' / data / str(spec['seed']) / spec['model'] / 'opt_history.json'
                if history.is_file():
                    plot = path / 'fitness.png'
                    OptHistory.load(history).show.fitness_line(save_path=str(plot))
                    if plot.is_file():
                        images.append(('Динамика целевой метрики', plot.read_bytes()))
            result = ''.join(f'<figure><img alt="{label}" loading="lazy" src="data:image/png;base64,'
                             + base64.b64encode(image).decode('ascii') + f'"><figcaption>{label}</figcaption>'
                             + '</figure>' for label, image in images)
            plt.close('all')
            return result
    except Exception as exc:
        print(f'{data}/{spec["model"]}: FEDOT rendering: {type(exc).__name__}: {exc}', flush=True)
        return '<p>Изображение не построено; структура и исходная история сохранены в архиве.</p>'


def _observed_vs_predicted(current):
    samples = [r for r in current if r['model'] in ('control', 'expanded', 'minirocket')
               and r['record'].get('test_target')]
    if not samples or samples[0]['dataset'] not in TSER:
        return ''
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from io import BytesIO

    fig, axis = plt.subplots(figsize=(6.1, 4))
    palette = {'control': '#49648a', 'expanded': '#218578', 'minirocket': '#bd7a2c'}
    bounds, tails = [], []
    for row in samples:
        actual = row['record']['test_target']
        predicted = row['record']['result']['value']['folds'][0]['predictions']
        bounds.extend((min(actual), max(actual), min(predicted), max(predicted)))
        axis.scatter(actual, predicted, label=_label(row['model']), color=palette[row['model']], s=15, alpha=.65)
        errors = sorted(((value - estimate)**2, i, value, estimate)
                        for i, (value, estimate) in enumerate(zip(actual, predicted, strict=True)))
        squared = sum(error[0] for error in errors)
        _, index, value, estimate = errors[-1]
        tails.append((_label(row['model']), index + 1, _number(value), _number(estimate),
                      _number(100. * sum(error[0] for error in errors[-3:]) / squared if squared else None)))
    diagonal = (min(bounds), max(bounds))
    axis.plot(diagonal, diagonal, '--', color='#687478', linewidth=1)
    axis.set(xlabel='Наблюдаемое значение', ylabel='Предсказание')
    axis.legend(frameon=False, loc='best', fontsize=9)
    axis.grid(alpha=.2)
    fig.tight_layout()
    stream = BytesIO()
    fig.savefig(stream, format='png', dpi=140)
    plt.close(fig)
    image = base64.b64encode(stream.getvalue()).decode()
    return ('<figure><img alt="Прогноз и фактическое значение на официальном TEST" loading="lazy" '
            f'src="data:image/png;base64,{image}"><figcaption>Предсказания регрессии на официальном TEST. '
            'Пунктир: точное совпадение.</figcaption></figure>'
            + _table(('Модель', 'Объект с наибольшим промахом', 'Факт', 'Прогноз',
                      'Доля трёх ошибок в сумме квадратов, %'), tails))


def _fusion_trace(root, data, current):
    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            path = root / 'quality' / data / str(seed) / arm / 'assessment.json'
            for entry in _read(path).get('results', ()):
                if entry['candidate_id'] == 'winner' and entry['status'] == 'succeeded':
                    fusion = entry['value']['folds'][0].get('fusion')
                    if fusion is not None:
                        rows.append(('TRAIN, отложенная часть', seed, _label(arm), fusion['method'],
                                     str(fusion['selected_params'])))
    for entry in current:
        fusion = entry['record']['result']['value']['folds'][0].get('fusion')
        if fusion is not None:
            rows.append(('TEST, подбор только на TRAIN', entry['seed'], _label(entry['model']), fusion['method'],
                         str(fusion['selected_params'])))
    return ('<h3>Параметры объединения</h3>' + _table(('Оценка', 'Seed', 'Вариант', 'Метод', 'Параметры'), rows)
            if rows else '')


def _csv(path, rows):
    if not rows:
        return
    keys = [key for key in rows[0] if key != 'record']
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        output = csv.DictWriter(file, keys, extrasaction='ignore')
        output.writeheader()
        output.writerows(rows)


def render(root, report, reference, tser_reference=None, test_sources=None, aeon=None, aeon_verification=None):
    paired, structures, official = _experiment(root)
    freeze = _read(root / 'frozen-candidates.json')
    if freeze and digest(canonical_bytes(freeze['payload'])) != freeze['sha256']:
        raise ValueError('The report freeze fingerprint does not match')
    test_assets = {}
    if test_sources is not None:
        sources = read_record(test_sources)
        if not freeze or sources['freeze_sha256'] != freeze['sha256']:
            raise ValueError('Report TEST source differs from the frozen cohort')
        test_assets = sources['assets']
    frozen_cases = {case['dataset']: case for case in freeze.get('payload', {}).get('cases', ())}
    for row in official:
        name, model = row['dataset'], row['model']
        spec = next((item for item in frozen_cases.get(name, {}).get('models', ()) if item['model'] == model), None)
        check_score_receipt(row['record'], spec, freeze.get('sha256'), test_assets.get(name, {}).get('sha256'))
    coverage, comparison, sections = [], [], []
    tser_rank = []
    aeon_data = _read(aeon).get('rows', []) if aeon is not None else []
    verified = read_record(aeon_verification) if aeon_verification is not None else {}
    if aeon_verification is not None and (not freeze or verified.get('freeze_sha256') != freeze['sha256']):
        raise ValueError('TSER reference verification differs from the frozen cohort')
    comparable_tser = {row['dataset'] for row in verified.get('rows', []) if row['compatible']
                       and row.get('train_sha256') == frozen_cases.get(row['dataset'], {}).get('train_asset_sha256')
                       and row.get('test_sha256') == test_assets.get(row['dataset'], {}).get('sha256')
                       and row.get('train_sha256') and row.get('test_sha256')}
    for data in DATASETS:
        pairs = _match(paired, data)
        current = [r for r in official if r['dataset'] == data and r['status'] == 'succeeded']
        main_metric = 'rmse' if data in TSER else 'accuracy'
        values = {r['model']: r[main_metric] for r in current}
        references = _references(reference, data) if data not in TSER and data != 'BasicMotions' else {}
        coverage.append((data, f'{len(pairs)}/2', f'{len(current)}',
                         _number(median(b['heldout_metric'] - a['heldout_metric'] for a, b in pairs)
                                 if pairs else None)))
        best = max(references.items(), key=lambda row: row[1]) if references else None
        e = values.get('expanded')
        compatible = test_assets.get(data, {}).get('standard_ucr_verified')
        place = (1 + sum(score > e + .00005 for score in references.values())
                 if references and e is not None and compatible else None)
        comparison.append((data, main_metric, _number(values.get('control')), _number(e),
                           _number(values.get('quantile')), _number(values.get('minirocket')),
                           _number(references.get('Mantis')), f'{best[0]}: {_number(best[1])}' if best else '—',
                           '—' if place is None else f'{place}/{len(references) + 1}'))
        if data in TSER:
            results = [(r['rmse'], r['model']) for r in aeon_data if r['dataset'] == data and r['split'] == 0]
            best_tser = min(results) if results else None
            can_compare = data in comparable_tser and e is not None and results
            rank = 1 + sum(score < e - 1e-12 for score, _ in results) if can_compare else None
            tser_rank.append((data, 'да' if data in comparable_tser else 'не подтверждено',
                              _number(e), f'{best_tser[1]}: {_number(best_tser[0])}' if best_tser else '—',
                              '—' if rank is None else f'{rank}/{len(results) + 1}'))
        details = [(r['seed'], _label(r['arm']), r['status'], r['evaluated'],
                    _number(r['heldout_metric']), _number(r['heldout_secondary']), _number(r['strongest']),
                    _number(r['seconds'])) for r in paired if r['dataset'] == data]
        shape = [(r['seed'], _label(r['mode']), r['status'], _number(r['heldout_metric']), r['visits'],
                  _number(r['seconds'])) for r in structures if r['dataset'] == data]
        graphs = ''.join(f'<details><summary>{escape(_label(r["model"]))} · seed {r["seed"]}</summary>'
                         + _render_graph(root, data, r) + '</details>' for r in current
                         if r['record']['kind'] in ('graph', 'dag'))
        test = [(_label(r['model']), r['test_rows'], _number(r[main_metric]),
                 _number(r['mae'] if data in TSER else r['balanced_accuracy'])) for r in current]
        sections.append(f'<section id="{data}"><h2>{data}</h2><h3>Парный поиск · отложенный TRAIN</h3>'
                        + _table(('Seed', 'Вариант', 'Статус', 'Оценок', _primary(data),
                                  'MAE / log loss', 'Одиночная ветвь', 'Время, с'), details)
                        + _composition(root, data)
                        + '<h3>Классический граф · отложенный TRAIN</h3>'
                        + _table(('Seed', 'Структура', 'Статус', _primary(data), 'Вызовы узлов', 'Время, с'), shape)
                        + '<h3>SPD · отдельная проверка на TRAIN</h3>' + _spd(root, data)
                        + '<h3>Официальный TEST</h3>'
                        + _table(('Модель', 'Объектов', main_metric, 'MAE / сбалансированная точность'), test)
                        + _fusion_trace(root, data, current)
                        + _observed_vs_predicted(current)
                        + graphs + '</section>')
    technical = []
    for p in sorted((root / 'engineering').glob('tail-*.json')):
        trials = _read(p)['trials']
        times = [[t['summary']['last_evaluation_seconds'] for t in trials if t['mode'] == mode]
                 for mode in ('whole', 'folds')]
        technical.append((p.stem[5:], *(' / '.join(map(_number, row)) for row in times)))
    cache = _read(root / 'engineering' / 'cache.json')
    header = ('<!doctype html><html lang="ru"><meta charset="utf-8">'
              '<meta name="viewport" content="width=device-width, initial-scale=1">'
              '<title>Industrial · TSC и TSER</title><style>'
              'body{margin:0;color:#17252b;background:#f6f9fa;font:15px/1.55 system-ui}'
              'main{max-width:1260px;margin:auto;padding:28px 20px}h1,h2,h3{line-height:1.2}'
              'section{padding:1rem 0;border-top:1px solid #cbd9dc}.table{overflow:auto}'
              'table{border-collapse:collapse;text-align:left;width:100%;margin-bottom:1.3rem;background:white}'
              'th,td{padding:8px 11px;border-bottom:1px solid #e4eced;vertical-align:top;white-space:nowrap}'
              'th{background:#e5efee}nav a{margin-right:1rem}a{color:#17665b}'
              'summary{cursor:pointer;padding:7px 0}img{max-width:100%;height:auto}'
              'figure{margin:.5rem 0 1rem}figcaption{color:#46565c}</style><main>')
    context = _legacy_tser(tser_reference)
    explorer_link = ('<p><a href="evolution.html">Графы-победители и история поколений</a></p>'
                     if (report / 'evolution.html').is_file() else '')
    body = ('<h1>Industrial: классификация и регрессия временных рядов</h1>'
            '<p>Шесть заранее выбранных наборов. Подбор только на TRAIN; значения на стандартном TEST '
            'показаны отдельно. Это не полный рейтинг архивов.</p><nav>'
            + ' '.join(f'<a href="#{d}">{d}</a>' for d in DATASETS) + '</nav>'
            + explorer_link
            + '<section><h2>Официальная оценка</h2>'
            + _table(('Набор', 'Метрика', 'Обычный', 'Расширенный', 'Квантили', 'MiniRocket',
                      'Mantis', 'Лучший из статьи', 'Место среди моделей статьи'), comparison)
            + '<p>MiniRocket не входит в поиск. Места для UCR относятся только к таблицам '
            '<a href="https://arxiv.org/html/2502.15637v2#A4.T18">18–19 работы о Mantis</a>. '
            'BasicMotions не относится к UCR; непроверенные результаты TSER не входят в рейтинг.</p>'
            + ('<p>TSER: опубликованный RMSE на первом, стандартном разбиении '
               '<a href="https://timeseriesclassification.com/results/ReferenceResults/regression/rmse/">aeon</a>.'
               '</p>' + _table(('Набор', 'Совпадение данных', 'Расширенный Industrial', 'Лучший из архива',
                                'Место среди строк aeon'), tser_rank) if aeon_data else '')
            + ('<p>Исторический ориентир Industrial. Эти строки TSER не подтверждены на том же разбиении; '
               'они приведены вне рейтинга.</p>' + _table(('Набор', 'Прежняя модель, RMSE', 'Прежние признаки, RMSE',
                                                          'Лучший средний RMSE в сводке'), context) if context else '')
            + '<h2>Покрытие и разность на TRAIN</h2>'
            + _table(('Набор', 'Пар', 'Готовых моделей TEST', 'Медиана: расширенный − обычный'), coverage)
            + '<p>Для TSC положительная разность означает улучшение, для TSER отрицательная. '
            'Ниже счёт в порядке «выигрыш / ничья / проигрыш». Два начальных значения на тех же наборах '
            'не считаются независимыми задачами. Одноветочный победитель считается ничьей со своей ветвью.</p>'
            + _interpret(paired, official) + '</section>'
            + '<section><h2>Исполнение Dask</h2>'
            + _table(('Набор', 'Целый граф, с', 'Разбиения, с'), technical)
            + '<p>Точный повтор классических прогнозов: ' + escape(str(cache.get('exact_classical', '—')))
            + '; попаданий в кэш: ' + _number(cache.get('cache_hits'))
            + '; восстановлено готовых квитанций: ' + _number(cache.get('reused_receipts')) + '.</p></section>'
            + '<section><h2>Точное совпадение: дерево и общий узел</h2>'
            + _structure_parity(root) + '</section>'
            + ''.join(sections))
    report.mkdir(parents=True, exist_ok=True)
    _csv(report / 'paired-train.csv', paired)
    _csv(report / 'structures-train.csv', structures)
    _csv(report / 'official-test.csv', official)
    (report / 'index.html').write_text(header + body + '</main></html>', encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipts', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--ucr-reference', required=True, type=Path)
    parser.add_argument('--tser-reference', type=Path)
    parser.add_argument('--test-sources', type=Path)
    parser.add_argument('--aeon', type=Path)
    parser.add_argument('--aeon-verification', type=Path)
    args = parser.parse_args(argv)
    render(args.receipts, args.output, args.ucr_reference, args.tser_reference, args.test_sources,
           args.aeon, args.aeon_verification)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
