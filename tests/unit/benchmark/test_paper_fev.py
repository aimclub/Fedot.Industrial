from dataclasses import replace
import json

import pytest

from benchmark.industrial.evaluation.paper_fev import (
    Arm, DevelopmentWindow, FutureCovariate, Information, Plan, Result, calendar_values, compare,
)
from benchmark.industrial.protocols import paper_fev
from benchmark.industrial.protocols.paper_fev import Task, exposure, task_catalog, weight_catalog
from benchmark.industrial.protocols.paper_m4_controls import control_recipes
from benchmark.industrial.protocols.schema import ProtocolError


def _window(task, index=0, information=Information()):
    return DevelopmentWindow(index=index, horizon=task.horizon, cutoff=f'2020-01-{1 + index:02d}T00:00:00Z',
                             last_target='2020-03-01T00:00:00Z', development_end='2020-04-01T00:00:00Z',
                             snapshot_sha256='1' * 64, boundary_sha256='2' * 64,
                             item_target_grid_sha256='3' * 64, information=information)


def _local(name='industrial'):
    return Arm(name, 'local_scratch', 'a' * 64, True, True)


def _receipt(plan, arm, window, value=.2, status='scored'):
    return Result(plan.key, window.key, arm.name, arm.recipe_sha256, plan.metric, status, value, 'b' * 64)


def test_full_pinned_task_manifest_and_actual_calendar_windows(capsys):
    catalog = task_catalog()
    assert len(catalog) == 100
    assert len({t.config for t in catalog.values()}) == 96
    assert sum(t.count for t in catalog.values()) == 1308
    assert sum(bool(t.past or t.known or t.static) for t in catalog.values()) == 46
    assert catalog['proenfo_gfc12'].cutoffs == tuple(range(-1680, 0, 168))
    assert catalog['proenfo_gfc12'].record()['cutoff_kind'] == 'exclusive_index'
    rohlik = catalog['rohlik_orders_1W']
    assert rohlik.cutoffs == ('2023-05-01T00:00:00', '2023-06-25T00:00:00', '2023-08-20T00:00:00',
                              '2023-10-15T00:00:00', '2023-12-10T00:00:00')
    assert rohlik.record()['cutoff_kind'] == 'inclusive_timestamp'
    assert rohlik.path == 'rohlik_orders/1W/train-*'
    assert paper_fev.main(['--task', rohlik.name]) == 0
    display, = json.loads(capsys.readouterr().out)['tasks']
    assert display['task_sha256'] == rohlik.key
    assert display['task_yaml_sha256'] == 'c7160f61a5e1ded66a3954ef1c514d55d13be18534b34fca817356312a6520a9'
    assert display['dataset_revision'] == 'd3e7e720f4158eab03ebcb021f1cce779cd92acc'
    with pytest.raises(SystemExit):
        paper_fev.main(['--task', 'not-in-release'])


def test_task_names_and_multivariate_target_columns_are_not_collapsed():
    catalog = task_catalog()
    assert catalog['uk_covid_nation_1W/cumulative'].config == catalog['uk_covid_nation_1W/new'].config
    assert catalog['uk_covid_nation_1W/cumulative'].targets != catalog['uk_covid_nation_1W/new'].targets
    assert len(catalog['jena_weather_10T'].targets) == 21
    with pytest.raises(ProtocolError, match='published FEV release'):
        task = replace(catalog['jena_weather_10T'], targets=('other',))
        Plan(task, (_window(task),), _local(), Arm.pretrained('chronos2'))


@pytest.mark.parametrize(('column', 'message'), [
    (FutureCovariate('Customers', 'calendar'), 'past-only'),
    (FutureCovariate('Sales', 'as_of_forecast', '4' * 64, '2020-01-01T00:00:00Z'), 'past-only'),
    (FutureCovariate('Promo', 'declared_known'), 'not evidence'),
    (FutureCovariate('Promo', 'published_schedule', None, '2019-12-31T00:00:00Z'), 'SHA-256'),
    (FutureCovariate('Promo', 'published_schedule', '4' * 64, '2020-01-02T00:00:00Z'), 'after the forecast origin'),
    (FutureCovariate('SchoolHoliday', 'calendar'), 'explicitly approved'),
])
def test_future_admission_requires_task_role_and_availability_at_origin(column, message):
    task = task_catalog()['rossmann_1D']
    with pytest.raises(ProtocolError, match=message):
        _window(task, information=Information(future=(column,))).validate(task)


def test_calendar_is_derived_and_schedule_bound_to_its_evidence():
    task = task_catalog()['rossmann_1D']
    calendar = FutureCovariate('DayOfWeek', 'calendar')
    promo = FutureCovariate('Promo', 'published_schedule', '4' * 64, '2020-01-01T02:00:00+02:00')
    assert calendar_values(task, 'DayOfWeek', ('2020-01-05T23:00:00-05:00', '2020-01-06T00:00:00-05:00')) == (7, 1)
    with pytest.raises(ProtocolError, match='not explicitly approved'):
        calendar_values(task, 'Promo', ('2020-01-01T00:00:00Z',))
    info = Information(past=('Customers',), future=(promo, calendar), static=('Store',))
    window = _window(task, information=info)
    window.validate(task)
    with pytest.raises(ProtocolError, match='declared task columns and order'):
        replace(window, information=replace(info, future=(calendar, promo))).validate(task)
    assert replace(window, information=replace(info, future=(calendar,))).key != window.key


def test_sealed_development_refuses_official_role_and_crossing_boundary():
    task = task_catalog()['rohlik_orders_1W']
    window = _window(task)
    window.validate(task)
    for changed in (replace(window, role='official_test'), replace(window, horizon=100),
                    replace(window, index=task.count)):
        with pytest.raises(ProtocolError, match='TRAIN-validation'):
            changed.validate(task)
    with pytest.raises(ProtocolError, match='outside the sealed development interval'):
        replace(window, last_target='2020-05-01T00:00:00Z').validate(task)
    with pytest.raises(ProtocolError, match='first explicit official cutoff'):
        replace(window, development_end='2023-05-01T00:00:00-01:00').validate(task)
    with pytest.raises(ProtocolError, match='include their time zone'):
        replace(window, cutoff='2020-01-01').validate(task)
    with pytest.raises(ProtocolError, match='forecast origins must be unique'):
        Plan(task, (window, replace(window, index=1)), _local(), Arm.pretrained('chronos2'))


def test_weight_pins_reuse_m4_schema_but_not_m4_dataset_exposure():
    weights = weight_catalog()
    for name, info in weights.items():
        assert info['checkpoint'] == control_recipes()[name]['checkpoint']
        assert info['pretraining']['complete'] is False
        assert not info['adapts_weights']
    catalog = task_catalog()
    assert exposure(weights['tirex'], catalog['kdd_cup_2022_10T']) == 'known_overlap'
    assert exposure(weights['timesfm_2_5'], catalog['fred_md_2025/macro']) == 'known_overlap'
    assert exposure(weights['timesfm_2_5'], catalog['rossmann_1D']) == 'unknown'
    assert exposure(weights['chronos2'], catalog['kdd_cup_2022_10T']) == 'unknown'
    with pytest.raises(ProtocolError, match='pinned weights'):
        task = catalog['rossmann_1D']
        Plan(task, (_window(task),), _local(), replace(Arm.pretrained('chronos2'), recipe_sha256='4' * 64))


@pytest.mark.parametrize(('task_name', 'right', 'group'), [
    ('rossmann_1D', 'chronos2', 'unknown_overlap'),
    ('kdd_cup_2022_10T', 'tirex', 'known_overlap'),
    ('kdd_cup_2022_10T', 'scratch2', 'clean'),
])
def test_paired_report_separates_exposure_and_missing_or_failed_windows(task_name, right, group):
    task = task_catalog()[task_name]
    first, second = _window(task), _window(task, 1)
    a = Arm.pretrained('chronos2') if right == 'tirex' else _local()
    b = _local(right) if right == 'scratch2' else Arm.pretrained(right)
    plan = Plan(task, (first, second), a, b)
    receipts = [_receipt(plan, a, first, .5), _receipt(plan, b, first, .4),
                _receipt(plan, a, second, None, 'failed')]
    report = compare(plan, plan.key, receipts)
    assert report['control_model'] == a.name and report['treatment_model'] == b.name
    assert (report['models'][b.name]['checkpoint'] is None) == (b.mode == 'local_scratch')
    before, after = report['windows'][group]
    assert before['status'] == 'paired' and before['delta'] == pytest.approx(-.1)
    assert after['status'] == 'unavailable' and after['control']['status'] == 'failed'
    assert after['treatment']['status'] == 'missing' and after['delta'] is None
    assert report['coverage'][group] == {'planned': 2, 'paired': 1}
    assert all(not items for name, items in report['windows'].items() if name != group)
    assert report['official_test_used'] is False


def test_receipts_cannot_substitute_information_windows_or_grid():
    task = task_catalog()['rossmann_1D']
    base = _window(task)
    a, b = _local(), Arm.pretrained('chronos2')
    plan = Plan(task, (base,), a, b)
    score = _receipt(plan, a, base)
    for window in (replace(base, item_target_grid_sha256='4' * 64), _window(task, 1),
                   replace(base, information=Information(past=('Customers',)))):
        with pytest.raises(ProtocolError, match='unmatched window'):
            compare(plan, plan.key, [replace(score, window_sha256=window.key)])
    with pytest.raises(ProtocolError, match='unmatched window'):
        compare(plan, plan.key, [score, score])
    with pytest.raises(ProtocolError, match='independent pin'):
        compare(plan, '4' * 64, [score])


@pytest.mark.parametrize(('model', 'info'), [
    ('chronos2', Information(static=('Store',))),
    ('timesfm_2_5', Information(future=(FutureCovariate('DayOfWeek', 'calendar'),))),
])
def test_models_cannot_silently_drop_covariates(model, info):
    task = task_catalog()['rossmann_1D']
    window = _window(task, information=info)
    a, b = _local(), Arm.pretrained(model)
    plan = Plan(task, (window,), a, b)
    row, = compare(plan, plan.key, [_receipt(plan, a, window)])['windows']['unknown_overlap']
    assert row['treatment']['status'] == 'unsupported'
    with pytest.raises(ProtocolError, match='same information'):
        compare(plan, plan.key, [_receipt(plan, b, window)])


def test_cached_manifest_is_pinned_and_task_definitions_are_strict(monkeypatch):
    paper_fev._verified_tasks.cache_clear()
    monkeypatch.setattr(paper_fev, 'read_protocol_json', lambda _: [])
    with pytest.raises(ProtocolError, match='frozen release'):
        task_catalog()
    with pytest.raises(ProtocolError, match='missing'):
        Task.from_record({'name': 'incomplete'})
