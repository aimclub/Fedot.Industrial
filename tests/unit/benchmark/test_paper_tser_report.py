from importlib.metadata import PackageNotFoundError
import json
from math import log
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge, RidgeCV

from benchmark.industrial.core import RunStatus
from benchmark.industrial.models import tser
from benchmark.industrial.protocols.paper import LOCK_VERSION, PLAN_VERSION, RECEIPT_VERSION, identity
from benchmark.industrial.protocols import paper_tser_controls as controls
from benchmark.industrial.protocols.paper_tser_report import RELEASE, SOURCE, build_report, main, score_rmse
from benchmark.industrial.protocols.schema import ProtocolError


GRAPH, PRIMARY = controls.GRAPH, controls.PRIMARY


def _trial(dataset, method, seed=42, **changes):
    recipe = controls.local_controls().get(method)
    graph = method == GRAPH
    result = dict(id=f'{dataset}/{method}/{seed}', task='tser', dataset=dataset, source=SOURCE, release=RELEASE,
                  train_sha256=identity(dataset), split_sha256='2' * 64,
                  exposure='seen' if dataset == 'BoronConcentration' else 'unknown', exposure_evidence='inventory',
                  method=method, method_revision='graph-v1' if graph else recipe['revision'],
                  method_kind='graph' if graph else 'baseline', config_sha256='3' * 64 if graph else recipe['config_sha256'],
                  environment_sha256='4' * 64, seed=seed,
                  budget=dict(candidate_limit=10 if graph else None, search_seconds=None))
    return dict(result, **changes)


def _evidence(trials, values, *, score_source=None, baseline_graph=None, role='official_test'):
    plan = dict(version=PLAN_VERSION, cohort='exploratory', score_role=role, trials=trials)
    plan_sha = identity(plan)
    decisions, receipts, evidence = {}, [], {}
    for trial, value in zip(trials, values, strict=True):
        trial_id = trial['id']
        keys = [0 if score_source is None else score_source(trial)]
        source = dict(keys=keys, values=[0])
        lock = dict(graph_sha256='6' * 64 if trial['method'] == GRAPH else baseline_graph,
                    decision_sha256='5' * 64, score_source_sha256=identity(source))
        decisions[trial_id] = lock
        if value is None:
            continue
        row = dict(version=RECEIPT_VERSION, trial_id=trial_id, plan_sha256=plan_sha, trial_sha256=identity(trial))
        if isinstance(value, str):
            receipts.append(dict(row, status=value, reason='synthetic failure'))
        else:
            metrics = value if isinstance(value, dict) else {'rmse': value}
            prediction = dict(keys=keys, values=[metrics.get('rmse', 0)])
            evidence[trial_id] = dict(source=source, prediction=prediction)
            receipts.append(dict(row, **lock, status='scored', score_role=role,
                            predictions_sha256=identity(prediction), metrics=metrics))
    locks = dict(version=LOCK_VERSION, plan_sha256=plan_sha, decisions=decisions)
    return plan, plan_sha, locks, identity(locks), receipts, evidence, identity(dict(receipts=receipts, evidence=evidence))


def test_score_rmse_validates_order_and_handles_large_or_small_scales():
    assert score_rmse([6, 9], [0, 3], [6, 9], [2, 1]) == pytest.approx(2)
    assert score_rmse([6, 9], [0, 3], [6, 9], [0, 3]) == 0
    for scale in (1e-250, 1e250):
        result = score_rmse([6, 9], [0., 0.], [6, 9], [scale, -scale])
        assert result / scale == pytest.approx(1)


@pytest.mark.parametrize('arguments,match', [
    (([0, 1], [1, 2], [1, 0], [1, 2]), 'object keys'),
    (([0, 0], [1, 2], [0, 0], [1, 2]), 'object keys'),
    (([0, 1], [1, 2], [0, 1], [1]), 'one prediction'),
    (([0, 1], [1, 2], [0, 1], [[1], [2]]), 'one prediction'),
    (([0], ['1'], [0], [1]), 'numeric vectors'),
    (([0], [2], [0], [np.nan]), 'finite'),
    (([0], [1e308], [0], [-1e308]), 'not representable'),
])
def test_score_rmse_rejects_misaligned_or_invalid_vectors(arguments, match):
    with pytest.raises(ProtocolError, match=match):
        score_rmse(*arguments)


def test_report_matches_hand_calculated_log_ratios_ranks_and_repeat_mean():
    trials = [_trial('AppliancesEnergy', GRAPH, 42), _trial('AppliancesEnergy', GRAPH, 123),
              _trial('AppliancesEnergy', PRIMARY, 42), _trial('AppliancesEnergy', PRIMARY, 123),
              _trial('BoronConcentration', GRAPH), _trial('BoronConcentration', PRIMARY)]
    result = build_report(*_evidence(trials, [1, 3, 5, 3, 160, 20]))
    compare = result['comparisons'][PRIMARY]
    assert result['archive_datasets'] == 63 and len(result['unplanned_datasets']) == 61
    assert result['primary_control'] == PRIMARY
    assert compare['pairs'][0]['industrial_rmse'] == 2 and compare['pairs'][0]['control_rmse'] == 4
    assert compare['mean_log_ratio'] == pytest.approx(log(2))
    assert compare['median_log_ratio'] == pytest.approx(log(2))
    assert compare['industrial_mean_rank'] == compare['control_mean_rank'] == 1.5
    assert compare['paired'] == compare['log_ratio_pairs'] == 2
    assert [row['rmse'] for row in result['trials']] == [1, 3, 5, 3, 160, 20]
    assert result['comparisons']['multirocket_ridge']['control_covered'] == 0
    assert result['external_reference']['evidence'] == 'published_resamples_only'


def test_zero_pairs_contribute_to_ranks_without_division_or_epsilon():
    datasets = ('AppliancesEnergy', 'BoronConcentration', 'FloodModeling1')
    trials = [_trial(dataset, method) for dataset in datasets for method in (GRAPH, PRIMARY)]
    compare = build_report(*_evidence(trials, [0, 0, 0, 5, 3, 0]))['comparisons'][PRIMARY]
    assert compare['zero_pairs'] == dict(both_zero=1, industrial_zero=1, control_zero=1)
    assert compare['paired'] == 3 and compare['log_ratio_pairs'] == 0
    assert compare['mean_log_ratio'] is None
    assert (compare['wins'], compare['ties'], compare['losses']) == (1, 1, 1)


def test_completed_runs_with_missing_control_or_different_seeds_do_not_enlarge_pair_coverage():
    trials = [_trial('AppliancesEnergy', GRAPH, 42), _trial('AppliancesEnergy', GRAPH, 123),
              _trial('AppliancesEnergy', PRIMARY, 42), _trial('AppliancesEnergy', PRIMARY, 123),
              _trial('BoronConcentration', GRAPH, 42), _trial('BoronConcentration', PRIMARY, 123),
              _trial('FloodModeling1', GRAPH), _trial('WindTurbinePower', PRIMARY)]
    result = build_report(*_evidence(trials, [10, None, 1, 2, 3, 4, 5, 'failed']))
    compare = result['comparisons'][PRIMARY]
    assert compare['planned_scope'] == 4
    assert compare['industrial_planned'] == compare['control_planned'] == 3
    assert compare['industrial_covered'] == compare['control_covered'] == 2
    assert compare['both_complete'] == compare['incompatible_seeds'] == 1
    assert compare['paired'] == 0 and compare['industrial_mean_rank'] is None
    assert [row['dataset'] for row in compare['unmatched']] == [
        'AppliancesEnergy', 'BoronConcentration', 'FloodModeling1', 'WindTurbinePower']
    assert result['trials'][-1]['reason'] == 'synthetic failure'
    assert result['trial_coverage']['failed'] == result['trial_coverage']['missing'] == 1


@pytest.mark.parametrize('change,match', [
    ({'dataset': 'Tecator'}, 'TSER v2 catalog'),
    ({'release': 'original-19'}, 'TSER v2 catalog'),
    ({'exposure': 'unseen'}, 'documented history'),
    ({'method': 'ts2tabpfn'}, 'frozen local TSER v2 recipe'),
    ({'method_revision': 'other'}, 'frozen local TSER v2 recipe'),
    ({'config_sha256': 'c' * 64}, 'frozen local TSER v2 recipe'),
])
def test_report_rejects_incompatible_trial(change, match):
    trial = dict(_trial('AppliancesEnergy', PRIMARY), **change)
    with pytest.raises(ProtocolError, match=match):
        build_report(*_evidence([trial], [1]))


def test_report_rejects_different_splits_score_sources_eligibility_and_bindings():
    graph, control = [_trial('AppliancesEnergy', method) for method in (GRAPH, PRIMARY)]
    with pytest.raises(ProtocolError, match='Inconsistent dataset binding'):
        build_report(*_evidence([graph, dict(control, split_sha256='e' * 64)], [1, 2]))
    with pytest.raises(ProtocolError, match='different locked evaluation sources'):
        build_report(*_evidence([graph, control], [1, 2], score_source=lambda row: int(row['method'] == GRAPH)))
    with pytest.raises(ProtocolError, match='control must not have a graph binding'):
        build_report(*_evidence([graph, control], [1, 2], baseline_graph='f' * 64))
    with pytest.raises(ProtocolError, match='official-score plan'):
        build_report(*_evidence([graph, control], [1, 2], role='train_holdout'))
    with pytest.raises(ProtocolError, match='different recipes'):
        extra = _trial('AppliancesEnergy', GRAPH, 123, config_sha256='0' * 64)
        build_report(*_evidence([graph, extra], [1, 2]))


@pytest.mark.parametrize('value', [-1, {'mae': 1.0}])
def test_report_rejects_scored_receipt_without_valid_rmse(value):
    with pytest.raises(ProtocolError, match='recomputed'):
        build_report(*_evidence([_trial('AppliancesEnergy', GRAPH)], [value]))


def test_report_cli_replays_export_and_rejects_an_invalid_pin(tmp_path, capsys):
    plan, plan_sha, locks, locks_sha, receipts, evidence, pin = _evidence([_trial('AppliancesEnergy', GRAPH)], [3])
    arguments = ['--results-sha256', pin]
    for name, value in dict(plan=plan, locks=locks, receipts=receipts, evidence=evidence).items():
        path = tmp_path / f'{name}.json'
        path.write_text(json.dumps(value), encoding='utf-8')
        arguments += [f'--{name}', str(path)]
    main([*arguments, '--plan-sha256', plan_sha, '--locks-sha256', locks_sha])
    result = json.loads(capsys.readouterr().out)
    assert result['trial_coverage']['scored'] == 1
    assert result['comparisons'][PRIMARY]['paired'] == 0
    with pytest.raises(SystemExit) as exc:
        main([*arguments, '--plan-sha256', plan_sha, '--locks-sha256', '0' * 64])
    assert exc.value.code == 2


@pytest.mark.parametrize('method,kind,head', [
    ('minirocket_ridge', 'MiniRocket', Ridge), ('multirocket_ridge', 'MultiRocket', Ridge),
    ('rocket_ridge', 'Rocket', RidgeCV),
])
def test_distinct_rocket_adapters_construct_the_expected_fixed_head(monkeypatch, method, kind, head):
    from types import SimpleNamespace

    calls = []

    def transform(**parameters):
        calls.append(parameters)
        return object()

    module = 'aeon.transformations.collection.convolution_based'
    monkeypatch.setattr(tser, 'import_module', lambda package: {module: SimpleNamespace(**{kind: transform})}[package])
    monkeypatch.setattr(controls, 'version', {'aeon': '1.0.0', 'scikit-learn': '1.3.2'}.__getitem__)
    adapter = (tser.TSERRegressor('rocket_ridge_regressor', 'ROCKET', {}) if method == 'rocket_ridge'
               else controls.build_control(method, 123))
    pipeline = adapter._estimator()
    assert type(pipeline.steps[1][1]) is head
    if head is Ridge:
        assert pipeline.steps[1][1].alpha == 1.0
        assert calls[0]['random_state'] == 123 and 'alpha' not in calls[0]
    if method == 'multirocket_ridge':
        assert calls[0]['n_kernels'] == 6250 and calls[0]['n_features_per_kernel'] == 4


def test_optional_controls_reject_missing_or_different_versions_without_substitution(monkeypatch):
    def unavailable(package):
        raise PackageNotFoundError(package)

    monkeypatch.setattr(controls, 'version', unavailable)
    with pytest.raises(ProtocolError, match='requires aeon==1.0.0'):
        controls.build_control('multirocket_ridge', 42)
    monkeypatch.setattr(controls, 'version', lambda package: '1.7')
    with pytest.raises(ProtocolError, match='found 1.7'):
        controls.build_control('multirocket_ridge', 42)
    with pytest.raises(ProtocolError, match='not a local'):
        controls.build_control('ts2tabpfn', 42)
    monkeypatch.setattr(tser, 'import_module', lambda package: object())
    adapter = tser.TSERRegressor('multirocket_ridge_regressor', 'MultiRocket', {})
    assert adapter.availability()[0] is RunStatus.NOT_AVAILABLE


@pytest.mark.parametrize('fails', [False, True])
def test_inception_isolates_the_optional_checkpoints_without_training(monkeypatch, fails):
    class FakeEstimator:
        def set_params(self, *, file_path):
            self.scratch = Path(file_path)

        def fit(self, x, y):
            assert self.scratch.is_dir()
            assert x.shape == (2, 1, 10) and y.shape == (2,)
            if fails:
                raise RuntimeError('simulated fit error')
            return self

    check = FakeEstimator()

    def factory(*, random_state):
        assert random_state == 12
        return check

    monkeypatch.setattr(tser.TSERRegressor, '_external_type', lambda self: factory)
    adapter = tser.TSERRegressor('inceptiontime_regressor', 'Inception', dict(random_state=12))
    panel, target = np.zeros((2, 1, 10)), [1, 2]
    if fails:
        with pytest.raises(RuntimeError, match='simulated'):
            adapter.fit(panel, target)
    else:
        adapter.fit(panel, target)
        assert adapter.estimator_ is check
    assert not check.scratch.exists()
