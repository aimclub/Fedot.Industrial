from dataclasses import replace
import json

import pytest

from benchmark.industrial.protocols.paper import identity
from benchmark.industrial.protocols.paper_m4 import GROUPS, M4_GROUPS, PANEL_SHA256, REVISION, frozen_panel, series_group
from benchmark.industrial.protocols import paper_m4_access as inputs, paper_m4_controls as controls
from benchmark.industrial.protocols.paper_m4_score import SeriesErrors
from benchmark.industrial.protocols.schema import ProtocolError


@pytest.fixture(scope='module')
def panel():
    return frozen_panel()


@pytest.fixture
def train_seal(panel):
    prefixes = {series_id: dict(length=111, sha256=identity(series_id), train_git_blob=GROUPS[name].train_git_blob)
                for name, ids in panel.items() for series_id in ids}
    return dict(version=inputs.TRAIN_VERSION, revision=REVISION, panel_sha256=PANEL_SHA256, role='train', prefixes=prefixes)


def _access(seal, panel, target, method):
    recipe = controls.control_recipes().get(method)
    graph = method == controls.GRAPH
    mode, group = controls.LOCAL if graph else recipe['mode'], series_group(target)
    fit = panel[group] if mode == controls.GLOBAL else ((target,) if mode == controls.LOCAL else ())
    prefixes = seal['prefixes']

    def references(ids):
        return {key: {field: prefixes[key][field] for field in ('length', 'sha256')} for key in ids}

    return dict(version=inputs.ACCESS_VERSION, seal_sha256=identity(seal), method=method, mode=mode,
                recipe_sha256='1' * 64 if graph else identity(recipe),
                checkpoint_sha256=None if graph else recipe.get('checkpoint', {}).get('sha256'),
                series_id=target, origin=prefixes[target]['length'], horizon=M4_GROUPS[group][0],
                fit_prefixes=references(fit), context_prefixes=references((target,)))


def _checked(seal, panel, target, method):
    request = _access(seal, panel, target, method)
    return inputs.check_access(seal, identity(seal), request, identity(request))


def test_catalog_fixes_models_and_groups_and_does_not_assert_unknown_is_clean(capsys):
    controls.main([])
    result = json.loads(capsys.readouterr().out)
    recipes = result['controls']
    assert set(recipes) == {'autoarima', 'deepar', 'hankel_ridge', 'legacy_industrial', 'naive2_local',
                            'autogluon_deepar', 'chronos2', 'timesfm_2_5', 'tirex'}
    assert recipes['autogluon_deepar']['mode'] == 'global'
    assert recipes['naive2_local']['params']['organizer_archive'] is False
    for model in ('chronos2', 'tirex', 'timesfm_2_5'):
        assert recipes[model]['mode'] == 'pretrained'
        assert len(recipes[model]['checkpoint']['revision']) == 40
        assert len(recipes[model]['checkpoint']['sha256']) == 64
        assert not recipes[model]['pretraining']['complete']
        assert controls.exposure(model, 'Yearly') == 'unknown'
    assert controls.exposure('chronos2', 'Monthly') == 'known_overlap'
    assert controls.exposure('tirex', 'Hourly') == 'known_overlap'
    assert controls.exposure('timesfm_2_5', 'Hourly') == 'unknown'
    assert controls.exposure('autoarima', 'Monthly') == 'no_external_checkpoint'


@pytest.mark.parametrize('method,fit_count,expected_mode', [
    ('autoarima', 1, 'local'), ('industrial_dag', 1, 'local'),
    ('autogluon_deepar', 100, 'global'), ('chronos2', 0, 'pretrained'), ('tirex', 0, 'pretrained'),
])
def test_access_accepts_only_the_declared_scopes(train_seal, panel, method, fit_count, expected_mode):
    target = panel['Hourly'][0]
    request = _access(train_seal, panel, target, method)
    checked = inputs.check_access(train_seal, identity(train_seal), request, identity(request))
    assert checked.mode == expected_mode and checked.horizon == 48 and checked.origin == 111
    assert len(request['fit_prefixes']) == fit_count
    assert list(request['context_prefixes']) == [target]


@pytest.mark.parametrize('method,mutation,match', [
    ('autoarima', 'false_global', 'mode or checkpoint'),
    ('autoarima', 'cross_series_fit', 'fit requires exactly'),
    ('autoarima', 'foreign_context', 'context requires exactly'),
    ('autoarima', 'future_length', 'differs from the admitted TRAIN prefix'),
    ('autoarima', 'wrong_sha', 'differs from the admitted TRAIN prefix'),
    ('autoarima', 'wrong_recipe', 'control recipe'),
    ('autoarima', 'wrong_horizon', 'official M4 horizon'),
    ('autoarima', 'future_origin', 'admitted TRAIN origin'),
    ('autogluon_deepar', 'global_subset', 'fit requires exactly'),
    ('autogluon_deepar', 'missing_global_prefix', 'fit requires exactly'),
    ('tirex', 'wrong_checkpoint', 'mode or checkpoint'),
    ('chronos2', 'finetune', 'fit requires exactly'),
])
def test_access_rejects_leakage_and_recipe_substitution(train_seal, panel, method, mutation, match):
    target, other = panel['Hourly'][:2]
    request = _access(train_seal, panel, target, method)
    reference = dict(request['context_prefixes'][target])
    if mutation == 'false_global':
        request['mode'] = 'global'
    elif mutation == 'cross_series_fit':
        request['fit_prefixes'][other] = reference
    elif mutation == 'foreign_context':
        request['context_prefixes'] = {panel['Yearly'][0]: reference}
    elif mutation == 'future_length':
        request['context_prefixes'][target]['length'] += 1
    elif mutation == 'wrong_sha':
        request['context_prefixes'][target]['sha256'] = '2' * 64
    elif mutation == 'wrong_recipe':
        request['recipe_sha256'] = '2' * 64
    elif mutation == 'wrong_horizon':
        request['horizon'] = 24
    elif mutation == 'future_origin':
        request['origin'] += 1
    elif mutation == 'global_subset':
        del request['fit_prefixes'][other]
    elif mutation == 'missing_global_prefix':
        del train_seal['prefixes'][other]
        request['seal_sha256'] = identity(train_seal)
    elif mutation == 'wrong_checkpoint':
        request['checkpoint_sha256'] = '2' * 64
    elif mutation == 'finetune':
        request['fit_prefixes'][target] = reference
    with pytest.raises(ProtocolError, match=match):
        inputs.check_access(train_seal, identity(train_seal), request, identity(request))


def test_access_uses_independent_pins_and_rejects_unverified_train_provenance(train_seal, panel):
    target = panel['Yearly'][0]
    request = _access(train_seal, panel, target, 'hankel_ridge')
    with pytest.raises(ProtocolError, match='TRAIN seal differs'):
        inputs.check_access(train_seal, '0' * 64, request, identity(request))
    with pytest.raises(ProtocolError, match='access differs'):
        inputs.check_access(train_seal, identity(train_seal), request, '0' * 64)
    with pytest.raises(ProtocolError, match='Expected an official M4 TRAIN seal'):
        wrong = dict(train_seal, role='test')
        inputs.check_access(wrong, identity(wrong), request, identity(request))
    train_seal['prefixes'][target]['train_git_blob'] = GROUPS['Hourly'].train_git_blob
    with pytest.raises(ProtocolError, match='pinned M4 source'):
        inputs.check_access(train_seal, identity(train_seal), request, identity(request))


def test_frozen_prediction_must_match_access_horizon_and_order(train_seal, panel):
    checked = _checked(train_seal, panel, panel['Yearly'][0], 'autoarima')
    record = dict(version=inputs.PREDICTION_VERSION, access_sha256=checked.access_sha256,
                  series_id=checked.series_id, steps=[1, 2, 3, 4, 5, 6], values=[1.] * 6)
    inputs.check_prediction(checked, record, identity(record))
    for update, error in [
        (dict(series_id=panel['Yearly'][1]), 'checked access record'),
        (dict(values=[1.] * 5), 'exact horizon'), (dict(steps=[2, 1, 3, 4, 5, 6]), 'step order'),
        (dict(values=[True] * 6), 'finite real'), (dict(values=[[1.]] * 6), 'finite real'),
    ]:
        bad = dict(record, **update)
        with pytest.raises(ProtocolError, match=error):
            inputs.check_prediction(checked, bad, identity(bad))


def _errors(seal, panel, target, method, *, first_step=2., source='f' * 64):
    checked = _checked(seal, panel, target, method)
    return inputs.ScopedErrors(checked, SeriesErrors(target, (first_step,) + (2.,) * (checked.horizon - 1),
                                                     (3.,) * checked.horizon), source)


def test_paired_scope_preserves_same_series_and_metric_intersection(train_seal, panel):
    target, dropped, right_only = panel['Yearly'][:3]
    graph, reference = controls.GRAPH, 'autoarima'
    left = [_errors(train_seal, panel, target, graph), _errors(train_seal, panel, dropped, graph)]
    right = [_errors(train_seal, panel, right_only, reference),
             _errors(train_seal, panel, target, reference, first_step=None)]
    reports = inputs.paired_reports(graph, reference, left, right, candidate_source='f' * 64, control_source='f' * 64)
    assert reports['interpretation'] == 'same_local_information'
    assert reports['paired_ids'] == [target] and reports['candidate_only'] == [dropped]
    assert reports['control_only'] == [right_only]
    for group in ('candidate_metrics', 'control_metrics'):
        year = reports[group]['groups']['Yearly']
        assert year['submitted'] == 1
        assert year['by_step'][0]['smape']['covered'] == year['metrics']['smape']['covered'] == 0
        assert year['by_step'][1]['smape']['covered'] == year['metrics']['mase']['covered'] == 1


def test_paired_scope_distinguishes_pretraining_and_rejects_incompatible_receipts(train_seal, panel):
    target = panel['Hourly'][0]
    graph, reference = controls.GRAPH, 'chronos2'
    candidate = _errors(train_seal, panel, target, graph)
    control = _errors(train_seal, panel, target, reference)
    pins = dict(candidate_source='f' * 64, control_source='f' * 64)
    report = inputs.paired_reports(graph, reference, [candidate], [control], **pins)
    assert report['interpretation'] == 'reference_only'
    assert report['control_mode'] == 'pretrained' and report['control_exposure']['Hourly'] == 'known_overlap'
    with pytest.raises(ProtocolError, match='same verified score source'):
        inputs.paired_reports(graph, reference, [candidate], [control],
                              candidate_source='2' * 64, control_source='f' * 64)
    wrong_source = replace(control, score_source_sha256='2' * 64)
    with pytest.raises(ProtocolError, match='series, model, horizon and score source'):
        inputs.paired_reports(graph, reference, [candidate], [wrong_source], **pins)
    wrong_seal = replace(control, access=replace(control.access, seal_sha256='2' * 64))
    with pytest.raises(ProtocolError, match='same TRAIN seal'):
        inputs.paired_reports(graph, reference, [candidate], [wrong_seal], **pins)
    wrong_origin = replace(control, access=replace(control.access, origin=control.access.origin + 1))
    with pytest.raises(ProtocolError, match='match the forecast origin'):
        inputs.paired_reports(graph, reference, [candidate], [wrong_origin], **pins)
    different_graph = _errors(train_seal, panel, panel['Hourly'][1], graph)
    different_graph = replace(different_graph, access=replace(different_graph.access, recipe_sha256='2' * 64))
    with pytest.raises(ProtocolError, match='different frozen recipes'):
        inputs.paired_reports(graph, reference, [candidate, different_graph], [control], **pins)


def test_access_cli_checks_only_two_metadata_documents(train_seal, panel, tmp_path, capsys):
    argv = []
    request = _access(train_seal, panel, panel['Yearly'][0], 'autoarima')
    for key, payload in [('seal', train_seal), ('access', request)]:
        path = tmp_path / f'{key}.json'
        path.write_text(json.dumps(payload), encoding='utf-8')
        argv.extend([f'--{key}', str(path), f'--{key}-sha256', identity(payload)])
    inputs.main(argv)
    assert json.loads(capsys.readouterr().out)['mode'] == 'local'
    with pytest.raises(SystemExit) as exc:
        inputs.main([*argv[:-1], '0' * 64])
    assert exc.value.code == 2
    assert 'access differs' in capsys.readouterr().err
