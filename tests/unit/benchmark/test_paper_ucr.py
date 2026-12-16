from copy import deepcopy
from hashlib import sha256
import json

import pytest

from benchmark.industrial.experiments.supervised_pilot.space import Branch, CWT_CNN
from benchmark.industrial.experiments.supervised_pilot.tsc_space_v3 import (
    ELITES, EVOLUTION_GENERATIONS, POPULATION, VERSION, TscGraph, feature_component,
)
from benchmark.industrial.experiments.supervised_pilot.tsc_v3_official import (
    FREEZE_VERSION, SEEDS, SINGLE_SEED_FREEZE, freeze_plan,
)
from benchmark.industrial.experiments.supervised_pilot.tsc_v3_ucr import FALLBACK, PREPROCESSING, VARIABLE_LENGTH
from benchmark.industrial.protocols.paper import identity
from benchmark.industrial.protocols.paper_ucr import check_frozen_matrix, main, plan_matrix
from benchmark.industrial.protocols.paper_ucr_catalog import (
    HISTORICAL_EXPOSURE, UCR2018_DATASETS, UCR2018_TS_ARCHIVE_SHA256,
)
from benchmark.industrial.protocols.schema import ProtocolError


RUNTIME = 'c' * 64
BASELINES = {'Fungi', 'PigAirwayPressure', 'PigArtPressure', 'PigCVP'}
CLASS_ORDER = ['1', '10', '2']


def _pin(value):
    return sha256(value.encode()).hexdigest()


@pytest.fixture
def train_seal():
    entries = [dict(dataset=name, method='1nn_euclidean' if name in FALLBACK else 'evolution',
                    development=_pin(f'dev:{name}'), train_sha256=_pin(f'train:{name}'), source_rows=6,
                    processed_length=VARIABLE_LENGTH, classes={'2': 2, '10': 2, '1': 2})
               for name in sorted(UCR2018_DATASETS)]
    return dict(official_test_used=False, archive_sha256=UCR2018_TS_ARCHIVE_SHA256,
                preprocessing=PREPROCESSING, variable_length=VARIABLE_LENGTH, datasets=entries)


def _entry(seal, name):
    return next(row for row in seal['datasets'] if row['dataset'] == name)


def _graph_choice():
    graph = TscGraph.of((feature_component('recurrence_rqa', 'logreg'),))
    return dict(graph=graph.record(), graph_sha256=graph.key, loss=0.25, seed=42, classes=CLASS_ORDER.copy(),
                device='cpu', recipes={})


def _search_states(status='complete'):
    return [dict(seed=seed, status=status, sha256=_pin(str(seed))) for seed in SEEDS]


def _freeze(seal, decisions, *, version=FREEZE_VERSION):
    payload = dict(version=version, official_test_used=False, runtime_sha256=RUNTIME,
                   archive_sha256=seal['archive_sha256'], seal_sha256=identity(seal), decisions=decisions)
    if version == SINGLE_SEED_FREEZE:
        payload['archive_allowlist_sha256'] = 'b' * 64
    return dict(payload=payload, sha256=identity(payload))


@pytest.fixture
def decisions(train_seal):
    return [
        dict(_entry(train_seal, 'ACSF1'), choice=_graph_choice(), searches=_search_states()),
        dict(_entry(train_seal, 'Adiac'), choice=None, searches=_search_states('incomplete')),
        dict(_entry(train_seal, 'Fungi'), choice=None, searches=[]),
    ]


def test_full_catalog_has_two_denominators_and_only_documented_exposure(train_seal):
    rule = plan_matrix(train_seal, identity(train_seal))
    assert rule['denominators'] == {'graph_only': 124, 'with_fallback': 128}
    assert BASELINES == {row['dataset'] for row in rule['cases'] if row['status'] == 'fixed_baseline'}
    assert rule['confirmatory'] == 'blocked_no_approved_panel'
    assert rule['official_test_used'] is False
    seen = {row['dataset'] for row in rule['cases'] if row['exposure'] == 'seen'}
    assert len(seen) == 78
    assert {'ACSF1', 'ECG200', 'NonInvasiveFetalECGThorax1'} <= seen
    assert {'Yoga', 'Fungi'} <= {row['dataset'] for row in rule['cases'] if row['exposure'] == 'unknown'}
    graph_only = plan_matrix(train_seal, identity(train_seal), procedure='graph_only')
    assert BASELINES == {row['dataset'] for row in graph_only['cases']
                         if row['status'] == 'excluded_from_graph_only'}


@pytest.mark.parametrize('bad_name', ['MadeUp', 'Acsf1'])
def test_same_size_catalog_rejects_substituted_id(train_seal, bad_name):
    _entry(train_seal, 'ACSF1')['dataset'] = bad_name
    with pytest.raises(ProtocolError, match=f'missing=.*ACSF1.*unknown=.*{bad_name}'):
        plan_matrix(train_seal, identity(train_seal))


@pytest.mark.parametrize('change,match', [
    ({'dataset': 'Adiac'}, 'duplicate dataset'),
    ({'method': '1nn_euclidean'}, 'fixed UCR method evolution'),
    ({'classes': {'1': 5}}, 'class counts'),
    ({'development': 'unknown'}, 'SHA-256'),
    ({'source_rows': True}, 'must be an integer'),
])
def test_invalid_seal_entry_is_rejected_even_with_new_pin(train_seal, change, match):
    _entry(train_seal, 'ACSF1').update(change)
    with pytest.raises(ProtocolError, match=match):
        plan_matrix(train_seal, identity(train_seal))


def test_train_pin_and_release_are_checked_separately(train_seal):
    old_pin = identity(train_seal)
    train_seal['archive_sha256'] = 'f' * 64
    with pytest.raises(ProtocolError, match='trusted digest'):
        plan_matrix(train_seal, old_pin)
    with pytest.raises(ProtocolError, match='pinned UCR 2018 TRAIN'):
        plan_matrix(train_seal, identity(train_seal))


def test_variable_length_and_required_train_metadata_are_checked(train_seal):
    row = _entry(train_seal, 'AllGestureWiimoteX')
    row['processed_length'] = VARIABLE_LENGTH - 1
    with pytest.raises(ProtocolError, match='variable-length preprocessing'):
        plan_matrix(train_seal, identity(train_seal))
    del row['processed_length']
    with pytest.raises(ProtocolError, match='incomplete TRAIN seal entry'):
        plan_matrix(train_seal, identity(train_seal))


def test_freeze_check_retains_incomplete_and_missing_slots(train_seal, decisions):
    freeze = _freeze(train_seal, decisions)
    result = check_frozen_matrix(train_seal, identity(train_seal), freeze, freeze['sha256'], RUNTIME)
    assert result['coverage'] == dict(frozen_graph=1, no_completed_search=1, frozen_baseline=1,
                                      missing_frozen_decision=125)
    assert result['official_test_used'] is False
    graph_only = check_frozen_matrix(train_seal, identity(train_seal), freeze, freeze['sha256'], RUNTIME,
                                     procedure='graph_only')
    assert graph_only['coverage'] == dict(frozen_graph=1, no_completed_search=1, excluded_from_graph_only=4,
                                          missing_frozen_decision=122)


def test_existing_train_only_freeze_is_compatible_without_training(train_seal):
    candidate = {key: value for key, value in _graph_choice().items()
                 if key not in ('seed', 'classes', 'recipes', 'device')}
    steps = [dict(index=i, status='complete', carried=ELITES if i else 0,
                  candidates=POPULATION - (ELITES if i else 0), evaluated=POPULATION - (ELITES if i else 0))
             for i in range(EVOLUTION_GENERATIONS + 1)]

    def receipt(name, seed):
        entry = _entry(train_seal, name)
        return dict(dataset=name, seed=seed, graph_version=VERSION, development_sha256=entry['development'],
                    train_sha256=entry['train_sha256'], official_test_used=False, runtime_sha256=RUNTIME,
                    status='complete', steps=steps, generations=EVOLUTION_GENERATIONS, classes=CLASS_ORDER,
                    accelerator={'device': 'cpu'}, recipes={}, winner=candidate)

    freeze = freeze_plan(train_seal, receipt, RUNTIME)
    result = check_frozen_matrix(train_seal, identity(train_seal), freeze, freeze['sha256'], RUNTIME)
    assert result['coverage'] == dict(frozen_graph=124, frozen_baseline=4)


@pytest.mark.parametrize('mutation,match', [
    ({'classes': ['1', '2', '10']}, 'class order differs'),
    ({'seed': 777}, 'completed search receipt'),
    ({'loss': -0.5}, 'invalid frozen TRAIN loss'),
    ({'graph_sha256': '0' * 64}, 'graph fingerprint'),
    ({'graph': {'version': VERSION, 'fusion': 'mean',
                'components': [{'operations': ['minirocket_extractor', 'logreg'], 'parameter': 0}]}},
     'outside the TSC search space'),
])
def test_freeze_rejects_invalid_candidate_even_when_pin_matches(train_seal, decisions, mutation, match):
    decisions[0]['choice'].update(mutation)
    freeze = _freeze(train_seal, decisions)
    with pytest.raises(ValueError, match=match):
        check_frozen_matrix(train_seal, identity(train_seal), freeze, freeze['sha256'], RUNTIME)


def test_neural_freeze_requires_its_device_and_recipe_without_loading_a_model(train_seal, decisions):
    branch = Branch(CWT_CNN)
    graph = TscGraph.of((branch,))
    choice = decisions[0]['choice']
    choice.update(graph=graph.record(), graph_sha256=graph.key)
    for device in ('cpu', 'cuda:0'):
        choice['device'] = device
        freeze = _freeze(train_seal, decisions)
        with pytest.raises(ProtocolError, match='frozen CUDA device and recipes'):
            check_frozen_matrix(train_seal, identity(train_seal), freeze, freeze['sha256'], RUNTIME)
    choice['recipes'] = {branch.head: {'learning_rate': 0.001, 'batch_size': 16}}
    freeze = _freeze(train_seal, decisions)
    assert check_frozen_matrix(train_seal, identity(train_seal), freeze, freeze['sha256'],
                               RUNTIME)['coverage']['frozen_graph'] == 1
    choice['recipes'][branch.head]['learning_rate'] = 0.0
    freeze = _freeze(train_seal, decisions)
    with pytest.raises(ProtocolError, match='learning_rate must be finite and positive'):
        check_frozen_matrix(train_seal, identity(train_seal), freeze, freeze['sha256'], RUNTIME)


@pytest.mark.parametrize('change,match', [
    ({'train_sha256': 'x' * 64}, 'differs from the sealed TRAIN entry'),
    ({'choice': None}, 'completed search has no frozen winner'),
    ({'searches': _search_states()[:1]}, 'does not account for the fixed search seeds'),
    ({'searches': _search_states() + _search_states()}, 'duplicate frozen search state'),
    ({'dataset': 'OutsideArchive'}, 'subset of the pinned matrix'),
])
def test_freeze_checks_seal_and_search_identity_even_with_new_pin(train_seal, decisions, change, match):
    decisions[0].update(change)
    freeze = _freeze(train_seal, decisions)
    with pytest.raises(ProtocolError, match=match):
        check_frozen_matrix(train_seal, identity(train_seal), freeze, freeze['sha256'], RUNTIME)


def test_fallback_is_checked_even_in_the_graph_only_procedure(train_seal, decisions):
    decisions[2]['choice'] = _graph_choice()
    freeze = _freeze(train_seal, decisions)
    with pytest.raises(ProtocolError, match='fallback cannot bind'):
        check_frozen_matrix(train_seal, identity(train_seal), freeze, freeze['sha256'], RUNTIME,
                            procedure='graph_only')


def test_archived_freeze_and_unknown_cohort_are_not_admitted(train_seal, decisions):
    assert len(HISTORICAL_EXPOSURE) == 78
    archive = _freeze(train_seal, decisions, version=SINGLE_SEED_FREEZE)
    with pytest.raises(ProtocolError, match='retrospective'):
        check_frozen_matrix(train_seal, identity(train_seal), archive, archive['sha256'], RUNTIME)
    with pytest.raises(ProtocolError, match='approved independent panel'):
        plan_matrix(train_seal, identity(train_seal), cohort='confirmatory')


def test_cli_accepts_metadata_only_and_rejects_tampered_freeze(train_seal, decisions, tmp_path, capsys, monkeypatch):
    from benchmark.industrial.experiments.supervised_pilot import tsc_v3_official

    def forbidden(*args, **kwargs):
        pytest.fail('A metadata check accessed datasets or called an evaluator')

    for symbol in ('read_development', 'load_test', 'hash_archive', 'score_locked', 'score_archive', 'evaluate_tsc'):
        monkeypatch.setattr(tsc_v3_official, symbol, forbidden)
    seal_path = tmp_path / 'TRAIN-seal.json'
    freeze_path = tmp_path / 'freeze.json'
    seal_path.write_text(json.dumps(train_seal), encoding='utf-8')
    freeze = _freeze(train_seal, decisions)
    freeze_path.write_text(json.dumps(freeze), encoding='utf-8')
    seal_args = ['--seal', str(seal_path), '--seal-sha256', identity(train_seal)]
    args = ['check-freeze', *seal_args, '--freeze', str(freeze_path), '--freeze-sha256', freeze['sha256'],
            '--runtime-sha256', RUNTIME]
    main(['plan', *seal_args])
    assert len(json.loads(capsys.readouterr().out)['cases']) == 128
    main(args)
    assert json.loads(capsys.readouterr().out)['coverage']['frozen_graph'] == 1

    changed = deepcopy(freeze)
    changed['payload']['decisions'][0]['choice']['seed'] = 123
    freeze_path.write_text(json.dumps(changed), encoding='utf-8')
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    assert 'approved pre-TEST freeze' in capsys.readouterr().err


def test_confirmatory_cli_refuses_before_reading_any_metadata(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main(['plan', '--cohort', 'confirmatory', '--seal', str(tmp_path / 'not-opened'), '--seal-sha256', 'd' * 64])
    assert error.value.code == 2
    assert 'approved independent panel' in capsys.readouterr().err
