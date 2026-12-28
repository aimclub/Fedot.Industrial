from hashlib import sha256
import json

import numpy as np
import pytest

from benchmark.industrial.experiments.paper_series.locks import freeze, locked, read, reserve
from benchmark.industrial.experiments.paper_series.m4_score import score_group
from benchmark.industrial.experiments.paper_series.campaign import regression_order
from benchmark.industrial.protocols.paper_m4_series import SHORT
from benchmark.industrial.protocols.paper_tser_catalog import DATASETS


@pytest.mark.parametrize('catalog', [DATASETS, {'FloodModeling2'}, {'BoronConcentration', 'AustraliaRainfall'}])
def test_priorities_do_not_expand_the_release(catalog):
    names = regression_order(catalog)
    assert len(names) == len(catalog)
    assert set(names) == set(catalog)
    assert 'Tecator' not in names


def test_paper_clock_is_local_to_this_series():
    from benchmark.industrial.experiments.paper_series.budget import series_budget
    from benchmark.industrial.experiments.supervised_pilot.protocol import tsc_protocol

    budget = series_budget()
    assert budget.exclude_accelerator_queue
    assert (budget.candidate_seconds, budget.search_seconds, budget.process_seconds) == (720, 900, 1200)
    assert tsc_protocol().search.candidate_seconds == 240


def test_freeze_is_immutable_and_bound_to_task_and_plan(tmp_path):
    payload = {'graph': 'x'}
    token = freeze(tmp_path, 'plan', 'tsc', 'ACSF1', payload)
    assert locked(tmp_path, token, 'plan', 'tsc', 'ACSF1') == payload
    for args in [('plan', 'tsc', 'Adiac'), ('plan', 'tser', 'ACSF1'), ('different', 'tsc', 'ACSF1')]:
        with pytest.raises(ValueError):
            locked(tmp_path, token, *args)
    with pytest.raises(FileExistsError):
        freeze(tmp_path, 'plan', 'tsc', 'ACSF1', payload)
    (tmp_path / 'freeze.json').write_bytes(b'{}')
    with pytest.raises(ValueError):
        locked(tmp_path, token, 'plan', 'tsc', 'ACSF1')
    reserve(tmp_path, token)
    with pytest.raises(FileExistsError):
        reserve(tmp_path, token)


def test_group_waits_for_every_terminal_record_and_never_substitutes_a_failure(tmp_path):
    panel = tmp_path / 'panel'
    out = tmp_path / 'results'
    rows, pins, reads = {}, {}, []
    for i in range(1, 101):
        name = f'Y{i}'
        (out / name).mkdir(parents=True)
        if i == 100:
            rows[name] = dict(length=80, horizon=6, season=1)
            item = None
        else:
            (panel / name).mkdir(parents=True)
            data = panel / name / 'forecast-train.npy'
            np.save(data, np.arange(20, dtype=float))
            rows[name] = dict(length=20, horizon=6, season=1, train_sha256=sha256(data.read_bytes()).hexdigest())
            item = dict(method=SHORT, graph=None, final=[1.] * 6)
        pins[name] = freeze(out / name, 'p', 'm4', name, item)

    def targets(group, names):
        reads.append(group)
        return {key: np.ones(6) for key in names}

    def run(mapping):
        return score_group(panel, out, 'Yearly', rows, 'p', mapping, targets)

    with pytest.raises(ValueError):
        run(dict(list(pins.items())[:-1]))
    with pytest.raises(ValueError):
        run({**pins, 'Y99': pins['Y95']})
    assert not reads
    run(pins)
    assert reads == ['Yearly']
    summary = json.loads((out / 'Yearly' / 'coverage.json').read_text())
    assert summary == dict(total=100, scored=99, missing=['Y100'])
    assert not (out / 'Y100' / 'score.json').exists()
    assert read(out / 'Y1' / 'freeze.json', pins['Y1'])['official_test_used'] is False
    with pytest.raises(FileExistsError):
        run(pins)
    assert reads == ['Yearly']

    more = tmp_path / 'remaining'
    (more / 'Y100').mkdir(parents=True)
    rows['Y100'] = rows['Y1']
    (panel / 'Y100').mkdir()
    np.save(panel / 'Y100' / 'forecast-train.npy', np.arange(20, dtype=float))
    token = freeze(more / 'Y100', 'later', 'm4', 'Y100', dict(method=SHORT, graph=None, final=[2.] * 6))
    coverage = sha256((out / 'Yearly' / 'coverage.json').read_bytes()).hexdigest()

    def supplement(subset):
        def read_only_missing(group, names):
            assert set(names) == {'Y100'}
            return targets(group, names)

        score_group(panel, more, 'Yearly', rows, 'later', subset, read_only_missing,
                    prior_directory=out, coverage_pin=coverage)

    with pytest.raises(ValueError, match='unscored'):
        supplement({'Y1': token})
    assert reads == ['Yearly']
    supplement({'Y100': token})
    assert reads == ['Yearly', 'Yearly']
    assert json.loads((more / 'Yearly/coverage.json').read_text())['scored'] == 100
    with pytest.raises(FileExistsError):
        supplement({'Y100': token})


def test_tser_completion_requires_all_evaluations_and_correct_phase():
    from benchmark.industrial.experiments.paper_series.supervised import verify_history

    steps = [dict(index=i, carried=2 if i else 0, candidates=8 if i else 10, evaluated=8 if i else 10,
                  phase='initial' if i == 0 else 'tuning' if i in (4, 8) else 'structure') for i in range(9)]
    result = dict(status='complete', objective='rmse', search_space='tser_search_no_minirocket@2', generations=steps)
    verify_history(result)
    for bad in (dict(phase='structure'), dict(evaluated=7), dict(carried=1), dict(index=5)):
        with pytest.raises(ValueError):
            verify_history(dict(result, generations=[*steps[:4], {**steps[4], **bad}, *steps[5:]]))
    with pytest.raises(ValueError):
        verify_history(dict(result, generations=steps[:-1]))
