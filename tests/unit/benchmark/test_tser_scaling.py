from dataclasses import asdict
from types import SimpleNamespace

import pytest

from benchmark.industrial.experiments.paper_series import calibration, supervised
from benchmark.industrial.experiments.paper_series.tser_probe import _overlap
from benchmark.industrial.experiments.paper_series.tser_probe_report import _check_pack, preferred_slots
from benchmark.industrial.experiments.paper_series.tser_scaling import TserExecution
from benchmark.industrial.experiments.supervised_pilot import execution
from benchmark.industrial.experiments.supervised_pilot.training import training_policy


@pytest.mark.parametrize('slots', [1, 2, 3])
def test_one_queue_reservation_for_all_neural_stages(slots):
    profile = TserExecution(slots, True).accelerator()
    budget, stage = profile.budget, profile.stage_mib
    assert budget.memory_mib == 8192
    assert budget.admits(stage, [stage] * (slots - 1) + [0])
    assert not budget.admits(stage, [stage] * slots)
    assert slots * stage <= 8192 < slots * (stage + 1)


@pytest.mark.parametrize('slots', [False, True, 0, 4, 2.0, '3'])
def test_invalid_parallelism(slots):
    with pytest.raises(ValueError):
        TserExecution(slots)


def test_no_truthy_config_or_global_defaults():
    with pytest.raises(ValueError):
        TserExecution(2, 'false')
    policy = training_policy()
    assert TserExecution().training_policy(policy, [47865]) is policy
    assert TserExecution(2, True).training_policy(policy, [47865, 8191]) is policy
    assert TserExecution(2, True).training_policy(policy, [47865, 8192]).batches == (64, 128, 256)
    assert policy.batches == (8, 16, 32)


@pytest.mark.parametrize('smallest,expected', [(8191, {8, 16, 32}), (8192, {64, 128, 256})])
def test_grid_uses_epoch_fit_not_outer_train(monkeypatch, smallest, expected):
    def fold(size):
        return SimpleNamespace(fit=SimpleNamespace(rows=range(10000)), epoch_validation=range(10000 - size))

    monkeypatch.setattr(execution, 'read_development', lambda *args: (None, {'classes': ()}))
    monkeypatch.setattr(execution, '_folds', lambda *args: (fold(9000), fold(smallest), fold(9000)))
    jobs, aliases = execution.calibration_jobs(None, 'pin', device='cuda:0', regression=True,
                                               policy_for_sizes=TserExecution(3, True).training_policy)
    assert len(aliases) == len(jobs) == 18
    assert {row['nominal']['batch_size'] for row in aliases} == expected
    assert {row['nominal']['learning_rate'] for row in aliases} == {.001, .003}
    assert {row['family'] for row in aliases} == {'cnn2d_regressor', 'tser_inception', 'tser_resnet'}


def test_search_refuses_mismatched_execution_before_starting_cluster(tmp_path):
    execution.write_record(tmp_path / 'recipes.json', {'tser_execution': asdict(TserExecution(2, True))})
    with pytest.raises(ValueError, match='profile'):
        supervised.tser_stage(tmp_path, {}, 'search', profile=TserExecution(3, True))


@pytest.mark.parametrize('success', [True, False])
def test_parallel_calibration_publishes_only_complete_decisions(tmp_path, monkeypatch, success):
    profile = TserExecution(2, True)
    job = SimpleNamespace(recipes={'cnn': execution.TrainingHyperparameters(.001, 128)})
    monkeypatch.setattr(execution, 'calibration_jobs', lambda *a, **k: ({'one': job, 'two': job}, []))
    rows = [dict(candidate_id='one', status='succeeded', value={'loss': 2.}),
            dict(candidate_id='two', status='succeeded' if success else 'failed', value={'loss': 1.})]
    monkeypatch.setattr(execution, 'calibration_batch', lambda *a, **k: dict(results=rows, stages=[], attempts=[]))

    def solve():
        return calibration.calibrate_tser(None, None, tmp_path, None, 42, 'pin',
                                          accelerator=profile.accelerator(), profile=profile)

    if success:
        selected = solve()
        assert selected['tser_execution'] == asdict(profile)
        assert selected['recipes']['cnn']['batch_size'] == 128
    else:
        with pytest.raises(RuntimeError, match='Incomplete'):
            solve()
        assert not (tmp_path / 'recipes.json').exists()
    assert execution.read_record(tmp_path / 'calibration.json')['results'] == rows


def test_timing_uses_intersections_and_not_just_distinct_worker_count():
    rows = [dict(start=0., stop=2.), dict(start=2., stop=4.), dict(start=3., stop=5.)]
    peak, levels = _overlap(rows)
    assert peak == 2 and levels['2'] == 1 and levels['1'] == 4


@pytest.mark.parametrize('mixed,choice', [((10, 9.6, 11), 1), ((10, 8, 7.9), 2), ((10, 8, 5), 3)])
def test_common_recommendation_requires_improvement_in_both_packs(mixed, choice):
    assert preferred_slots({'cnn': {1: 20, 2: 12, 3: 10}, 'mixed': dict(enumerate(mixed, 1))}) == choice


@pytest.mark.parametrize('bad', ['worker', 'overlap', 'rmse', 'peak', 'numerics', 'steps', 'missing'])
def test_overlapping_training_receipts_are_checked(bad):
    rows = [dict(pid=i, candidate=f'cnn-{i}-128', start=i, stop=i + 2, seconds=2, peak_mib=40,
                 steps=374, device='cuda:0', numerics=[False], rmse=1., match=True) for i in (0, 1)]
    expected = {r['candidate'] for r in rows}
    pack = dict(rows=rows, seconds=5., slots=2, overlap=2)
    reference = {}
    assert _check_pack(pack, 2, expected, reference) == 5.
    if bad == 'missing':
        rows.pop()
    else:
        rows[-1].update({'worker': dict(pid=0), 'overlap': dict(start=2., stop=4.),
                         'rmse': dict(rmse=1.1), 'peak': dict(peak_mib=4097), 'numerics': dict(numerics=[True]),
                         'steps': dict(steps=375)}[bad])
    with pytest.raises(ValueError):
        _check_pack(pack, 2, expected, reference)
