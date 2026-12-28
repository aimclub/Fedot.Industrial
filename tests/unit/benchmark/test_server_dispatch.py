import json
import subprocess
from types import SimpleNamespace

import pytest

from benchmark.industrial.experiments.server_admission import dispatch
from benchmark.industrial.experiments.server_admission.comparison import check_rows, compare, summarize
from benchmark.industrial.experiments.server_admission.resources import (
    LANES, MODES, ROTATIONS, Capacity, next_lane,
)


def test_allowance_includes_foreign_use_and_unallocated_reservations():
    idle = Capacity(40441, 141, 96, 0)
    assert idle.available([]) == 3
    assert idle.available([(0, 0)]) == 2
    assert idle.available([(0, 0), (0, 0)]) == 1
    assert Capacity(24575, 141, 96, 13).available([(0, 0)]) == 0
    assert Capacity(24575, 141, 96, 13).available([(8192, 0)]) == 1
    assert Capacity(40441, 63.9, 96, 0).available([]) == 0
    assert Capacity(40441, 141, 39.9, 0).available([]) == 0
    assert Capacity(40441, float('nan'), 96, 0).available([]) == 0


def test_dynamic_grants_are_secondary_to_a_waiting_lane():
    queues = dict.fromkeys(LANES, True)
    charged = dict(tsc=10, tser=20, m4=3)
    assert next_lane('serial', queues, ['tsc'], charged) is None
    assert next_lane('adaptive', queues, ['tsc', 'm4'], charged) == 'tser'
    queues['tser'] = False
    assert next_lane('static', queues, ['tsc', 'm4'], charged) is None
    assert next_lane('adaptive', queues, ['tsc', 'm4'], charged) == 'm4'
    assert next_lane('adaptive', queues, ['m4', 'm4', 'tsc'], charged) is None
    assert next_lane('adaptive', {'tsc': [], 'tser': [], 'm4': [1]}, ['m4', 'm4'], charged) is None


def test_rotation_has_no_first_slot_bias():
    assert all(set(col) == set(MODES) for col in zip(*ROTATIONS))


@pytest.mark.parametrize('bad', ['..', '/tmp', 'a/b', ''])
def test_output_name_does_not_escape_run_root(bad):
    with pytest.raises(ValueError):
        dispatch.Job(bad, ('python',))


@pytest.mark.parametrize('pgid, status, still_owned', [
    (123, 'running', True), (456, 'running', False), (123, 'zombie', False),
])
def test_restart_checks_numeric_group_members_before_admission(tmp_path, monkeypatch, pgid, status, still_owned):
    monkeypatch.setattr(dispatch.Path, 'home', lambda: tmp_path)
    (tmp_path / '.industrial-server-admission.leases').write_text(json.dumps({123: 'previous'}))
    child = SimpleNamespace(pid=456, info={'pid': 456, 'status': status})
    monkeypatch.setattr(dispatch.psutil, 'process_iter', lambda fields: [child])
    monkeypatch.setattr(dispatch.os, 'getpgid', lambda pid: pgid, raising=False)

    def allocation():
        raise RuntimeError('Reached allocation')

    monkeypatch.setattr(dispatch, 'cpu_masks', allocation)
    with pytest.raises(RuntimeError, match='still owns' if still_owned else 'Reached allocation'):
        dispatch.run_block(tmp_path / 'work', 'serial', {'tser': [dispatch.Job('one', ('unused',))]})


@pytest.mark.parametrize('record', [
    '[]', '{"0":"x"}', '{"-1":"x"}', '{"01":"x"}', '{"1.2":"x"}', '{" 2":"x"}',
    '{"123":"x","bad":"y"}', '{"123":"x","123":"y"}', '{"1":null}', '{"2147483648":"x"}',
])
def test_bad_lease_blocks_admission_before_process_scan(tmp_path, monkeypatch, record):
    monkeypatch.setattr(dispatch.Path, 'home', lambda: tmp_path)
    (tmp_path / '.industrial-server-admission.leases').write_text(record)
    monkeypatch.setattr(dispatch.psutil, 'process_iter', lambda fields: pytest.fail('Scanned an invalid journal'))
    monkeypatch.setattr(dispatch, 'cpu_masks', lambda: pytest.fail('Unexpected allocation'))
    with pytest.raises(ValueError):
        dispatch.run_block(tmp_path / 'work', 'serial', {'tsc': [dispatch.Job('one', ('unused',))]})


def test_handoff_preserves_occupancy_until_receipt(tmp_path, monkeypatch):
    pid = 123
    cmd = ('python', 'running')
    masks = [frozenset([i]) for i in range(3)]
    proc = SimpleNamespace(create_time=lambda: 1., cpu_affinity=lambda: [0], cmdline=lambda: list(cmd))
    active = [True]
    transferred = dispatch.InheritedJob('tsc', dispatch.Job('running', cmd), pid, 1., masks[0],
                                        lambda: not active[0])
    monkeypatch.setattr(dispatch.Path, 'home', lambda: tmp_path)
    monkeypatch.setattr(dispatch, 'cpu_masks', lambda: masks)
    monkeypatch.setattr(dispatch.psutil, 'Process', lambda i: proc)
    monkeypatch.setattr(dispatch.os, 'getpgid', lambda i: pid, raising=False)
    monkeypatch.setattr(dispatch, 'observe', lambda path: Capacity(40441, 142, 94, 0))
    monkeypatch.setattr(dispatch, '_members', lambda i: [{'memory_info': SimpleNamespace(rss=1)}]
                        if i == pid and active[0] else [])

    def tick(seconds):
        active[0] = False

    monkeypatch.setattr(dispatch, 'sleep', tick)
    launched = []

    def start(job, mask, path):
        if active[0]:
            assert mask != masks[0] and job.name != 'next-tsc'
        launched.append(job.name)
        return SimpleProcess()

    class SimpleProcess:
        pid = 124

        def poll(self):
            return 0

    monkeypatch.setattr(dispatch, '_launch', start)
    journal = tmp_path / '.industrial-server-admission.leases'
    journal.write_text(json.dumps({pid: 'running'}))
    jobs = {'tsc': [dispatch.Job('next-tsc', cmd)], 'tser': [dispatch.Job('ts-retry', cmd)]}
    result = dispatch.run_block(tmp_path / 'new', 'static', jobs, inherited=(transferred,))
    assert launched == ['ts-retry', 'next-tsc']
    assert [row['job'] for row in result['completed']] == ['running', 'ts-retry', 'next-tsc']
    assert json.loads(journal.read_text()) == {}
    with pytest.raises(ValueError, match='reservations'):
        dispatch.verify_handoff({}, (transferred,), masks)
    proc.create_time = lambda: 2.
    with pytest.raises(ValueError, match='identity'):
        dispatch.verify_handoff({str(pid): 'running'}, (transferred,), masks)


def test_failed_job_blocks_further_dispatch(tmp_path, monkeypatch):
    monkeypatch.setattr(dispatch.Path, 'home', lambda: tmp_path)
    monkeypatch.setattr(dispatch, '_members', lambda pid: iter([]))
    monkeypatch.setattr(dispatch, 'sleep', lambda seconds: None)
    monkeypatch.setattr(dispatch, 'observe', lambda path: Capacity(40441, 142, 94, 0))
    monkeypatch.setattr(dispatch, 'cpu_masks', lambda: [{1}, {2}, {3}])
    started = []

    class Process:
        pid = 123

        def poll(self):
            return 9

    def start(job, mask, path):
        started.append(job.name)
        return Process()

    monkeypatch.setattr(dispatch, '_launch', start)
    jobs = {'tsc': [dispatch.Job(name, ('python',)) for name in ('one', 'two')]}
    with pytest.raises(RuntimeError, match='exited with 9'):
        dispatch.run_block(tmp_path / 'result', 'serial', jobs)
    assert started == ['one']
    assert json.loads((tmp_path / 'result/block.json').read_text())['failure']


@pytest.mark.parametrize('launch_error', [False, True])
@pytest.mark.parametrize('continue_jobs', [False, True])
def test_lane_failure_does_not_discard_other_queues(tmp_path, monkeypatch, launch_error, continue_jobs):
    monkeypatch.setattr(dispatch.Path, 'home', lambda: tmp_path)
    monkeypatch.setattr(dispatch, '_members', lambda pid: iter([]))
    monkeypatch.setattr(dispatch, 'sleep', lambda seconds: None)
    monkeypatch.setattr(dispatch, 'observe', lambda path: Capacity(40441, 142, 94, 0))
    monkeypatch.setattr(dispatch, 'cpu_masks', lambda: [{1}, {2}, {3}])
    started = []

    def start(job, mask, path):
        started.append(job.name)
        if launch_error and job.name == 'tser-0':
            raise OSError('job failed to start')

        class Process:
            pid = len(started)

            def poll(self):
                return 9 if job.name == 'tser-0' else 0
        return Process()

    monkeypatch.setattr(dispatch, '_launch', start)
    jobs = {k: [dispatch.Job(f'{k}-{i}', ('python',)) for i in range(2)] for k in LANES}
    with pytest.raises(RuntimeError, match='tser-0'):
        dispatch.run_block(tmp_path / 'result', 'static', jobs, isolate_failures=True,
                           continue_on_job_failure=continue_jobs)
    report = json.loads((tmp_path / 'result/block.json').read_text())
    continued = continue_jobs and not launch_error
    expected = ['m4-0', 'm4-1', 'tsc-0', 'tsc-1', 'tser-0']
    assert sorted(started) == expected + (['tser-1'] if continued else [])
    assert report['lane_failures']['tser'][0]['skipped'] == ([] if continued else ['tser-1'])


@pytest.mark.parametrize('error', [dict(keys=[2, 1]), dict(values=[1.0, 2.1]), dict(id='wrong'),
                                   dict(metrics={'rmse': 1.01}), dict(values=[float('nan'), 2.])])
def test_valid_time_does_not_excuse_changed_predictions(error):
    rows = [dict(id=str(n), keys=[1, 2], values=[1., 2.], metrics={'rmse': 1.}) for n in range(3)]
    assert check_rows(rows, rows) == 0
    with pytest.raises(ValueError):
        check_rows(rows, [dict(rows[0], **error), *rows[1:]])


@pytest.mark.parametrize('repeat', [False, True])
def test_missing_gpu_probe_pauses_grants_without_retrying_fits(tmp_path, monkeypatch, repeat):
    monkeypatch.setattr(dispatch.Path, 'home', lambda: tmp_path)
    monkeypatch.setattr(dispatch, '_members', lambda pid: iter([]))
    monkeypatch.setattr(dispatch, 'cpu_masks', lambda: [{1}, {2}, {3}])
    now, issued = 0, []

    def wait(seconds):
        nonlocal now
        now += seconds
        assert now <= 305

    def probe(_):
        if now == 1 or (repeat and now == 5):
            raise subprocess.TimeoutExpired('nvidia-smi', 5)
        return Capacity(40441, 142, 94, 0)

    class Process:
        pid = 123

        def poll(self):
            return 0

    def start(job, mask, path):
        issued.append((job.name, now))
        return Process()

    monkeypatch.setattr(dispatch, 'sleep', wait)
    monkeypatch.setattr(dispatch, 'observe', probe)
    monkeypatch.setattr(dispatch, '_launch', start)
    jobs = {'tsc': [dispatch.Job(name, ('python',)) for name in ('one', 'two')]}
    target = tmp_path / 'result'
    if repeat:
        with pytest.raises(RuntimeError, match='repeated telemetry timeout'):
            dispatch.run_block(target, 'serial', jobs, clock=lambda: now)
        assert issued == [('one', 0)]
        return
    result = dispatch.run_block(target, 'serial', jobs, clock=lambda: now)
    assert issued == [('one', 0), ('two', 302)]
    assert result['telemetry_timeouts'] == 1
    with pytest.raises(ValueError, match='Interrupted telemetry'):
        summarize(result, {'one': 'tsc', 'two': 'tsc'})


def test_solo_rate_excludes_wait_for_other_queues_and_balance_matters():
    completed = [dict(job=name, lane=name, started=i * 10, finished=(i + 1) * 10, seconds=10, exit_code=0)
                 for i, name in enumerate(LANES)]
    block = dict(mode='serial', completed=completed, failure=None, seconds=30)
    summary = summarize(block, dict(zip(LANES, LANES)))
    assert summary['lanes']['m4']['packets_hour'] == 360
    static = dict(summary, seconds=13)
    adaptive = dict(summary, seconds=11, lanes={**summary['lanes'], 'tsc': dict(packets_hour=120)})
    result = compare([dict(serial=summary, static=static, adaptive=adaptive)] * 3)
    assert result['recommended'] == 'static'
    with pytest.raises(ValueError):
        summarize(dict(block, completed=completed[:2]), dict(zip(LANES, LANES)))
