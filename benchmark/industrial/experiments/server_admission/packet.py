"""Run one predeclared TRAIN packet in a fresh process, with isolated Dask workers."""

from pathlib import Path
import sys
import time

from benchmark.industrial.experiments.supervised_pilot.execution import read_record, write_record
from benchmark.industrial.protocols.paper import identity
from benchmark.industrial.protocols.paper_forecast_recipes import ORDERED_WINDOWS

from .resources import GIB


def _tsc(root, output, name):
    from benchmark.industrial.experiments.supervised_pilot import paper_admission as gate

    dest = output / 'tsc'
    if not gate.run_case(root / 'inputs', dest, gate.sources()[name], 'graphs', None,
                         gate._environment(), worker_memory=8 * GIB, fit_profile=ORDERED_WINDOWS):
        raise RuntimeError(f'{name}: incomplete graph admission')
    evidence = read_record(dest / 'evidence.json')
    receipts = read_record(dest / 'receipts.json')
    return [dict(id=row['trial_sha256'], metrics=row['metrics'], **evidence[row['trial_id']]['prediction'])
            for row in receipts]


def _tser(root, output, name):
    from benchmark.industrial.experiments.supervised_pilot.execution import cuda_admission
    from benchmark.industrial.experiments.supervised_pilot.protocol import tsc_protocol
    from benchmark.industrial.experiments.supervised_pilot.staged import PilotAccelerator
    from fedot_ind.core.optimizer.evaluation.dask_config import DaskExecutionConfig
    from fedot_ind.core.optimizer.evaluation.dask_executor import DaskEvaluationSession
    from fedot_ind.core.optimizer.evaluation.dask_stages import AcceleratorBudget

    source = root / 'inputs/tser'
    seal = read_record(source / 'seal.json')
    case, = (c for c in seal['datasets'] if c['dataset'] == name)
    accelerator = PilotAccelerator(AcceleratorBudget(1, 8192), 8192, fit_profile=ORDERED_WINDOWS)
    profile = tsc_protocol()
    with DaskEvaluationSession(3, DaskExecutionConfig(memory_limit=8 * GIB)) as session:
        success = cuda_admission(session, source / name / 'development', output,
                                 profile.search, profile.profile.split_seed, case['development'],
                                 regression=True, accelerator=accelerator)
    if not success:
        raise RuntimeError(f'{name}: incomplete CUDA admission')
    scores = []
    for row in read_record(output / 'cuda_admission.json')['results']:
        fold, = row['value']['folds']
        if not fold['training'] or any(t['device'] != 'cuda:0' or t['optimizer_steps'] < 1 for t in fold['training']):
            raise RuntimeError('No CUDA training evidence')
        scores.append(dict(id=row['candidate_id'], values=fold['predictions'], keys=fold['keys'],
                           metrics=dict(rmse=fold['rmse'])))
    return scores


def _m4(root, output, name):
    from distributed import Client, LocalCluster
    from .forecast import assessment

    selection = read_record(root / 'screen/selection.json')
    path = root / 'screen' / name / 'screen.json'
    with LocalCluster(n_workers=1, threads_per_worker=1, processes=True, host='127.0.0.1',
                      dashboard_address=None, memory_limit=8 * GIB) as cluster, Client(cluster) as client:
        future = client.submit(assessment, root / 'panel', selection['cohort'], name,
                               path, selection['reports'][name], pure=False, retries=0)
        rows = future.result(timeout=900)
    write_record(output / 'forecast.json', rows)
    return [dict(id=row['family'], keys=[row['origin']], values=row['forecast'],
                 metrics=dict(rmse=row['rmse'])) for row in rows]


def main(root, pin, lane, name, output):
    from benchmark.industrial.experiments.supervised_pilot.search_journal import runtime_revision

    plan = read_record(root / 'packets.json')
    if (identity(plan) != pin or plan['runtime'] != runtime_revision() or name not in plan['cases'][lane]
            or plan.get('supervised_fit_profile') != ORDERED_WINDOWS
            or identity(read_record(root / 'screen/selection.json')) != plan['selection']
            or identity(read_record(root / 'inputs/tser/seal.json')) != plan['tser_seal']):
        raise ValueError('Unverified workload, input or runtime')
    started = time.monotonic()
    rows = {'tsc': _tsc, 'tser': _tser, 'm4': _m4}[lane](root, output, name)
    if len(rows) != 3 or len({r['id'] for r in rows}) != 3:
        raise ValueError('Expected three distinct results per case')
    write_record(output / 'record.json', dict(lane=lane, case=name, plan=pin, rows=rows,
                                              seconds=time.monotonic() - started))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:5], Path(sys.argv[5]))
