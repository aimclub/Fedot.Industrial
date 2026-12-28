"""Run the four-dataset, one-fold TRAIN gate. No search or official evaluator."""

import argparse
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import distribution, version
from pathlib import Path
import platform
import subprocess
from time import perf_counter
import traceback

import numpy as np

from ...protocols.assets import LocalAsset
from ...protocols.paper import LOCK_VERSION, PLAN_VERSION, RECEIPT_VERSION, audit, identity
from ...protocols.paper_scores import recompute
from ...protocols.paper_tsc_controls import LOCAL_MANTIS, local_controls
from ...protocols.schema import ProtocolError
from .data import prepare_tsc
from .execution import _restore_fold, read_record, write_record
from .paper_controls import control_predictions
from .protocol import TrainSource, tsc_protocol
from .training import training_policy
from .tsc_v3_admission import GpuAdmission, admission_graphs, admission_space, execute_admission


SEED = 42
GPU = GpuAdmission('cuda:0', 2, 2, 8192, 4096, 240, 900)
GRAPHS = ('shared_cwt', 'bypass_recurrence', 'shared')
BATCHES = dict(graphs=GRAPHS, controls=(LOCAL_MANTIS, 'minirocket_logreg', 'legacy_industrial'), hive=('hivecote2',))
NAMES = ('ACSF1', 'ECG200', 'ArrowHead', 'GunPoint')


def sources():
    protocol = tsc_protocol()
    cases = {case.name: case for case in protocol.datasets}
    cases['ACSF1'] = TrainSource(
        'ACSF1', (100, 1, 1460), 10, 80, LocalAsset(
            'fedot_ind/data/ACSF1/ACSF1_TRAIN.tsv', '2e35e94f6979a111a5dffddbc7c68fe486a5aab8b72f87c86d666705c207076b'),
        'f19fdfdd602867f565f3aa6f81e7f2c5a1134ec7e0c688b491c1f9d7b73ac730')
    return {name: cases[name] for name in NAMES}


def _environment():
    import torch

    checkout = Path(__file__).resolve().parents[4]
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=checkout, text=True).strip()
    if subprocess.check_output(['git', 'status', '--porcelain', '--', 'benchmark', 'fedot_ind', 'packages'],
                               cwd=checkout):
        raise ProtocolError('Commit changes before admission')
    dependencies = {name: version(name) for name in (
        'scikit-learn', 'numpy', 'torch', 'dask', 'distributed', 'aeon', 'dask-ml', 'pymonad')}
    monoid = distribution('pymonad').locate_file('pymonad/monoid.py')
    return dict(revision=revision, python=platform.python_version(), packages=dependencies,
                monoid_sha256=sha256(monoid.read_bytes()).hexdigest(),
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0))


def _freeze(directory, item, fold, methods, graphs, environment, *, fit_profile='native'):
    controls = local_controls()
    source = dict(classes=list(item.classes), keys=fold.score.rows.tolist(), values=fold.score.target.tolist())
    trials, decisions, configs = [], {}, {}
    for name in methods:
        graph = graphs.get(name)
        config = (dict(graph=graph.record(), execution=asdict(GPU), training=asdict(training_policy()))
                  if graph else controls[name]['config'])
        if graph and fit_profile != 'native':
            config['fit_profile'] = fit_profile
        configs[name] = config
        trial = dict(id=name, method=name, task='tsc', dataset=item.source.name, source='local_train_tsv',
                     release='four_case_admission_v1', train_sha256=item.source.asset.sha256,
                     split_sha256=identity(asdict(item.splits.inner[0])), exposure='seen',
                     exposure_evidence='historical UCR benchmark; not an independent panel',
                     method_revision=environment['revision'] if graph else controls[name]['revision'],
                     method_kind='graph' if graph else 'baseline', config_sha256=identity(config),
                     environment_sha256=identity(environment), seed=SEED,
                     budget=dict(candidate_limit=1 if graph else None, search_seconds=None))
        trials.append(trial)
        decisions[name] = dict(graph_sha256=graph.key if graph else None, score_source_sha256=identity(source),
                               decision_sha256=identity(dict(trial=trial, config=config)))
    plan = dict(version=PLAN_VERSION, cohort='exploratory', score_role='train_holdout', trials=trials)
    locks = dict(version=LOCK_VERSION, plan_sha256=identity(plan), decisions=decisions)
    audit(plan, identity(plan), locks=locks, locks_sha256=identity(locks))
    for name, record in dict(plan=plan, locks=locks, configs=configs, environment=environment,
                             split=asdict(item.splits.inner[0])).items():
        write_record(directory / f'{name}.json', record)
    print(item.source.name, 'plan', identity(plan), 'locks', identity(locks), flush=True)
    return plan, locks, source


def _prediction(source, values):
    probabilities = np.asarray(values, dtype=float)
    if (probabilities.shape != (len(source['keys']), len(source['classes']))
            or not np.isfinite(probabilities).all() or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-6)):
        raise ProtocolError('Invalid admission probabilities')
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    return dict(keys=source['keys'], classes=source['classes'], values=probabilities.tolist())


def _graph_output(graph, result, source):
    if result.status.value != 'succeeded':
        raise ProtocolError(f'{result.status.value}: {result.error}')
    row, = result.value['folds']
    if result.candidate_id != graph.key or row['keys'] != source['keys']:
        raise ProtocolError('Dask changed the candidate or object keys')
    traces = row['training']
    if graph.requires_cuda and (not traces or any(
            t['device'] != GPU.device or t['optimizer_steps'] <= 0 for t in traces)):
        raise ProtocolError('Missing CUDA training evidence')
    prediction = _prediction(source, row['probabilities'])
    for key, value in recompute('tsc', source, prediction).items():
        if not np.isclose(row[key], value, atol=1e-10, rtol=1e-10):
            raise ProtocolError(f'Worker metric mismatch: {key}')
    return prediction, dict(seconds=result.duration_seconds, training=traces,
                            peak_reserved_mib=result.value.get('peak_reserved_mib'))


def replay(directory, pins):
    def read(name):
        return read_record(directory / f'{name}.json')

    return audit(read('plan'), pins['plan'], read('receipts'), locks=read('locks'), locks_sha256=pins['locks'],
                 evidence=read('evidence'), results_sha256=pins['results'])


def _methods(batch, control):
    if control is None:
        return BATCHES[batch]
    if batch != 'controls' or control not in BATCHES[batch]:
        raise ProtocolError('Only individual controls may be retried')
    return (control,)


def run_case(root, directory, case, batch, weights, environment, *, control=None, worker_memory="auto",
             fit_profile='native'):
    methods = _methods(batch, control)
    directory.mkdir()
    item = prepare_tsc(root, case, tsc_protocol().profile)
    fold = _restore_fold(item.panel, asdict(item.splits.inner[0]))
    graphs = {}
    if batch == 'graphs':
        graphs = dict(zip(methods, admission_graphs(admission_space(fold, item.classes), SEED), strict=True))
    plan, locks, source = _freeze(directory, item, fold, methods, graphs, environment, fit_profile=fit_profile)
    pins = dict(plan=identity(plan), locks=identity(locks))
    start = perf_counter()
    results, traces, receipts, vectors = {}, {}, [], {}
    if graphs:
        packet, stages, recipe = execute_admission(tuple(graphs.values()), fold, item.classes, SEED, GPU,
                                                   worker_memory=worker_memory, fit_profile=fit_profile)
        write_record(directory / 'dask.json', dict(stages=list(map(asdict, stages)), recipe=asdict(recipe)))
        results = dict(zip(methods, packet, strict=True))
    for trial in plan['trials']:
        name = trial['id']
        binding = dict(version=RECEIPT_VERSION, trial_id=name, trial_sha256=identity(trial), plan_sha256=pins['plan'])
        started = perf_counter()
        try:
            if graphs:
                prediction, traces[name] = _graph_output(graphs[name], results[name], source)
            else:
                trace = {}
                values = control_predictions(name, fold.fit, fold.score.features, item.classes, SEED,
                                             weights=weights, trace=trace)
                prediction = _prediction(source, values)
                traces[name] = dict(seconds=perf_counter() - started, **trace)
            metrics = recompute('tsc', source, prediction)
            vectors[name] = dict(source=source, prediction=prediction)
            receipts.append(dict(**binding, **locks['decisions'][name], status='scored', score_role=plan['score_role'],
                                 predictions_sha256=identity(prediction), metrics=metrics))
            print(case.name, name, 'scored', round(traces[name]['seconds'], 3), flush=True)
        except Exception as error:
            # Isolate this method but make the entire admission fail, never substitute a control.
            traceback.print_exc()
            status = results[name].status.value if graphs else 'failed'
            traces[name] = dict(seconds=results[name].duration_seconds if graphs else perf_counter() - started)
            receipts.append(dict(**binding, status='timed_out' if status == 'timed_out' else 'failed',
                                 reason=f'{type(error).__name__}: {error}'.strip()))
    traces['wall_seconds'] = perf_counter() - start
    pins['results'] = identity(dict(receipts=receipts, evidence=vectors))
    print(case.name, 'results', pins['results'], flush=True)
    for name, record in dict(receipts=receipts, evidence=vectors, timing=traces).items():
        write_record(directory / f'{name}.json', record)
    report = replay(directory, pins)
    if report != replay(directory, pins):
        raise ProtocolError('Unstable offline replay')
    write_record(directory / 'verified.json', report)
    return report['coverage']['scored'] == len(methods)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch', choices=BATCHES, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--control', choices=BATCHES['controls'])
    parser.add_argument('--dataset', choices=NAMES, action='append')
    args = parser.parse_args(argv)
    if args.control and args.batch != 'controls':
        parser.error('Individual retries require --batch controls')
    if (LOCAL_MANTIS in _methods(args.batch, args.control)) != bool(args.weights):
        parser.error('Supply pinned weights only for Mantis')
    selected = args.dataset or NAMES
    if len(set(selected)) != len(selected):
        parser.error('Repeated admission case')
    cases, environment = sources(), _environment()
    args.output.mkdir(parents=True)
    completed = []
    for name in selected:
        completed.append(run_case(args.root, args.output / name, cases[name], args.batch, args.weights, environment,
                                  control=args.control))
    return 0 if all(completed) else 1


if __name__ == '__main__':
    raise SystemExit(main())
