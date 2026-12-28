"""Import pinned TSER TRAIN results into the normal deterministic search journal."""
from dataclasses import asdict, dataclass
from math import isclose, isfinite
from time import time

from fedot_ind.core.optimizer.evaluation.contracts import ExecutionResult, ExecutionStatus

from ..supervised_pilot.data import canonical_bytes, digest, read_development
from ..supervised_pilot.execution import _folds
from ..supervised_pilot.protocol import search_space_version
from ..supervised_pilot.regression import score_regression
from ..supervised_pilot.search_journal import SearchJournal, runtime_revision
from .budget import tser_budget
from .locks import read


def _check_success(row, folds):
    errors = []
    for fold, saved in zip(folds, row['value']['folds'], strict=True):
        metrics = score_regression(fold.score, saved['keys'], saved['predictions'])
        if not isfinite(metrics['rmse']) or not isclose(saved['rmse'], metrics['rmse'], rel_tol=1e-10):
            raise ValueError('Saved TRAIN predictions do not match fold RMSE')
        errors.append(metrics['rmse'])
    if (row['error'] is not None or not isfinite(row['duration_seconds']) or row['duration_seconds'] < 0
            or not errors or not isclose(row['value']['loss'], sum(errors) / len(errors), rel_tol=1e-10)):
        raise ValueError('Inconsistent saved TSER score')


def _recoverable(row, cause):
    error = row.get('error') or {}
    if row['value'] is not None:
        return False
    if cause == 'tensor_cache_lock':
        return (row['status'] == 'failed' and error.get('error_type') == 'ValueError'
                and error.get('message') == 'Error creating TensorData for source_type=ndarray on backend=cpu: '
                'OperationalError: database is locked')
    return (cause == 'batch_deadline' and row['status'] == 'timed_out'
            and error.get('message') == 'Total evaluation deadline reached')


def load_prefix(output, role, recipes, source):
    """Import an exact prefix only for a pinned, explicitly identified interruption."""
    folder = output / 'prior-search'
    history = read(folder / 'search.json', source['history'])
    panel, desc = read_development(output / 'development', role['development'])
    if (history['dataset'] != panel.dataset or history['status'] != 'incomplete'
            or history['seed'] != 42 or history['official_test_used'] is not False
            or history['search_space'] != search_space_version(regression=True, expanded=True)
            or history['objective'] != 'rmse' or history['development_sha256'] != role['development']
            or history['recipes_sha256'] != digest(canonical_bytes(recipes))
            or recipes['development_sha256'] != role['development'] or not source['generations']):
        raise ValueError('Incompatible TSER source history')
    folds = _folds(panel, desc)
    budget = tser_budget()
    if len(history['generations']) > budget.generations + 1:
        raise ValueError('History exceeds the generation budget')
    successful, retry, prefix = [], [], []
    for i, (step, pin) in enumerate(zip(history['generations'], source['generations'], strict=True)):
        rows = read(folder / f'generation-{i:02d}.json', pin)
        kept = budget.elites if i else 0
        phase = 'tuning' if i in budget.tuning_generations else 'structure' if i else 'initial'
        if (step['index'] != i or step['carried'] != kept or step['phase'] != phase
                or len(rows) != budget.population - kept or step['candidates'] != len(rows)):
            raise ValueError('Unexpected proposal count or phase')
        count = 0
        for row in rows:
            if row['status'] == 'succeeded':
                _check_success(row, folds)
                successful.append(row['candidate_id'])
                count += 1
            elif i == len(history['generations']) - 1 and _recoverable(row, source.get('cause', 'batch_deadline')):
                retry.append(row['candidate_id'])
            else:
                raise ValueError('Unexpected TSER failure or gap in search history')
        if count != step['evaluated']:
            raise ValueError('Inconsistent successful candidate count')
        prefix.append(rows)
    if (not retry or not successful or successful != source['reuse'] or retry != source['retry']
            or len(set(successful + retry)) != len(successful) + len(retry)):
        raise ValueError('TSER recovery sets differ from the approved partition')
    return tuple(prefix)


@dataclass(frozen=True)
class TserJournal(SearchJournal):
    prefix: tuple

    def generation(self, index, graphs):
        # The optimizer regenerates the same proposals and RNG state before it asks for a checkpoint.
        rows = self.prefix[index] if index < len(self.prefix) else ()
        if rows:
            for graph, row in zip(graphs, rows, strict=True):
                if (graph.key != row['candidate_id']
                        or canonical_bytes(asdict(graph)) != canonical_bytes(row['graph'])):
                    raise ValueError(f'TSER graph or proposal order changed in generation {index}')
        checkpoint = super().generation(index, graphs)
        for row in rows:
            if row['status'] == 'succeeded':
                checkpoint.record(ExecutionResult(row['candidate_id'], ExecutionStatus.SUCCEEDED,
                                                  row['duration_seconds'], value=row['value']))
        return checkpoint

    def log_stage(self, item):
        with (self.directory.parent / 'search-timing.jsonl').open('ab') as stream:
            stream.write(canonical_bytes(dict(wall=time(), **asdict(item))) + b'\n')


def tser_journal(output, role, recipes, source):
    prefix = () if source is None else load_prefix(output, role, recipes, source)
    revision = digest(canonical_bytes(dict(runtime=runtime_revision(), source=source)))
    return TserJournal(output / 'checkpoint', revision, prefix)
