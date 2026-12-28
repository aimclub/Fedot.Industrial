"""One-way import of a verified, operator-stopped TSC TRAIN journal."""
from dataclasses import dataclass
from math import isclose
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from fedot_ind.core.optimizer.evaluation.contracts import ExecutionResult, ExecutionStatus

from ..supervised_pilot.data import canonical_bytes
from ..supervised_pilot.training import LabelCodec
from ..supervised_pilot.tsc_v3_search import ELITES, TscSpace, _loss, _proposals, _rank
from .locks import read
from .operator_stop import checkpoint_inventory, read_stop


def checked_result(key, row, folds, classes):
    if row['candidate_id'] != key or row['status'] != 'succeeded' or row['error'] is not None:
        raise ValueError('Not a successful TRAIN candidate')
    codec = LabelCodec(classes)
    scores = []
    for fold, saved in zip(folds, row['value']['folds'], strict=True):
        prob = np.asarray(saved['probabilities'], dtype=float)
        if (saved['keys'] != fold.score.rows.tolist() or prob.shape != (len(fold.score.rows), len(classes))
                or not np.isfinite(prob).all() or np.any(prob < 0)
                or not np.allclose(prob.sum(axis=1), 1, atol=1e-6)):
            raise ValueError('Invalid TSC TRAIN rows or probabilities')
        predicted = prob.argmax(axis=1)
        score = balanced_accuracy_score(codec.encode(fold.score.target), predicted)
        if (np.asarray(classes)[predicted].tolist() != saved['labels']
                or not isclose(saved['balanced_accuracy'], score, abs_tol=1e-12)):
            raise ValueError('Inconsistent saved TSC predictions')
        scores.append(score)
    result = ExecutionResult(key, ExecutionStatus.SUCCEEDED, row['duration_seconds'], row['value'])
    if not scores or not isclose(_loss(result), 1 - np.mean(scores), abs_tol=1e-12):
        raise ValueError('Inconsistent saved TSC objective')
    return result


@dataclass(frozen=True)
class TscPrefix:
    folder: Path
    source: dict

    def generations(self, profile, folds):
        seed = profile['seed']
        stop = read_stop(self.folder, self.source, profile['dataset'], seed)
        root = self.folder / 'checkpoint'
        pins, checksum = checkpoint_inventory(root)
        if checksum != self.source['checkpoint_sha256']:
            raise ValueError('TSC checkpoint inventory changed')
        original = read(root / 'search-binding.json', stop['binding_sha256'])
        expected = dict(schema=1, revision=self.source['runtime'], **profile)
        steps = stop['verified']
        if (canonical_bytes(original) != canonical_bytes(expected)
                or not 1 <= len(steps) <= profile['generations'] + 1):
            raise ValueError('Incompatible TSC source profile')
        space = TscSpace(**profile['space'])
        scores, seen, survivors = {}, set(), ()
        used = {'search-binding.json'}
        for i, step in enumerate(steps):
            folder = f'generation-{i:02d}'
            plan_name = folder + '/plan.json'
            used.add(plan_name)
            plan = read(root / plan_name, pins[plan_name])
            proposals = _proposals(space, i, seed, survivors, scores, seen)
            graphs = tuple(item.graph for item in proposals)
            keys = [g.key for g in graphs]
            if (plan != dict(index=i, candidates=keys) or len(keys) != profile['population'] - len(survivors)
                    or len(set(keys)) != len(keys) or seen.intersection(keys)):
                raise ValueError('Changed TSC generation or proposal order')
            missing, results, current = [], [], []
            for graph in graphs:
                name = f'{folder}/{graph.key}.json'
                if name not in pins:
                    missing.append(graph.key)
                    continue
                used.add(name)
                result = checked_result(graph.key, read(root / name, pins[name]), folds, profile['classes'])
                results.append(result)
                current.append((graph, _loss(result)))
            last = i == len(steps) - 1
            if (step != dict(index=i, candidates=len(keys), saved=len(current))
                    or missing != (stop[f'generation_{i}_missing'] if last else [])):
                raise ValueError('TSC checkpoint gaps differ from operator stop')
            scores.update(current)
            seen.update(keys)
            survivors = tuple(_rank((*survivors, *current))[:ELITES])
            if last:
                total = profile['population'] + profile['generations'] * (profile['population'] - ELITES)
                if (set(pins) != used or len(scores) != stop['reuse']
                        or total - len(scores) != stop['remaining_within_seed']):
                    raise ValueError('TSC checkpoint count differs from operator stop')
            yield graphs, results

    def restore(self, journal, profile, folds):
        with journal.session(dict(profile, operator_source=self.source)):
            for index, (graphs, results) in enumerate(self.generations(profile, folds)):
                checkpoint = journal.generation(index, graphs)
                for result in results:
                    checkpoint.record(result)
