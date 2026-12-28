"""Replay a complete TSER search from TRAIN predictions, without fitting any graph."""
from dataclasses import asdict
from math import isfinite
from random import Random

import numpy as np

from ..supervised_pilot.data import canonical_bytes, digest, read_development
from ..supervised_pilot.execution import read_record
from ..supervised_pilot.regression import score_regression
from ..supervised_pilot.space import initial, proposals, rank


def _check_rmse(value, expected):
    if type(value) not in (int, float) or not isfinite(value) or value < 0 or value != expected:
        raise ValueError('TSER loss differs from TRAIN predictions')


def _score(graph, row, panels):
    if (row['status'] != 'succeeded' or row['error'] is not None or row['candidate_id'] != graph.key
            or canonical_bytes(row['graph']) != canonical_bytes(asdict(graph))):
        raise ValueError('Invalid TSER generation or proposal order')
    value = row['value']
    scores = []
    for panel, fold in zip(panels, value['folds'], strict=True):
        rmse = score_regression(panel, fold['keys'], fold['predictions'])['rmse']
        _check_rmse(fold['rmse'], rmse)
        scores.append(rmse)
    loss = float(np.mean(scores))
    _check_rmse(value['loss'], loss)
    return loss


def verify_winner(output, role, result):
    panel, meta = read_development(output / 'development', role['development'])
    if (panel.dataset != result['dataset'] or meta['split_sha256'] != role['split']
            or meta['classes'] or not meta['inner']):
        raise ValueError('Different TSER development data')
    panels = tuple(panel.take(fold['score']) for fold in meta['inner'])
    rng = Random(result['seed'])
    evaluated, seen, pins = {}, set(), []
    for index, step in enumerate(result['generations']):
        if index == 0:
            graphs = initial(regression=True, expanded=True)
        else:
            # At each complete step the carried elites are the best of the entire prefix.
            best = rank(evaluated.items())
            tune = step['phase'] == 'tuning'
            parents = best if tune else best[:step['carried']]
            graphs = proposals(tuple(graph for graph, _ in parents), seen, step['candidates'],
                               tune=tune, rng=rng, regression=True, expanded=True)
        rows = read_record(output / f'generation-{index:02d}.json')
        if len(graphs) != step['candidates'] or not isinstance(rows, list):
            raise ValueError('Incomplete TSER evidence')
        for graph, row in zip(graphs, rows, strict=True):
            evaluated[graph] = _score(graph, row, panels)
            seen.add(graph.key)
        pins.append(digest(canonical_bytes(rows)))

    graph, loss = rank(evaluated.items())[0]
    winner = result['winner']
    if (winner['graph_sha256'] != graph.key
            or canonical_bytes(winner['graph']) != canonical_bytes(asdict(graph))):
        raise ValueError('TSER winner is not the first ranked TRAIN candidate')
    _check_rmse(winner['loss'], loss)
    return digest(canonical_bytes(pins))
