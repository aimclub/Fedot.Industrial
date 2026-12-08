"""Build an offline graph explorer from saved supervised suite receipts."""

import argparse
from base64 import b64encode
from dataclasses import asdict
import json
from math import isfinite
from pathlib import Path

from fedot_ind.tools.graph_visualization import render_fedot_graph
from fedot_ind.tools.supervised_graph_report import PORTABLE_REPORT, write_graph_report

from ...protocols.json_io import parse_protocol_json
from .dag import parse_dag
from .data import canonical_bytes, digest
from .space import parse_graph

MODES = ('control', 'expanded', 'tree', 'shared', 'bypass')


def _read(path):
    return parse_protocol_json(path.read_text(encoding='utf-8'))


def _candidate(row, structural):
    graph = (parse_dag if structural else parse_graph)(row['graph'])
    if graph.key != row['candidate_id']:
        raise ValueError(f'Graph digest mismatch: {row["candidate_id"]}')
    loss = row['value']['loss'] if row['status'] == 'succeeded' else None
    if loss is not None and not isfinite(loss):
        raise ValueError(f'Non-finite objective: {graph.key}')
    return dict(graph=graph.record() if structural else asdict(graph), loss=loss,
                seconds=row['duration_seconds'], status=row['status'])


def _generations(history, assessed, candidates):
    generations = history['_generations']
    archives = history['archive_history']
    if (len(generations) != len(assessed) or len(archives) != len(assessed)
            or [item['generation_num'] for item in generations] != list(range(len(assessed)))):
        raise ValueError('Generation receipts do not align with FEDOT history')
    pools = [item['data'] for item in generations]
    previous = set()
    seen = set()
    for pos, (pool, archive, new) in enumerate(zip(pools, archives, assessed)):
        active = set(pool)
        if (len(pool) != len(active) or set(new) & seen
                or not active <= (set(new) | previous)
                or any(candidates[i]['loss'] is not None and i not in active for i in new)
                or any(candidates[i]['loss'] is None for i in active)
                or not set(archive) <= (seen | active)):
            raise ValueError(f'Inconsistent membership or archive for generation {pos}')
        following = set(pools[pos + 1]) if pos + 1 < len(pools) else None
        yield dict(new=new, active=pool, carried=[i for i in pool if i in previous],
                   advances=[i for i in pool if i in following] if following is not None else None,
                   archive=archive)
        seen.update(new)
        previous = active


def _run(path, mode):
    structural = mode not in MODES[:2]
    summary = _read(path / ('result.json' if structural else 'search.json'))
    history = _read(path / 'opt_history.json')
    files = sorted(path.glob('generation-*.json'))
    if files != [path / f'generation-{pos:02d}.json' for pos in range(len(files))]:
        raise ValueError(f'Nonconsecutive generation receipts in {path.name}')
    candidates = {}
    assessed = []
    for file in files:
        rows = _read(file)
        ids = [row['candidate_id'] for row in rows]
        if len(set(ids)) != len(ids) or set(ids) & candidates.keys():
            raise ValueError(f'Duplicate new candidate in {file.name}')
        candidates.update((row['candidate_id'], _candidate(row, structural)) for row in rows)
        assessed.append(ids)
    declared = summary['winner']
    winner = declared['candidate_id' if structural else 'graph_sha256'] if declared else None
    if winner is not None and (winner not in candidates or candidates[winner]['loss'] is None):
        raise ValueError(f'Winner is missing or unscored in {path.name}')
    generations = list(_generations(history, assessed, candidates))
    return dict(winner=winner, generations=generations, candidates=candidates, status=summary['status'])


def _finalist(root, dataset, regression, spec, freeze, runs):
    mode, seed = spec['model'], spec['seed']
    receipt = _read(root / 'official' / dataset / f'{mode}.json')
    keys = ('model', 'seed', 'sha256', 'graph', 'kind')
    if (receipt['freeze_sha256'] != freeze or receipt['official_test_used'] is not True
            or any(spec[key] != receipt[key] for key in keys)
            or digest(canonical_bytes(spec['graph'])) != spec['sha256']):
        raise ValueError(f'Official receipt does not match the freeze: {dataset}/{mode}')
    graph = parse_graph(spec['graph'])
    if graph.key != runs[mode][str(seed)]['winner']:
        raise ValueError(f'Finalist is not the recorded search winner: {dataset}/{mode}')
    result = receipt['result']
    metric = 'rmse' if regression else 'accuracy'
    score = result['value']['folds'][0][metric] if result['status'] == 'succeeded' else None
    return dict(id=graph.key, mode=mode, seed=seed, metric=metric, score=score,
                status=result['status'], sha256=spec['sha256'])


def build_payload(root):
    locked = _read(root / 'frozen-candidates.json')
    payload, freeze = locked['payload'], locked['sha256']
    if digest(canonical_bytes(payload)) != freeze:
        raise ValueError('Finalist manifest digest mismatch')
    datasets = {}
    for case in payload['cases']:
        dataset = case['dataset']
        regression = case['regression']
        runs = {}
        for mode in MODES:
            family = 'quality' if mode in MODES[:2] else 'structure'
            runs[mode] = {str(seed): _run(root / family / dataset / str(seed) / mode, mode)
                          for seed in case['matched_seeds']}
        finalists = [_finalist(root, dataset, regression, spec, freeze, runs)
                     for spec in case['models'] if spec['model'] in MODES[:2]]
        if sorted(row['mode'] for row in finalists) != sorted(MODES[:2]):
            raise ValueError(f'Expected both search finalists: {dataset}')
        datasets[dataset] = dict(regression=regression, runs=runs, finalists=finalists)
    revisions = {name: payload[name] for name in ('quality_revision', 'structure_revision', 'revision')}
    return dict(datasets=datasets, freeze=freeze, revisions=revisions)


def _graph_images(datasets):
    images = {}
    for data in datasets.values():
        for by_seed in data['runs'].values():
            for run in by_seed.values():
                for key, candidate in run['candidates'].items():
                    if key not in images:
                        graph = candidate['graph']
                        parse = parse_dag if 'nodes' in graph else parse_graph
                        image = render_fedot_graph(parse(graph).to_history_graph(), dpi=90)
                        images[key] = b64encode(image).decode('ascii')
    return images


def portable_payload(root):
    payload = build_payload(root)
    payload['images'] = _graph_images(payload['datasets'])
    return dict(payload, version=PORTABLE_REPORT)


def render(root, output):
    write_graph_report(portable_payload(root), output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipts', required=True, type=Path)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--output', type=Path)
    target.add_argument('--export-payload', type=Path)
    args = parser.parse_args(argv)
    if args.export_payload is None:
        render(args.receipts, args.output)
    else:
        payload = portable_payload(args.receipts)
        args.export_payload.parent.mkdir(parents=True, exist_ok=True)
        args.export_payload.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
