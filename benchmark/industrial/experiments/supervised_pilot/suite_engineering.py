"""Short controls for the Dask tail and the real candidate checkpoint."""

from pathlib import Path
from shutil import copy2, copytree

import numpy as np

from .data import read_development
from .execution import _folds, read_record, write_record
from .fold_parallelism import execute_fold_pilot, summary
from .stage_comparison import _payloads, _run
from .staged import execute_pilot_stages
from .suite_search import ACCELERATOR, WORKERS, search_one


def _tail(case):
    panel, receipt = read_development(case.path('development'), case.development)
    _, long, _ = _payloads(_folds(panel, receipt)[:2], tuple(receipt['classes']), 'cuda:0', 42)
    attempts = []
    for mode in ('whole', 'folds', 'folds', 'whole'):
        selected = execute_fold_pilot if mode == 'folds' else execute_pilot_stages
        outcome = _run((long,), WORKERS, 240, ACCELERATOR, total_timeout=145, staged_executor=selected, timeline=True)
        outcome['summary'] = summary(outcome, 145, fixed=True)
        attempts.append(dict(mode=mode, **outcome))
    return dict(dataset=case.dataset, trials=attempts, workload='one remaining InceptionTime graph',
                development_sha256=case.development, official_test_used=False)


def _predictions(run):
    rows = (row for path in sorted(run.glob('generation-*.json')) for row in read_record(path))
    out = {}
    for row in rows:
        neural = any(fold.get('training') for fold in (row['value'] or {}).get('folds', ()))
        if row['status'] == 'succeeded' and not neural:
            out[row['candidate_id']] = [fold.get('predictions', fold.get('probabilities'))
                                        for fold in row['value']['folds']]
    return out


def _cache(case, root, revision):
    baseline, cached, replay = (root / name for name in ('baseline', 'cached', 'resumed'))
    first = search_one(case, baseline, 'control', 42, revision, cache=False)
    second = search_one(case, cached, 'control', 42, revision, cache=True)
    template = cached / 'checkpoint'
    if not (replay / 'checkpoint').exists():
        target = replay / 'checkpoint'
        target.mkdir(parents=True)
        copy2(template / 'search-binding.json', target)
        copytree(template / 'generation-00', target / 'generation-00')
        # Recreate state at an interruption after the first successful candidate in generation 1.
        following = template / 'generation-01'
        if following.exists():
            staged = target / following.name
            staged.mkdir()
            copy2(following / 'plan.json', staged)
            saved = sorted(path for path in following.glob('*.json') if path.name != 'plan.json')
            if saved:
                copy2(saved[0], staged)
        saved = [item.stem for item in target.glob('generation-*/*.json') if item.name != 'plan.json']
        write_record(replay / 'preexisting.json', saved)
    restored = search_one(case, replay, 'control', 42, revision)
    base, cache = map(_predictions, (baseline, cached))
    compared = sorted(base.keys() & cache.keys())
    submitted = {row['candidate_id'] for row in restored['attempts']}
    previous = set(read_record(replay / 'preexisting.json'))
    rows = [row for path in sorted(cached.glob('generation-*.json')) for row in read_record(path)]
    return dict(dataset=case.dataset, statuses=[row['status'] for row in (first, second, restored)],
                seconds=[read_record(run / 'elapsed.json')['seconds'] for run in (baseline, cached, replay)],
                winner_keys=[row['winner']['graph_sha256'] if row['winner'] else None
                             for row in (first, second, restored)],
                compared_classical=compared,
                exact_classical=all(all(np.array_equal(a, b) for a, b in zip(base[key], cache[key], strict=True))
                                    for key in compared),
                cache_hits=sum((row['value'] or {}).get('classical_prediction_reuse', 0) for row in rows),
                reused_receipts=len(previous - submitted), repeated_receipts=sorted(previous & submitted),
                official_test_used=False)


def engineering(cases, root, revision):
    output = root / 'engineering'
    output.mkdir(exist_ok=True)
    for name in ('FloodModeling2', 'BasicMotions'):
        target = output / f'tail-{name}.json'
        if not target.exists():
            write_record(target, _tail(cases[name]))
        print(f'tail/{name}: measured', flush=True)
    path = output / 'cache.json'
    if not path.exists():
        write_record(path, _cache(cases['Coffee'], output, revision))
    print('cache/recovery: checked', flush=True)
