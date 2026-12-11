"""Render a portable supervised graph report without the benchmark checkout."""

import argparse
import json
from importlib.resources import files
from pathlib import Path


PORTABLE_REPORT = 'industrial_supervised_graph_report@1'
_FIELDS = frozenset(('version', 'datasets', 'freeze', 'revisions', 'images'))
_SEARCH_MODES = ('control', 'expanded')
_DISPLAY_MODES = (*_SEARCH_MODES, 'tree', 'shared', 'bypass')
_GENERATION_LISTS = ('new', 'carried', 'active', 'archive')


def _validate_run(run, location):
    generations = run.get('generations') if isinstance(run, dict) else None
    if not isinstance(generations, list) or not generations:
        raise ValueError(f'{location}: expected non-empty generations')
    candidates = run.get('candidates')
    if not isinstance(candidates, dict) or not all(
        isinstance(entry, dict) and isinstance(entry.get('graph'), dict) for entry in candidates.values()
    ):
        raise ValueError(f'{location}: expected candidates with their graphs')
    discovered = set()
    for index, generation in enumerate(generations):
        if not isinstance(generation, dict) or not all(
            isinstance(generation.get(key), list) for key in _GENERATION_LISTS
        ):
            raise ValueError(f'{location}: invalid generation {index} lists')
        advances = generation.get('advances')
        if advances is not None and not isinstance(advances, list):
            raise ValueError(f'{location}: invalid advances in generation {index}')
        for key in (*_GENERATION_LISTS, 'advances'):
            for candidate in generation.get(key) or ():
                if not isinstance(candidate, str) or candidate not in candidates:
                    raise ValueError(f'{location}: unknown candidate {candidate!r} in generation {index}')
        if not (generation['new'] or generation['carried']):
            raise ValueError(f'{location}: no selectable candidates in generation {index}')
        discovered.update(generation['new'])
    return discovered


def _validate_dataset(dataset, location):
    if not isinstance(dataset, dict) or not isinstance(dataset.get('regression'), bool):
        raise ValueError(f'{location}: expected a dataset with a task type')
    runs = dataset.get('runs')
    if not isinstance(runs, dict) or not runs:
        raise ValueError(f'{location}: expected non-empty runs')
    if runs.keys() - set(_DISPLAY_MODES):
        raise ValueError(f'{location}: unsupported search mode')

    discovered = {}
    for mode in _DISPLAY_MODES:
        seeds = runs.get(mode)
        if not isinstance(seeds, dict) or not seeds:
            raise ValueError(f'{location}: expected runs for mode {mode}')
        for seed, run in seeds.items():
            discovered[mode, seed] = _validate_run(run, f'{location}/{mode}/{seed}')

    finalists = dataset.get('finalists')
    if not isinstance(finalists, list) or len(finalists) != len(_SEARCH_MODES):
        raise ValueError(f'{location}: expected the two search finalists')
    modes = set()
    for finalist in finalists:
        if not isinstance(finalist, dict):
            raise ValueError(f'{location}: invalid finalist')
        mode, seed, candidate = finalist.get('mode'), finalist.get('seed'), finalist.get('id')
        if (mode not in _SEARCH_MODES or mode in modes or not isinstance(candidate, str)
                or candidate not in discovered.get((mode, str(seed)), ())):
            raise ValueError(f'{location}: finalist must refer to a graph recorded in its run')
        modes.add(mode)


def write_graph_report(payload, output: Path):
    if (not isinstance(payload, dict) or set(payload) != _FIELDS or payload['version'] != PORTABLE_REPORT
            or not all(isinstance(payload[key], dict) for key in ('datasets', 'revisions', 'images'))
            or not isinstance(payload['freeze'], str)):
        raise ValueError('Expected a portable Industrial supervised graph report')
    if not payload['datasets']:
        raise ValueError('The portable graph report has no datasets')
    for name, dataset in payload['datasets'].items():
        _validate_dataset(dataset, name)
    embedded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    template = files('fedot_ind.tools').joinpath('supervised_graph_report.html').read_text(encoding='utf-8')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace('/* PAYLOAD */', embedded.replace('<', r'\u003c'), 1), encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--payload', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists() and args.output.samefile(args.payload):
        parser.error('--output must not overwrite the input --payload')
    try:
        write_graph_report(json.loads(args.payload.read_text(encoding='utf-8')), args.output)
    except ValueError as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
