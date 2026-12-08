"""Reproduce the supervised benchmark suite without opening TEST during search."""

import argparse
from pathlib import Path

from .execution import read_record, write_record
from .search_journal import runtime_revision
from .suite_data import cohort, prepare_coffee, read_ucr_zip
from .suite_search import evaluate_train


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    coffee = actions.add_parser('prepare-coffee')
    coffee.add_argument('--train', required=True, type=Path)
    coffee.add_argument('--output', required=True, type=Path)
    train_only = actions.add_parser('extract-coffee-train')
    train_only.add_argument('--ucr-zip', required=True, type=Path)
    train_only.add_argument('--output', required=True, type=Path)
    for action in ('quality', 'engineering', 'structure', 'freeze', 'official'):
        stage = actions.add_parser(action)
        stage.add_argument('--tsc', required=True, type=Path)
        stage.add_argument('--tser', required=True, type=Path)
        stage.add_argument('--coffee', required=True, type=Path)
        stage.add_argument('--output', required=True, type=Path)
        if action == 'official':
            stage.add_argument('--test-root', required=True, type=Path)
        if action in ('quality', 'structure'):
            stage.add_argument('--dataset')
    return parser


def _bind(root, cases, revision, action):
    root.mkdir(parents=True, exist_ok=True)
    path = root / f'{action}-binding.json'
    row = dict(revision=revision, cases={name: dict(development=case.development, assessment=case.assessment)
                                         for name, case in cases.items()})
    if not path.exists():
        write_record(path, row)
    elif row != read_record(path):
        raise ValueError(f'{action} belongs to another runtime or cohort')


def main(argv=None):
    args = _arguments().parse_args(argv)
    if args.action == 'extract-coffee-train':
        with args.output.open('xb') as handle:
            handle.write(read_ucr_zip(args.ucr_zip, 'Coffee', 'TRAIN'))
        return 0
    if args.action == 'prepare-coffee':
        prepare_coffee(args.train, args.output)
        return 0
    args.output = args.output.resolve()
    cases = cohort(args.tsc, args.coffee, args.tser)
    revision = runtime_revision()
    _bind(args.output, cases, revision, args.action)
    if args.action == 'quality':
        selected = cases if args.dataset is None else {args.dataset: cases[args.dataset]}
        evaluate_train(selected, args.output, revision)
    elif args.action == 'structure':
        from .suite_structure import compare_spd, compare_structure
        selected = cases if args.dataset is None else {args.dataset: cases[args.dataset]}
        compare_structure(selected, args.output, revision)
        compare_spd(selected, args.output)
    elif args.action == 'engineering':
        from .suite_engineering import engineering
        engineering(cases, args.output, revision)
    else:
        from .suite_official import freeze, score_official
        if args.action == 'freeze':
            freeze(cases, args.output, revision)
        else:
            score_official(cases, args.output, args.test_root, revision)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
