"""Render a portable supervised graph report without the benchmark checkout."""

import argparse
import json
from importlib.resources import files
from pathlib import Path


PORTABLE_REPORT = 'industrial_supervised_graph_report@1'
_FIELDS = frozenset(('version', 'datasets', 'freeze', 'revisions', 'images'))


def write_graph_report(payload, output: Path):
    if (not isinstance(payload, dict) or set(payload) != _FIELDS or payload['version'] != PORTABLE_REPORT
            or not all(isinstance(payload[key], dict) for key in ('datasets', 'revisions', 'images'))
            or not isinstance(payload['freeze'], str)):
        raise ValueError('Expected a portable Industrial supervised graph report')
    if not payload['datasets']:
        raise ValueError('The portable graph report has no datasets')
    embedded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    template = files('fedot_ind.tools').joinpath('supervised_graph_report.html').read_text(encoding='utf-8')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace('/* PAYLOAD */', embedded.replace('<', r'\u003c'), 1), encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--payload', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    write_graph_report(json.loads(args.payload.read_text(encoding='utf-8')), args.output)


if __name__ == '__main__':
    main()
