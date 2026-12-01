"""Transfer only frozen official inputs and package reproducible comparison receipts."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .data import canonical_bytes, digest
from .execution import read_record, write_record
from .suite_data import DATASETS, _ts_classification, _tsv_panel, read_ucr_zip


def _ucr_match(dataset, tsv, ucr_zip):
    a = _tsv_panel(tsv, dataset, 'TEST')
    b = _ts_classification(read_ucr_zip(ucr_zip, dataset, 'TEST'), Path(f'{dataset}_TEST.ts'), dataset)
    if a.features.shape != b.features.shape or not np.allclose(a.features, b.features, atol=1e-8, rtol=2e-6):
        return False
    pairs = set(zip(a.target, b.target, strict=True))
    return len(pairs) == len(set(a.target)) == len(set(b.target))


def export_test(freeze, ucr_zip, archive_root, output):
    record = read_record(freeze)
    payload = record['payload']
    if (payload.get('version') != 'supervised-suite-freeze@1' or payload['official_test_used'] is not False
            or record['sha256'] != digest(canonical_bytes(payload))
            or tuple(row['dataset'] for row in payload['cases']) != DATASETS):
        raise ValueError('A verified official scoring freeze is required before accessing any TEST assets')
    output.mkdir(parents=True)
    sources = {}
    for row in payload['cases']:
        name = row['dataset']
        suffix = 'tsv' if name in ('ECG200', 'ArrowHead') else 'ts'
        relative = f'{name}/{name}_TEST.{suffix}'
        raw = read_ucr_zip(ucr_zip, name, 'TEST') if name == 'Coffee' else (archive_root / relative).read_bytes()
        destination = output / relative
        destination.parent.mkdir(exist_ok=True)
        destination.write_bytes(raw)
        comparable = _ucr_match(name, raw, ucr_zip) if suffix == 'tsv' else name == 'Coffee'
        sources[name] = dict(path=relative, sha256=digest(raw), standard_ucr_verified=comparable)
    write_record(output / 'test-sources.json', dict(freeze_sha256=record['sha256'], assets=sources))


def export_report(receipts, report, destination):
    allowed = {'opt_history.json', 'search.json', 'assessment.json', 'elapsed.json', 'branch-selection.json',
               'recipes.json', 'failure.json', 'result.json', 'frozen-candidates.json'}
    with ZipFile(destination, 'x', ZIP_DEFLATED) as archive:
        for item in sorted(report.iterdir()):
            if item.is_file() and item.suffix in ('.md', '.csv', '.json', '.html'):
                archive.write(item, item.name)
        for item in sorted(receipts.rglob('*.json')):
            relative = item.relative_to(receipts)
            if {'checkpoint', 'branch-cache'} & set(relative.parts):
                continue
            if item.name in allowed or item.name.startswith(('generation-', 'tail-')) or relative.parts[0] in (
                    'official', 'spd') or relative.as_posix() == 'engineering/cache.json':
                if relative.parts[0] == 'official':
                    row = read_record(item)
                    row.pop('test_target', None)
                    archive.writestr(f'receipts/{relative.as_posix()}', canonical_bytes(row))
                else:
                    archive.write(item, f'receipts/{relative.as_posix()}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    data = actions.add_parser('test-inputs')
    data.add_argument('--freeze', type=Path, required=True)
    data.add_argument('--ucr-zip', type=Path, required=True)
    data.add_argument('--archive-root', type=Path, required=True)
    data.add_argument('--output', type=Path, required=True)
    report = actions.add_parser('archive')
    report.add_argument('--receipts', type=Path, required=True)
    report.add_argument('--report', type=Path, required=True)
    report.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == 'test-inputs':
        export_test(args.freeze, args.ucr_zip, args.archive_root, args.output)
    else:
        export_report(args.receipts, args.report, args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
