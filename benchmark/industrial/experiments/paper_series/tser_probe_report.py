"""Validate completed, single-host TSER timings without creating a Dask client."""
import json
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import median
import sys

from ...protocols.json_io import parse_protocol_json
from .tser_probe import CNN, SEED, _overlap


def _check_pack(pack, slots, expected, reference):
    rows = pack['rows']
    if (pack['slots'] != slots or not 0 < pack['seconds'] < float('inf')
            or len(rows) != len(expected) or {r['candidate'] for r in rows} != expected):
        raise ValueError('Different TSER probe cases or slot count')
    peak, levels = _overlap(rows)
    if peak != slots or levels[str(peak)] <= 0 or pack['overlap'] != peak:
        raise ValueError('No verified overlap at requested concurrency')
    last = {}
    for row in sorted(rows, key=lambda x: x['start']):
        key, pid = row['candidate'], row['pid']
        if (row['start'] < last.get(pid, 0.) or not row['start'] < row['stop']
                or not isclose(row['seconds'], row['stop'] - row['start'])
                or not 0 < row['peak_mib'] <= 8192 // slots or row['device'] != 'cuda:0'
                or row['steps'] != ceil(47865 / int(key.rsplit('-', 1)[1]))):
            raise ValueError('Inconsistent worker timing, steps or CUDA budget')
        last[pid] = row['stop']
        if (row['match'] is not True or not isfinite(row['rmse']) or row['rmse'] < 0
                or reference.setdefault('numerics', row['numerics']) != row['numerics']
                or not isclose(reference.setdefault(key, row['rmse']), row['rmse'], rel_tol=1e-5, abs_tol=1e-6)):
            raise ValueError('Prediction, RMSE or numerical settings changed')
    if max(last.values()) - min(r['start'] for r in rows) > pack['seconds']:
        raise ValueError('Pack clock does not enclose all training times')
    return pack['seconds']


def preferred_slots(times):
    """Use the weaker of the two improvements. Prefer fewer slots within five percent."""
    relative = {s: max(pack[s] / pack[1] for pack in times.values()) for s in (2, 3)}
    fastest = min(relative.values())
    if fastest > .95:
        return 1
    return min(s for s, ratio in relative.items() if ratio <= min(.95, fastest * 1.05))


def summarize(directory):
    def read(name):
        return parse_protocol_json((directory / f'{name}.json').read_text(encoding='utf-8'))

    def cnn(batches):
        return {f'{CNN}-{lr}-{batch}' for lr in (.001, .003) for batch in batches}

    protocol = read('protocol')
    if (protocol['official_test_used'] is not False or protocol['seed'] != SEED
            or protocol['fold'] != 0 or protocol['epochs'] != 1):
        raise ValueError('Not the expected TRAIN-only throughput probe')
    reference = {}
    old = _check_pack(read('old-1'), 1, cnn((8, 16, 32)), reference)
    expected = {'cnn': cnn((64, 128, 256)),
                'mixed': {f'{name}-0.001-128' for name in (CNN, 'tser_inception', 'tser_resnet')}}
    times = {}
    for label, cases in expected.items():
        times[label] = {s: median(_check_pack(read(f'{label}-{i}-{s}'), s, cases, reference)
                                  for i in range(2)) for s in (1, 2, 3)}
    numerics = reference.pop('numerics')
    return dict(protocol=protocol, numerics=numerics, old_seconds=old, median_seconds=times,
                preferred_slots=preferred_slots(times),
                batch_speedup=old / times['cnn'][1], validation_rmse=reference)


if __name__ == '__main__':
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2, allow_nan=False))
