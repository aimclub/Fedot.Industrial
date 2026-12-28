"""Only explicit, independently pinned TRAIN snapshots can cross a runtime boundary."""
from hashlib import sha256

from ..supervised_pilot.branch_cache import _is_digest
from ..supervised_pilot.data import canonical_bytes
from .locks import read


def operator_source(plan, lane, name):
    source = plan['inputs'].get('operator_resume', {}).get(lane, {}).get(name)
    if source is not None:
        fields = {'sha256', 'runtime', 'plan_sha256'}
        if lane == 'tsc':
            from ..supervised_pilot.tsc_v3_official import SEEDS
            fields.add('checkpoint_sha256')
            seeds = [job['seed'] for job in plan['tsc']['jobs']
                     if job['dataset'] == name and type(job['seed']) is int and job['seed'] in SEEDS]
        else:
            seeds = [plan['seed']]
        if (set(source) != fields | {'seed'} or any(not _is_digest(source[k]) for k in fields)
                or type(source['seed']) is not int or seeds.count(source['seed']) != 1):
            raise ValueError('Expected explicit operator snapshot pins')
    return source


def read_stop(folder, source, name, seed):
    previous = read(folder / 'stop.json', source['sha256'])
    if (previous['dataset'] != name or type(previous['seed']) is not int
            or previous['seed'] != seed or source['seed'] != seed
            or previous['status'] != 'interrupted_by_operator' or previous['official_test_used'] is not False
            or previous['runtime'] != source['runtime'] or previous['plan_sha256'] != source['plan_sha256']):
        raise ValueError('Incompatible operator stop')
    return previous


def checkpoint_inventory(directory):
    """Digest of relative file names and bytes; the coordinator lock is not evidence."""
    records = {p.relative_to(directory).as_posix(): sha256(p.read_bytes()).hexdigest()
               for p in directory.rglob('*.json')}
    return records, sha256(canonical_bytes(records)).hexdigest()
