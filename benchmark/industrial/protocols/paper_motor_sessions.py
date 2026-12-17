"""Leave out complete PMSM measurement sessions, never guessed groups."""

from .paper import identity
from .paper_tser import load_train
from .schema import ProtocolError, array, fields, integer, string


DATASET = 'ElectricMotorTemperature'
VERSION = 'industrial_paper_motor_sessions@1'
WIDTH = 60


def _profiles(records):
    profiles = {}
    previous_stop = 0
    for item in array(records, 'profiles'):
        fields(item, ('profile_id', 'start', 'stop'), 'profile')
        key = integer(item['profile_id'], 'profile_id', minimum=0)
        start = integer(item['start'], 'start', minimum=0)
        stop = integer(item['stop'], 'stop')
        if key in profiles or start < previous_stop or stop - start < WIDTH:
            raise ProtocolError('Overlapping, fragmented or short source profile')
        profiles[key] = start, stop
        previous_stop = stop
    return profiles


def _groups(panel, manifest):
    from ..experiments.supervised_pilot.regression import Sampling, SamplingEvidence

    profiles = _profiles(manifest['profiles'])
    windows = array(manifest['windows'], 'windows')
    if panel.features.shape != (len(windows), 6, WIDTH):
        raise ProtocolError('Expected a session assignment for every 6 x 60 TRAIN case')
    groups, starts = [], []
    for row, record in enumerate(windows):
        fields(record, ('row', 'profile_id', 'start', 'feature_sha256'), 'window')
        key = integer(record['profile_id'], 'profile_id', minimum=0)
        if key not in profiles or integer(record['row'], 'row', minimum=0) != row:
            raise ProtocolError('Unknown profile or reordered TRAIN key')
        start = integer(record['start'], 'window start', minimum=0)
        left, right = profiles[key]
        if not left <= start <= right - WIDTH:
            raise ProtocolError('Window crosses a physical session boundary')
        if identity(panel.features[row].tolist()) != record['feature_sha256']:
            raise ProtocolError('Window does not match the original TRAIN features')
        starts.append(start)
        groups.append(str(key))
    ordered = sorted(starts)
    if any(b - a < WIDTH for a, b in zip(ordered, ordered[1:])):
        raise ProtocolError('Repeated or overlapping source windows')
    if len(set(groups)) < 2:
        raise ProtocolError('At least two represented measurement sessions are required')
    return SamplingEvidence(Sampling.GROUPED, identity(manifest), tuple(panel.rows.tolist()), groups=tuple(groups))


def check_fold(groups, fit, assessment):
    """Check externally materialized indices before a model is given any rows."""
    keys = (*fit, *assessment)
    if (not fit or not assessment or any(type(i) is not int for i in keys)
            or len(keys) != len(groups) or set(keys) != set(range(len(groups)))):
        raise ProtocolError('Fold must partition all TRAIN keys exactly once')
    held = {groups[i] for i in assessment}
    if len(held) != 1 or held.intersection(groups[i] for i in fit):
        raise ProtocolError('Expected one complete held-out measurement session')


def _folds(evidence):
    for profile in sorted(set(evidence.groups), key=int):
        fit = [i for i in evidence.rows if evidence.groups[i] != profile]
        assessment = [i for i in evidence.rows if evidence.groups[i] == profile]
        check_fold(evidence.groups, fit, assessment)
        yield dict(profile_id=int(profile), fit=fit, assessment=assessment,
                   fit_size=len(fit), assessment_size=len(assessment))


def session_plan(root, receipt, receipt_sha256, manifest=None, manifest_sha256=None):
    """Admit only independently pinned source metadata; never load the official holdout."""
    base = dict(version=VERSION, dataset=DATASET, protocol='train_leave_session_out')
    if manifest is None and manifest_sha256 is None:
        return dict(base, status='not_admitted', reason='missing_verified_profile_ids', folds=[])
    fields(manifest, ('version', 'dataset', 'train_sha256', 'source_sha256', 'provenance',
                      'profiles', 'windows'), 'motor sessions')
    if (manifest['dataset'] != DATASET or manifest['version'] != VERSION
            or identity(manifest) != manifest_sha256 or manifest['train_sha256'] != receipt.get('train_sha256')):
        raise ProtocolError('Session manifest differs from its trusted digest or TRAIN binding')
    string(manifest['provenance'], 'provenance')
    digest = string(manifest['source_sha256'], 'source_sha256')
    if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ProtocolError('Invalid profile source digest')
    panel = load_train(root, DATASET, receipt, receipt_sha256)
    evidence = _groups(panel, manifest)
    return dict(base, status='admitted', manifest_sha256=evidence.source, train_sha256=manifest['train_sha256'],
                profile_ids=list(map(int, evidence.groups)), folds=list(_folds(evidence)))
