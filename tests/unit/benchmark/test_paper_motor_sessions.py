from hashlib import sha256

import pytest

from benchmark.industrial.protocols.paper import identity
from benchmark.industrial.protocols.paper_motor_sessions import DATASET, VERSION, check_fold, session_plan
from benchmark.industrial.protocols.paper_tser import TRAIN_RECEIPT_VERSION
from benchmark.industrial.protocols.paper_tser_catalog import ARCHIVE_MD5, ARCHIVE_RECORD, official_pair
from benchmark.industrial.protocols.schema import ProtocolError


@pytest.fixture
def example(tmp_path):
    train, held = official_pair(DATASET)
    content = ('@problemName ElectricMotorTemperature\n@timestamps false\n@univariate false\n'
               '@dimension 6\n@seriesLength 60\n@targetlabel true\n@data\n')
    windows = []
    for row, (profile, start) in enumerate([(9, 120), (7, 0), (9, 180), (7, 60), (3, 240)]):
        features = [[float(row + i)] * 60 for i in range(6)]
        content += ':'.join(','.join(map(str, channel)) for channel in features) + ':1.5\n'
        windows.append(dict(row=row, start=start, profile_id=profile, feature_sha256=identity(features)))
    path = tmp_path / train
    path.parent.mkdir(parents=True)
    path.write_bytes(content.encode())
    receipt = dict(version=TRAIN_RECEIPT_VERSION, dataset=DATASET, archive_record=ARCHIVE_RECORD,
                   archive_md5=ARCHIVE_MD5, train_member=train, test_member=held,
                   train_sha256=sha256(content.encode()).hexdigest(), source='synthetic')
    manifest = dict(version=VERSION, dataset=DATASET, train_sha256=receipt['train_sha256'],
                    source_sha256='a' * 64, provenance='fixture, original profile_id', windows=windows,
                    profiles=[dict(profile_id=i, start=j * 120, stop=j * 120 + 120)
                              for j, i in enumerate((7, 9, 3))])
    return tmp_path, receipt, identity(receipt), manifest


def test_missing_mapping_does_not_touch_dataset():
    assert session_plan(None, None, None)['status'] == 'not_admitted'


def test_holds_out_actual_profiles_despite_interleaving(example):
    report = session_plan(*example, identity(example[-1]))
    assert report['profile_ids'] == [9, 7, 9, 7, 3]
    assert [(f['profile_id'], f['assessment'], f['fit_size'], f['assessment_size'])
            for f in report['folds']] == [(3, [4], 4, 1), (7, [1, 3], 3, 2), (9, [0, 2], 3, 2)]


@pytest.mark.parametrize('mutate', [
    lambda m: m['windows'].pop(),
    lambda m: m['windows'][0].pop('profile_id'),
    lambda m: m['windows'][0].update(profile_id=True),
    lambda m: m['windows'][0].update(start=110),
    lambda m: m['windows'][0].update(start=180),
    lambda m: m['windows'][0].update(row=1),
    lambda m: m['windows'][0].update(feature_sha256='0' * 64),
    lambda m: m['profiles'][1].update(profile_id=7),
    lambda m: m['profiles'][1].update(start=119),
    lambda m: m.update(train_sha256='0' * 64),
    lambda m: m.update(source_sha256='untrusted'),
])
def test_rejects_inconsistent_mapping_even_when_pinned(example, mutate):
    mutate(example[-1])
    with pytest.raises(ProtocolError):
        session_plan(*example, identity(example[-1]))


def test_rejects_replaced_mapping(example):
    with pytest.raises(ProtocolError, match='trusted digest'):
        session_plan(*example, '0' * 64)


@pytest.mark.parametrize('fit,assessment', [([0, 1], [2]), ([0], [1, 2]), ([2], [0, 0])])
def test_rejects_fragmented_or_incomplete_holdout(fit, assessment):
    with pytest.raises(ProtocolError):
        check_fold(('a', 'b', 'a'), fit, assessment)
