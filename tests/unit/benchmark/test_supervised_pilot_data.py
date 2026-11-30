from dataclasses import replace
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import protocol as pilot_protocol
from benchmark.industrial.experiments.supervised_pilot.data import (
    Panel, digest, load_train, prepare_tsc, read_development, seal_tsc, tsc_splits,
)
from benchmark.industrial.experiments.supervised_pilot.protocol import parse_tsc_protocol, tsc_protocol
from benchmark.industrial.protocols.assets import AssetCorrupt, AssetIncompatible, AssetUnavailable, LocalAsset
from benchmark.industrial.protocols.json_io import parse_protocol_json
from benchmark.industrial.protocols.schema import ProtocolError


def test_protocol_parses_without_local_sources_and_preserves_order():
    protocol = tsc_protocol()
    payload = protocol.as_payload()
    assert parse_tsc_protocol(parse_protocol_json(json.dumps(payload))) == protocol
    assert tuple(source.name for source in protocol.datasets) == ('ECG200', 'GunPoint', 'ArrowHead', 'BasicMotions')
    assert protocol.tasks()[:2] == (('ECG200', 42), ('ECG200', 123))
    assert len(protocol.tasks()) == 8
    with pytest.raises(ProtocolError, match='unknown'):
        parse_tsc_protocol({**payload, 'test_root': 'unused'})
    with pytest.raises(ProtocolError, match='ordered dataset'):
        parse_tsc_protocol({**payload, 'datasets': list(reversed(payload['datasets']))})


@pytest.mark.parametrize(('field', 'message'), [
    ('sha256', 'TRAIN.*SHA-256'),
    ('split_sha256', 'split SHA-256'),
])
def test_manifest_cannot_replace_a_published_digest(field, message):
    payload = tsc_protocol().as_payload()
    payload['datasets'][1][field] = 'a' * 64
    with pytest.raises(ProtocolError, match=message):
        parse_tsc_protocol(payload)


def test_manifest_cannot_repin_same_label_rows_after_a_swap(tmp_path, monkeypatch):
    protocol = tsc_protocol()
    profile = replace(protocol.profile, sklearn=version('scikit-learn'))
    labels = np.repeat(['a', 'b'], 25)
    rows = [f'{label}\t{index}\n'.encode() for index, label in enumerate(labels)]
    original = b''.join(rows)
    asset = LocalAsset('GunPoint_TRAIN.tsv', digest(original))
    source = replace(protocol.datasets[1], asset=asset, shape=(50, 1, 1),
                     split_sha256=tsc_splits(labels, profile).identity)
    release = replace(protocol, profile=profile, datasets=(protocol.datasets[0], source, *protocol.datasets[2:]))
    (tmp_path / 'tsc.json').write_text(json.dumps(release.as_payload()), encoding='utf-8')
    monkeypatch.setattr(pilot_protocol, 'files', lambda _: tmp_path)
    train = tmp_path / asset.path
    train.write_bytes(original)
    before = prepare_tsc(tmp_path, parse_tsc_protocol(release.as_payload()).datasets[1], profile)

    rows[0], rows[1] = rows[1], rows[0]
    swapped = b''.join(rows)
    train.write_bytes(swapped)
    changed = replace(source, asset=replace(asset, sha256=digest(swapped)))
    after = prepare_tsc(tmp_path, changed, profile)
    assert before.splits.identity == after.splits.identity
    assert before.panel.features[0, 0, 0] != after.panel.features[0, 0, 0]
    payload = release.as_payload()
    payload['datasets'][1]['sha256'] = changed.asset.sha256
    with pytest.raises(ProtocolError, match='GunPoint: TRAIN.*SHA-256'):
        parse_tsc_protocol(payload)


def test_take_preserves_key_alignment_on_a_reordered_panel():
    panel = Panel('GunPoint', np.array([0, 1]), np.array([[[2.0]], [[5.0]]]), np.array(['a', 'b']))
    reordered = panel.take([1, 0])
    assert reordered.rows.tolist() == [1, 0]
    picked = reordered.take([1])
    assert picked.rows.tolist() == [1]
    assert picked.features.tolist() == [[[5.0]]]
    assert picked.target.tolist() == ['b']
    with pytest.raises(ProtocolError, match='unavailable'):
        reordered.take([2])


@pytest.fixture
def fixture_protocol(tmp_path):
    base = tsc_protocol()
    profile = replace(base.profile, sklearn=version('scikit-learn'))
    target = np.array(['even', 'odd'] * 20)
    content = ''.join(f'{label}\t{index}\t{-index}\n' for index, label in enumerate(target)).encode()
    asset = LocalAsset('ECG200_TRAIN.tsv', digest(content))
    source = replace(base.datasets[0], asset=asset, shape=(40, 1, 2), development_size=32,
                     split_sha256=tsc_splits(target, profile).identity)
    (tmp_path / asset.path).write_bytes(content)
    return replace(base, profile=profile, datasets=(source,))


def test_sealed_development_does_not_read_or_contain_assessment(tmp_path, fixture_protocol, monkeypatch):
    root = tmp_path / 'frozen'
    seal = seal_tsc(fixture_protocol, tmp_path, root)
    assert seal == seal_tsc(fixture_protocol, tmp_path, tmp_path / 'another')
    with pytest.raises(FileExistsError):
        seal_tsc(fixture_protocol, tmp_path, root)
    opened = []
    real_open = Path.open

    def record_open(path, *args, **kwargs):
        opened.append(path)
        assert 'assessment' not in path.parts and '_TEST' not in path.name
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', record_open)
    dev = root / 'ECG200' / 'development'
    panel, description = read_development(dev, seal['datasets'][0]['development'])
    assert opened == [dev / 'receipt.json', dev / 'panel.npz']
    assert panel.features.shape == (32, 1, 2)
    np.testing.assert_array_equal(panel.features[:, 0, 0], panel.rows)
    assert 'assessment' not in description
    assert tuple(panel.rows) == tuple(description['development'])
    assessment_id = next(i for i in range(40) if i not in panel.rows)
    with pytest.raises(ProtocolError, match='unavailable'):
        panel.take([assessment_id])
    for fold in description['inner']:
        assert not set(fold['fit']) & set(fold['score'])
        assert set(fold['epoch_fit']) | set(fold['epoch_validation']) == set(fold['fit'])


def test_missing_train_cannot_read_test(tmp_path, fixture_protocol, monkeypatch):
    train = tmp_path / 'ECG200_TRAIN.tsv'
    train.rename(tmp_path / 'ECG200_TEST.tsv')
    source = fixture_protocol.datasets[0]

    def forbidden(*args, **kwargs):
        pytest.fail('A missing TRAIN source must not open a file')

    monkeypatch.setattr(Path, 'open', forbidden)
    with pytest.raises(AssetUnavailable):
        load_train(tmp_path, source)
    with pytest.raises(ProtocolError, match='TRAIN'):
        replace(source, asset=LocalAsset('ECG200_TEST.tsv', source.asset.sha256))


def test_a_changed_source_or_split_cannot_create_a_seal(tmp_path, fixture_protocol):
    source = fixture_protocol.datasets[0]
    wrong_split = replace(fixture_protocol, datasets=(replace(source, split_sha256='a' * 64),))
    bundle = tmp_path / 'seal'
    with pytest.raises(ProtocolError, match='split SHA-256'):
        seal_tsc(wrong_split, tmp_path, bundle)
    train = tmp_path / source.asset.path
    train.write_bytes(train.read_bytes() + b'\n')
    with pytest.raises(AssetCorrupt, match='SHA-256'):
        seal_tsc(fixture_protocol, tmp_path, bundle)
    assert not bundle.exists()


@pytest.mark.parametrize('receipt_role', ['development', 'assessment'])
def test_assessment_directory_is_rejected_before_opening_files(tmp_path, fixture_protocol, monkeypatch, receipt_role):
    seal = seal_tsc(fixture_protocol, tmp_path, tmp_path / 'seal')
    root = tmp_path / 'seal' / 'ECG200'
    opened = []
    real_open = Path.open

    def record_open(path, *args, **kwargs):
        opened.append(path)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', record_open)
    with pytest.raises(ProtocolError, match='development receipt'):
        read_development(root / 'assessment', seal['datasets'][0][receipt_role])
    assert not opened


def test_development_alias_of_assessment_is_rejected_before_open(tmp_path, fixture_protocol, monkeypatch):
    seal = seal_tsc(fixture_protocol, tmp_path, tmp_path / 'seal')
    alias = tmp_path / 'development'
    try:
        alias.symlink_to(tmp_path / 'seal' / 'ECG200' / 'assessment', target_is_directory=True)
    except OSError:
        pytest.skip('Directory symlinks are unavailable')

    def forbidden(*args, **kwargs):
        pytest.fail('A directory redirected to assessment must not open a file')

    monkeypatch.setattr(Path, 'open', forbidden)
    with pytest.raises(AssetIncompatible, match='different role'):
        read_development(alias, seal['datasets'][0]['development'])


def test_development_file_changes_are_rejected(tmp_path, fixture_protocol):
    seal = seal_tsc(fixture_protocol, tmp_path, tmp_path / 'seal')
    root = tmp_path / 'seal' / 'ECG200'
    (root / 'development' / 'panel.npz').write_bytes(b'tampered')
    with pytest.raises(AssetCorrupt):
        read_development(root / 'development', seal['datasets'][0]['development'])


def test_failed_seal_write_does_not_publish_an_incomplete_bundle(tmp_path, fixture_protocol, monkeypatch):
    bundle = tmp_path / 'results' / 'seal'
    write_bytes = Path.write_bytes

    def fail_assessment_panel(path, content):
        if path.parent.name == 'assessment' and path.name == 'panel.npz':
            raise OSError('assessment write failed')
        return write_bytes(path, content)

    with monkeypatch.context() as fault:
        fault.setattr(Path, 'write_bytes', fail_assessment_panel)
        with pytest.raises(OSError, match='assessment write failed'):
            seal_tsc(fixture_protocol, tmp_path, bundle)
    assert not bundle.exists()
    assert list(bundle.parent.iterdir()) == []
    receipt = seal_tsc(fixture_protocol, tmp_path, bundle)
    assert parse_protocol_json((bundle / 'seal.json').read_text(encoding='utf-8')) == receipt
