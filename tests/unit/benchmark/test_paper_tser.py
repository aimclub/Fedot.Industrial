from dataclasses import replace
from hashlib import md5, sha256
import json
from pathlib import Path

import numpy as np
import pytest

from benchmark.industrial.protocols.assets import AssetCorrupt, AssetIncompatible
from benchmark.industrial.protocols.paper import identity
from benchmark.industrial.protocols.paper_tser import (
    TRAIN_RECEIPT_VERSION, catalog, check_members, load_train, main,
)
from benchmark.industrial.protocols.paper_tser_catalog import (
    ARCHIVE_MD5, ARCHIVE_RECORD, CORRECTIONS, PublishedMember, official_pair,
)
from benchmark.industrial.protocols.schema import ProtocolError


def _ts(rows, *, dimensions=1, length=3):
    flags = 'true' if dimensions == 1 else 'false'
    metadata = ('@problemName Synthetic\n@timestamps false\n@missing false\n'
                f'@univariate {flags}\n@dimension {dimensions}\n@seriesLength {length}\n'
                '@equalLength true\n@targetlabel true\n@data\n')
    return (metadata + '\n'.join(rows) + '\n').encode()


def _receipt(name, data):
    train, test = official_pair(name)
    return dict(version=TRAIN_RECEIPT_VERSION, dataset=name, archive_record=ARCHIVE_RECORD, archive_md5=ARCHIVE_MD5,
                train_member=train, test_member=test, train_sha256=sha256(data).hexdigest(),
                source='synthetic pinned archive manifest')


def _write_train(root, name, data):
    receipt = _receipt(name, data)
    path = root / receipt['train_member']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return receipt


def _inventory():
    return [case[key] for case in catalog()['cases'] for key in ('train_member', 'test_member')]


def test_catalog_keeps_exact_release_roles_and_corrections():
    manifest = catalog()
    assert manifest['archive'] == dict(record='24195386', filename='TSER Archive Datasets 2024.zip',
                                       size=900293686, md5='6e779f855c0b7d736c6cf58a7a4b5b33')
    cases = {case['dataset']: case for case in manifest['cases']}
    assert len(cases) == manifest['dataset_count'] == 63
    assert 'Tecator' not in cases and 'PPGDalia' not in cases
    assert cases['PPGDalia_eq']['test_member'] == 'PPGDalia_eq/PPGDalia_eq_TEST.ts'
    benzene = cases['BenzeneConcentration_nmv']['correction']
    assert benzene['record'] == '21871727' and benzene['dimensions'] == 7
    assert benzene['test']['md5'] == 'cbb32547c19094d71860082d619b7891'
    tetuan = cases['TetuanEnergyConsumption']['correction']
    assert tetuan['record'] == '18734328' and tetuan['train']['size'] == 1064386
    assert tetuan['test']['size'] == 460729
    inventory = list(reversed(_inventory()))
    assert check_members(inventory) == dict(version=manifest['version'], manifest_sha256=identity(manifest),
                                            dataset_count=63, file_count=126,
                                            status='member_names_verified', test_contents_verified=False)


@pytest.mark.parametrize('bad_name', [
    'Tecator/Tecator_TRAIN.ts', 'PPGDalia/PPGDalia_TEST.ts',
    'AppliancesEnergy/AppliancesEnergy_test.ts', '../AppliancesEnergy/AppliancesEnergy_TEST.ts',
])
def test_inventory_rejects_replaced_member_even_with_the_same_count(bad_name):
    inventory = _inventory()
    inventory[inventory.index('AppliancesEnergy/AppliancesEnergy_TEST.ts')] = bad_name
    with pytest.raises(ProtocolError, match='Unexpected TSER v2 inventory'):
        check_members(inventory)


def test_inventory_rejects_duplicate_and_missing_member():
    inventory = _inventory()
    inventory[-1] = inventory[0]
    with pytest.raises(ProtocolError, match='duplicates='):
        check_members(inventory)
    with pytest.raises(ProtocolError, match=r'missing=\[.+ZincConcentration'):
        check_members(_inventory()[:-1])


@pytest.mark.parametrize('name,dimensions,length', [
    ('AppliancesEnergy', 1, 3), ('FloodModeling2', 1, 2520), ('BoronConcentration', 4, 57),
])
def test_train_admission_preserves_order_shape_and_targets_without_test(name, dimensions, length, tmp_path, monkeypatch):
    rows = [':'.join([','.join([value] * length)] * dimensions + [target])
            for value, target in [('3', '2.5'), ('-1', '0')]]
    receipt = _write_train(tmp_path, name, _ts(rows, dimensions=dimensions, length=length))

    original = Path.open

    def open_only_train(path, *args, **kwargs):
        assert path == tmp_path / receipt['train_member']
        return original(path, *args, **kwargs)

    from benchmark.industrial.experiments.supervised_pilot import data  # load dependencies before guarding file I/O
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'open', open_only_train)
        panel = load_train(tmp_path, name, receipt, identity(receipt))
    assert panel.dataset == name
    assert panel.features.shape == (2, dimensions, length)
    np.testing.assert_array_equal(panel.rows, [0, 1])
    np.testing.assert_array_equal(panel.features[:, 0, 0], [3, -1])
    np.testing.assert_array_equal(panel.target, [2.5, 0])
    assert panel.__class__ is data.Panel
    assert not (tmp_path / receipt['test_member']).exists()


@pytest.mark.parametrize('change,match', [
    ({'train_member': 'AppliancesEnergy/AppliancesEnergy_TEST.ts',
      'test_member': 'AppliancesEnergy/AppliancesEnergy_TRAIN.ts'}, 'TRAIN/TEST roles'),
    ({'test_member': 'BoronConcentration/BoronConcentration_TEST.ts'}, 'TRAIN/TEST roles'),
    ({'archive_record': 'wrong'}, 'pinned TSER v2 release'),
    ({'source': ''}, 'provenance'),
])
def test_incompatible_receipts_fail_before_snapshot(change, match, tmp_path, monkeypatch):
    from benchmark.industrial.experiments.supervised_pilot import data

    def forbidden(*args):
        pytest.fail('A bad receipt reached the snapshot reader')

    monkeypatch.setattr(data, '_snapshot', forbidden)
    receipt = dict(_receipt('AppliancesEnergy', b''), **change)
    with pytest.raises(ProtocolError, match=match):
        load_train(tmp_path, 'AppliancesEnergy', receipt, identity(receipt))
    with pytest.raises(ProtocolError, match='not in the TSER v2 catalog'):
        load_train(tmp_path, 'Tecator', receipt, identity(receipt))


def test_train_binds_receipt_and_content_separately(tmp_path):
    name = 'AppliancesEnergy'
    receipt = _write_train(tmp_path, name, _ts(['1,2,3:1']))
    with pytest.raises(ProtocolError, match='trusted digest'):
        load_train(tmp_path, name, receipt, '0' * 64)
    (tmp_path / receipt['train_member']).write_bytes(_ts(['1,2,3:2']))
    with pytest.raises(AssetCorrupt, match='SHA-256'):
        load_train(tmp_path, name, receipt, identity(receipt))


def test_train_rejects_redirection_to_test_before_opening_synthetic_files(tmp_path, monkeypatch):
    name = 'AppliancesEnergy'
    receipt = _receipt(name, _ts(['1,2,3:1']))
    train = tmp_path / receipt['train_member']
    test = tmp_path / receipt['test_member']
    train.parent.mkdir()
    # Model the filesystem's symlink resolution without requiring Windows link privileges.
    original = Path.resolve
    monkeypatch.setattr(Path, 'resolve', lambda self: test if self == train else original(self))
    with pytest.raises(AssetIncompatible, match='redirected'):
        load_train(tmp_path, name, receipt, identity(receipt))


@pytest.mark.parametrize('old,new,match', [
    (b'@dimension 1', b'@dimensions 2', 'invalid TSER TRAIN schema'),
    (b'@dimension 1', b'@dimension 1\n@dimensions 2', 'repeated .ts header'),
    (b'@dimension 1', b'@dimension 0', 'positive value'),
    (b'@seriesLength 3', b'@seriesLength 2', 'shape disagrees'),
    (b'@univariate true', b'@univariate false', 'shape disagrees'),
    (b'@timestamps false', b'@timestamps true', 'untimestamped'),
    (b'@missing false', b'@missing true', 'adaptation policy'),
    (b'@missing false', b'@missing maybe', 'explicit boolean'),
    (b'@equalLength true', b'@equalLength false', 'adaptation policy'),
    (b'@targetlabel true', b'@classlabel true A B', 'explicit boolean'),
    (b'@targetlabel true', b'@classlabel true', 'scalar regression'),
    (b'@targetlabel true', b'@targetlabelIgnored true', 'Ambiguous'),
    (b'@targetlabel true', b'@', 'Empty .ts header'),
    (b'@data', b'@data trailing', 'Malformed'),
    (b'@data\n', b'', 'explicit @data'),
    (b'2,3:2.5', b'2,3:wrong', 'non-numeric'),
    (b'2,3:2.5', b'2,3:nan', 'one finite target'),
    (b'2,3:2.5', b'2,?:2.5', 'one finite target'),
    (b'2,3:2.5', b'2:2.5\n1,2,3:1', 'rectangular panel'),
])
def test_train_rejects_invalid_header_or_values(tmp_path, old, new, match):
    name = 'AppliancesEnergy'
    content = _ts(['1,2,3:2.5']).replace(old, new)
    receipt = _write_train(tmp_path, name, content)
    with pytest.raises(ProtocolError, match=match):
        load_train(tmp_path, name, receipt, identity(receipt))


@pytest.mark.parametrize('name,dimensions,length', [
    ('BenzeneConcentration_nmv', 7, 240), ('TetuanEnergyConsumption', 3, 5),
])
def test_corrected_train_requires_published_binding_and_schema(tmp_path, monkeypatch, name, dimensions, length):
    def content(channels):
        row = ':'.join([','.join(['1'] * length)] * channels + ['1.5'])
        return _ts([row], dimensions=channels, length=length)

    def pin_synthetic(data):
        correction = CORRECTIONS[name]
        member = PublishedMember(len(data), md5(data, usedforsecurity=False).hexdigest())
        monkeypatch.setitem(CORRECTIONS, name, replace(correction, train=member))

    corrected = content(dimensions)
    receipt = _write_train(tmp_path, name, corrected)
    with pytest.raises(ProtocolError, match='TRAIN bytes do not match'):
        load_train(tmp_path, name, receipt, identity(receipt))
    pin_synthetic(corrected)
    assert load_train(tmp_path, name, receipt, identity(receipt)).features.shape == (1, dimensions, length)

    wrong = (content(dimensions + 1) if name.startswith('Benzene')
             else corrected.replace(b'@equalLength true', b'@equalLength false'))
    pin_synthetic(wrong)
    receipt = _write_train(tmp_path, name, wrong)
    with pytest.raises(ProtocolError, match='TRAIN header does not match'):
        load_train(tmp_path, name, receipt, identity(receipt))


def test_cli_checks_member_list_without_opening_archive(tmp_path, capsys):
    inventory = tmp_path / 'members.json'
    inventory.write_text(json.dumps(_inventory()), encoding='utf-8')
    main(['check-members', str(inventory)])
    result = json.loads(capsys.readouterr().out)
    assert result['file_count'] == 126
    assert result['test_contents_verified'] is False
    inventory.write_text('[]', encoding='utf-8')
    with pytest.raises(SystemExit) as exc:
        main(['check-members', str(inventory)])
    assert exc.value.code == 2
    assert 'Unexpected TSER v2 inventory' in capsys.readouterr().err
