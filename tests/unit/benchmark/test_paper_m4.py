from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from benchmark.industrial.protocols.paper import identity
from benchmark.industrial.protocols import paper_m4, paper_m4_score as metrics
from benchmark.industrial.protocols.schema import ProtocolError


def test_frozen_panel_covers_six_frequencies_without_test():
    catalog = paper_m4.catalog()
    assert catalog['archive_series'] == len(set(paper_m4.official_series_ids())) == 100_000
    assert not catalog['test_contents_verified']
    assert catalog['groups']['Hourly']['horizon'] == 48
    assert catalog['groups']['Hourly']['mase_lag'] == 24
    assert catalog['groups']['Weekly']['mase_lag'] == 1
    assert catalog['groups']['Yearly']['train']['path'] == 'Dataset/Train/Yearly-train.csv'
    panel = catalog['panel']
    assert [ids[0] for ids in panel.values()] == ['Y544', 'Q10498', 'M36763', 'W218', 'D3676', 'H69']
    assert all(len(ids) == len(set(ids)) == 100 for ids in panel.values())
    assert len({name for ids in panel.values() for name in ids}) == 600
    assert identity(panel) == 'df7980fa638cc2bf115751460d45e4de55b3087276963edb6c8c62cb065392ff'


@pytest.mark.parametrize('bad_id', ['H0', 'H0414', 'H415', 'M48001', 'Tourism1', 42])
def test_rejects_noncanonical_or_out_of_range_ids(bad_id):
    with pytest.raises(ProtocolError, match='not an official M4 series ID'):
        paper_m4.series_group(bad_id)


@pytest.fixture
def mini_metadata(monkeypatch):
    monkeypatch.setitem(paper_m4.GROUPS, 'Yearly', replace(paper_m4.GROUPS['Yearly'], count=2))
    for name in ('Quarterly', 'Monthly', 'Weekly', 'Daily', 'Hourly'):
        monkeypatch.setitem(paper_m4.GROUPS, name, replace(paper_m4.GROUPS[name], count=0))
    return (b'M4id,category,Frequency,Horizon,SP,StartingDate\r\n'
            b'Y1,Other,1,6,Yearly,01-01-79 12:00\r\nY2,Other,1,6,Yearly,01-01-79 12:00\r\n')


def test_metadata_checks_pin_and_exact_frequency_without_observations(mini_metadata, monkeypatch):
    monkeypatch.setattr(paper_m4, 'METADATA_SHA256', sha256(mini_metadata).hexdigest())
    assert paper_m4.check_metadata(mini_metadata)['series_count'] == 2
    changed = mini_metadata.replace(b'Y2,Other,1', b'Y2,Other,2')
    with pytest.raises(ProtocolError, match='pinned organizer metadata'):
        paper_m4.check_metadata(changed)
    monkeypatch.setattr(paper_m4, 'METADATA_SHA256', sha256(changed).hexdigest())
    with pytest.raises(ProtocolError, match='inconsistent M4 metadata'):
        paper_m4.check_metadata(changed)


def test_metadata_rejects_duplicate_and_missing_ids(mini_metadata, monkeypatch):
    duplicate = mini_metadata.replace(b'Y2,', b'Y1,')
    monkeypatch.setattr(paper_m4, 'METADATA_SHA256', sha256(duplicate).hexdigest())
    with pytest.raises(ProtocolError, match='duplicate'):
        paper_m4.check_metadata(duplicate)
    missing = b'\r\n'.join(mini_metadata.split(b'\r\n')[:2])
    monkeypatch.setattr(paper_m4, 'METADATA_SHA256', sha256(missing).hexdigest())
    with pytest.raises(ProtocolError, match='does not cover'):
        paper_m4.check_metadata(missing)


def test_catalog_cli_has_an_offline_manifest_and_a_metadata_only_audit(mini_metadata, monkeypatch, tmp_path, capsys):
    path = tmp_path / 'M4-info.csv'
    path.write_bytes(mini_metadata)
    monkeypatch.setattr(paper_m4, 'METADATA_SHA256', sha256(mini_metadata).hexdigest())
    paper_m4.main(['check-metadata', str(path)])
    checked = json.loads(capsys.readouterr().out)
    assert checked['counts'] == {'Yearly': 2} and not checked['test_contents_verified']
    path.write_bytes(b'wrong input bytes')
    with pytest.raises(SystemExit) as exc:
        paper_m4.main(['check-metadata', str(path)])
    assert exc.value.code == 2
    assert 'pinned organizer metadata' in capsys.readouterr().err


def test_catalog_cli_keeps_the_frozen_id_order(capsys):
    paper_m4.main(['catalog'])
    result = json.loads(capsys.readouterr().out)
    assert result['panel']['Hourly'][0] == 'H69'


@pytest.mark.parametrize('steps,forecast_len,match', [
    (list(range(48, 0, -1)), 48, 'horizon order'),
    (list(range(1, 25)), 24, 'horizon order'),
    (list(range(1, 49)), 47, 'official horizon'),
])
def test_hourly_requires_both_horizon_and_order(steps, forecast_len, match):
    with pytest.raises(ProtocolError, match=match):
        metrics.score_series('H1', [1., 2.], [1.] * 48, [2.] * forecast_len, steps=steps)


def test_hourly_mase_uses_24_step_scale_and_preserves_steps():
    hourly = metrics.score_series('H1', np.arange(49), [3] * 48, [2] * 48, steps=list(range(1, 49)))
    assert hourly.smape == pytest.approx((40.0,) * 48)
    assert hourly.mase == pytest.approx((1 / 24,) * 48)
    short = metrics.score_series('H1', np.arange(24), [3] * 48, [2] * 48, steps=list(range(1, 49)))
    assert short.mase_reason == 'short_history' and all(score is None for score in short.mase)
    assert short.smape == hourly.smape


def test_panel_keeps_coverage_per_step_but_never_returns_owa():
    yearly = metrics.score_series('Y544', [4, 4], [0, 3, 3, 3, 3, 3], [0, 2, 2, 2, 2, 2],
                                  steps=[1, 2, 3, 4, 5, 6])
    assert yearly.mase_reason == 'zero_scale'
    assert yearly.smape[0] is None
    second = metrics.score_series('Y2284', [1, 2], [3] * 6, [2] * 6, steps=[1, 2, 3, 4, 5, 6])
    report = metrics.panel_report([second, yearly])
    assert 'owa' not in report and report['expected'] == 600 and report['submitted'] == 2
    year = report['groups']['Yearly']
    assert year['expected'] == 100 and year['submitted'] == 2 and len(year['missing_series']) == 98
    assert year['metrics']['smape'] == dict(mean=pytest.approx(40), covered=1)
    assert year['mase_unavailable'] == {'zero_scale': 1}
    assert year['by_step'][0]['smape']['covered'] == 1 and year['by_step'][1]['smape']['covered'] == 2
    assert year['metrics']['mase'] == dict(mean=1., covered=1)
    assert report['groups']['Hourly']['metrics']['mase'] == dict(mean=None, covered=0)


def test_panel_rejects_duplicates_other_ids_and_wrong_error_vectors():
    in_panel = metrics.SeriesErrors('Y544', (1,) * 6, (1,) * 6)
    with pytest.raises(ProtocolError, match='unique IDs'):
        metrics.panel_report([in_panel, in_panel])
    with pytest.raises(ProtocolError, match='frozen 600-series panel'):
        metrics.panel_report([replace(in_panel, series_id='Y1')])
    with pytest.raises(ProtocolError, match='official horizon'):
        metrics.panel_report([replace(in_panel, smape=(1,))])


def _export(cases, *, baseline=False):
    result = dict(version=metrics.VERSION, revision=paper_m4.REVISION, score_role='official_test',
                  score_source_sha256='1' * 64, method=metrics.NAIVE2_METHOD if baseline else 'graph',
                  rows=[dict(series_id=series_id, horizon=paper_m4.M4_GROUPS[paper_m4.series_group(series_id)][0],
                             smape=smape, mase=mase) for series_id, smape, mase in cases])
    if baseline:
        result['naive2_archive_blob'] = paper_m4.NAIVE2_ARCHIVE_BLOB
    return result


@pytest.fixture
def synthetic_exports(monkeypatch):
    monkeypatch.setattr(metrics, 'official_series_ids', lambda: iter(('Y1', 'Y2', 'H1')))
    return (_export([('Y1', 12, 3), ('Y2', 8, 4), ('H1', 20, 1)]),
            _export([('H1', 40, 4), ('Y2', 4, 2), ('Y1', 6, 3)], baseline=True))


def test_official_owa_weights_each_series_not_each_frequency(synthetic_exports):
    graph, reference = synthetic_exports
    result = metrics.official_owa(graph, identity(graph), reference, identity(reference))
    assert result['owa'] == pytest.approx((40 / 50 + 8 / 9) / 2)
    assert result['model'] == dict(smape=pytest.approx(40 / 3), mase=pytest.approx(8 / 3))
    assert result['naive2'] == dict(smape=pytest.approx(50 / 3), mase=3.)
    assert result['series_count'] == 3 and result['scope'] == 'full_official_archive'


def test_real_archive_rejects_even_complete_600_series_panel():
    cases = [(series_id, 2., 1.) for ids in paper_m4.frozen_panel().values() for series_id in ids]
    graph, reference = _export(cases), _export(cases, baseline=True)
    with pytest.raises(ProtocolError, match='full M4 archive'):
        metrics.official_owa(graph, identity(graph), reference, identity(reference))


def test_official_gate_can_cover_every_id_on_synthetic_metrics():
    ids = list(paper_m4.official_series_ids())
    model = _export((series_id, 2 if series_id.startswith('Y') else 1, 3) for series_id in ids)
    baseline = _export(((series_id, 1, 2) for series_id in ids), baseline=True)
    result = metrics.official_owa(model, identity(model), baseline, identity(baseline))
    assert result['series_count'] == 100_000
    assert result['owa'] == pytest.approx((1.23 + 1.5) / 2)


@pytest.mark.parametrize('problem,match', [
    ('different_split', 'same verified score source'), ('holdout', 'official score role'),
    ('other_baseline', 'organizers Naive2 archive'), ('unverified_archive', 'organizers Naive2 archive'),
    ('missing_group', 'every series'), ('duplicate', 'duplicate or non-official'),
    ('substituted', 'duplicate or non-official'), ('wrong_horizon', 'wrong official M4 horizon'),
    ('undefined', 'defined, finite'), ('zero_reference', 'aggregate Naive2 error is zero'),
])
def test_official_owa_rejects_invalid_scope_provenance_or_errors(synthetic_exports, problem, match):
    graph, reference = synthetic_exports
    if problem == 'different_split':
        reference['score_source_sha256'] = '2' * 64
    elif problem == 'holdout':
        graph['score_role'] = 'train_holdout'
    elif problem == 'other_baseline':
        reference['method'] = 'local_naive2'
    elif problem == 'unverified_archive':
        del reference['naive2_archive_blob']
    elif problem == 'missing_group':
        graph['rows'].pop()
    elif problem == 'duplicate':
        graph['rows'][1] = graph['rows'][0]
    elif problem == 'substituted':
        graph['rows'][1]['series_id'] = 'Y3'
    elif problem == 'wrong_horizon':
        graph['rows'][2]['horizon'] = 24
    elif problem == 'undefined':
        graph['rows'][1]['mase'] = None
    elif problem == 'zero_reference':
        for row in reference['rows']:
            row['mase'] = 0
    with pytest.raises(ProtocolError, match=match):
        metrics.official_owa(graph, identity(graph), reference, identity(reference))


def test_owa_cli_reads_only_pinned_metric_exports(synthetic_exports, tmp_path, capsys):
    graph, reference = synthetic_exports
    argv = []
    for label, scores in [('model', graph), ('naive2', reference)]:
        path = tmp_path / f'{label}.json'
        path.write_text(json.dumps(scores), encoding='utf-8')
        argv.extend([f'--{label}', str(path), f'--{label}-sha256', identity(scores)])
    metrics.main(argv)
    assert json.loads(capsys.readouterr().out)['owa'] == pytest.approx((40 / 50 + 8 / 9) / 2)
    with pytest.raises(SystemExit) as exc:
        metrics.main([*argv[:-1], '0' * 64])
    assert exc.value.code == 2
    assert 'trusted digest' in capsys.readouterr().err
