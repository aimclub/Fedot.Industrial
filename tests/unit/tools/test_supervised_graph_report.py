from copy import deepcopy
import json
import os

import pytest

from fedot_ind.tools.supervised_graph_report import PORTABLE_REPORT, main, write_graph_report


def _payload():
    candidate = {
        'graph': {'branches': [{'operations': ['recurrence_rqa', 'logreg'], 'parameter': 0}], 'fusion': 'mean'},
        'loss': 0.125,
        'seconds': 1.0,
        'status': 'succeeded',
    }
    generation = {'new': ['graph-a'], 'active': ['graph-a'], 'carried': [], 'archive': [], 'advances': None}
    run = {'winner': 'graph-a', 'generations': [generation], 'candidates': {'graph-a': candidate}}
    modes = ('control', 'expanded', 'tree', 'shared', 'bypass')
    return {
        'version': PORTABLE_REPORT,
        'datasets': {'Example': {
            'regression': False,
            'runs': {mode: {'42': deepcopy(run)} for mode in modes},
            'finalists': [{'mode': mode, 'seed': 42, 'id': 'graph-a', 'metric': 'accuracy', 'score': .8}
                          for mode in modes[:2]],
        }},
        'freeze': 'example',
        'revisions': {'revision': '</script><img src=x>'},
        'images': {},
    }


def test_portable_report_cli_embeds_payload_without_creating_markup(tmp_path):
    payload = _payload()
    source = tmp_path / 'evolution.json'
    source.write_text(json.dumps(payload), encoding='utf-8')
    output = tmp_path / 'reports' / 'evolution.html'

    main(['--payload', str(source), '--output', str(output)])

    html = output.read_text(encoding='utf-8')
    embedded = html.split('<script type="application/json" id="evidence">', 1)[1].split('</script>', 1)[0]
    assert json.loads(embedded) == payload
    assert '<' not in embedded
    assert '/* PAYLOAD */' not in html


@pytest.mark.parametrize(
    ('change', 'message'),
    [
        ({'version': 'unknown'}, 'Expected a portable'),
        ({'images': []}, 'Expected a portable'),
        ({'datasets': {}}, 'has no datasets'),
        ({'revisions': {'invalid_metric': float('nan')}}, 'Out of range float'),
    ],
)
def test_invalid_payload_does_not_create_report(tmp_path, change, message):
    output = tmp_path / 'reports' / 'evolution.html'

    with pytest.raises(ValueError, match=message):
        write_graph_report(dict(_payload(), **change), output)

    assert not output.parent.exists()


@pytest.mark.parametrize('alias', ('same-path', 'hard-link'))
def test_cli_refuses_to_overwrite_the_exported_payload(tmp_path, alias):
    source = tmp_path / 'evolution.json'
    original = json.dumps(_payload()).encode('utf-8')
    source.write_bytes(original)
    if alias == 'same-path':
        output = source
    else:
        output = tmp_path / 'evolution.html'
        os.link(source, output)

    with pytest.raises(SystemExit) as exc:
        main(['--payload', str(source), '--output', str(output)])

    assert exc.value.code == 2
    assert source.read_bytes() == output.read_bytes() == original


@pytest.mark.parametrize(('invalid', 'message'), [
    ('empty-runs', 'Example.*runs'),
    ('missing-mode', 'Example.*expanded'),
    ('unknown-mode', 'Example.*unsupported search mode'),
    ('empty-history', 'Example.*generations'),
    ('unknown-candidate', 'Example.*unknown'),
    ('no-finalists', 'Example.*finalists'),
    ('unrecorded-finalist', 'Example.*finalist'),
])
def test_unrenderable_payload_is_rejected_without_overwriting_report(tmp_path, invalid, message):
    payload = _payload()
    dataset = payload['datasets']['Example']
    if invalid == 'empty-runs':
        dataset['runs'].clear()
    elif invalid == 'missing-mode':
        del dataset['runs']['expanded']
    elif invalid == 'unknown-mode':
        dataset['runs']['unknown'] = {}
    elif invalid == 'empty-history':
        dataset['runs']['expanded']['42']['generations'] = []
    elif invalid == 'unknown-candidate':
        dataset['runs']['expanded']['42']['generations'][0]['new'] = ['unknown']
    elif invalid == 'no-finalists':
        dataset['finalists'].clear()
    else:
        dataset['finalists'][0]['id'] = 'unknown'
    output = tmp_path / 'evolution.html'
    output.write_text('existing report', encoding='utf-8')

    with pytest.raises(ValueError, match=message):
        write_graph_report(payload, output)

    assert output.read_text(encoding='utf-8') == 'existing report'


def test_cli_explains_incomplete_report_without_creating_output(tmp_path, capsys):
    source = tmp_path / 'evolution.json'
    payload = _payload()
    payload['datasets']['Example']['runs'].clear()
    source.write_text(json.dumps(payload), encoding='utf-8')
    output = tmp_path / 'evolution.html'

    with pytest.raises(SystemExit) as exc:
        main(['--payload', str(source), '--output', str(output)])

    assert exc.value.code == 2
    assert 'Example: expected non-empty runs' in capsys.readouterr().err
    assert not output.exists()
