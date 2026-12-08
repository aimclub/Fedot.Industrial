import json

import pytest

from fedot_ind.tools.supervised_graph_report import PORTABLE_REPORT, main, write_graph_report


def _payload():
    return {
        'version': PORTABLE_REPORT,
        'datasets': {'Example': {'regression': False, 'runs': {}, 'finalists': []}},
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
