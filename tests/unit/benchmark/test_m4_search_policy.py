import pytest

from benchmark.industrial.protocols.paper import identity
from benchmark.industrial.protocols.paper_m4 import GROUPS, PANEL_SHA256, REVISION, frozen_panel
from benchmark.industrial.protocols.paper_m4_access import TRAIN_VERSION
from benchmark.industrial.protocols.paper_m4_series import (
    FULL, SHORT, check_decision, check_search_graph, local_coverage, series_plan,
)
from benchmark.industrial.protocols.schema import ProtocolError


def test_panel_must_keep_exact_membership_and_both_denominators():
    prefixes = {key: dict(length=350, sha256=identity(key), train_git_blob=GROUPS[name].train_git_blob)
                for name, ids in frozen_panel().items() for key in ids}
    seal = dict(version=TRAIN_VERSION, revision=REVISION, panel_sha256=PANEL_SHA256, role='train', prefixes=prefixes)
    for key in list(prefixes)[:198]:
        prefixes[key]['length'] = 35 if key.startswith(('Y', 'Q')) else 108 if key.startswith('H') else 42
    rows = series_plan(seal, identity(seal))
    assert set(rows) == set(prefixes)
    assert sum(row['method'] == SHORT for row in rows.values()) == 198
    prefixes[next(iter(prefixes))]['length'] = 350
    with pytest.raises(ProtocolError):
        series_plan(seal, identity(seal))
    prefixes.pop(next(iter(prefixes)))
    with pytest.raises(ProtocolError):
        series_plan(seal, identity(seal))


@pytest.mark.parametrize('name,params', [
    ('HAVOK', {}), ('havok_forecaster', {}), ('hybrid_ensemble_forecaster', {}),
    ('ensemble', {'complex_branch': 'havok'}),
])
def test_no_hidden_havok_in_a_graph(name, params):
    bad = dict(name=name, params=params, parents=[])
    with pytest.raises(ProtocolError, match='HAVOK'):
        check_search_graph(dict(name='forecast_mean', parents=[bad], params={}))


def test_short_method_cannot_cover_a_failed_search():
    graph = dict(name='ridge', params={}, parents=[])
    assert check_decision('Y1', 72, FULL, graph).method == FULL
    assert check_decision('Y1', 71, SHORT, None).method == SHORT
    for length, method, value in [(72, SHORT, None), (71, SHORT, graph), (72, FULL, None)]:
        with pytest.raises(ProtocolError):
            check_decision('Y1', length, method, value)


def test_historical_control_on_short_prefixes():
    assert local_coverage('Y1', 15).ridge_window == 9
    assert local_coverage('Y1', 15).hybrid_exclusion.endswith('_final')
    assert local_coverage('Y1', 18).hybrid_exclusion is None
    assert local_coverage('Y1', 19).hybrid_exclusion.endswith('_calibration')
    assert local_coverage('Y1', 22).hybrid_exclusion is None
