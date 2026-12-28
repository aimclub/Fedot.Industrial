"""Synthetic-only tests of the split between search, policy fitting and assessment."""

import numpy as np
import pytest

from benchmark.industrial.experiments.paper_series import hourly_gate as gate
from benchmark.industrial.experiments.paper_series import hourly_history as history
from benchmark.industrial.experiments.paper_series.forecast import Branch
from benchmark.industrial.experiments.paper_series.hourly_selection import fit_ensemble
from benchmark.industrial.protocols.paper_m4_hourly import ARM_IDS, RANK_RULES, gate_inputs


def pool(plan, path):
    return history.History(plan, {}, 'uid', {'uid': ['s']}, {'s': Branch('seasonal')}, None, path)


def test_separated_folds_and_future_invariance(tmp_path):
    _, calendar, plan, _ = gate_inputs('H12', 'a' * 64)
    x = np.arange(700.)
    early = pool(plan, tmp_path)
    origins = calendar.selection
    a = history.predict_stage(None, gate._through(x, origins), early, origins, ['s'], 'a')
    x[origins[0]:] = -1.e6
    b = history.predict_stage(None, gate._through(x, origins), early, origins, ['s'], 'b')
    np.testing.assert_array_equal(a['s'][0], b['s'][0])
    assert not np.array_equal(a['s'][1], b['s'][1])
    with pytest.raises(ValueError):
        history.predict_stage(None, x, early, origins, ['s'], 'long')
    with pytest.raises(ValueError):
        history.predict_stage(None, gate._through(x, origins), early, origins, ['s', 's'], 'dup')


def test_lock_round_trip_and_tamper(tmp_path):
    _, calendar, a, b = gate_inputs('H2', 'b' * 64)
    early, late = pool(a, tmp_path), pool(b, tmp_path)
    path = tmp_path / 'lock.json'
    y = np.arange(96.).reshape(2, 48)
    fit = fit_ensemble({'s': y}, y)
    pin = gate.freeze(path, calendar, early, late, dict.fromkeys(RANK_RULES, 'uid'), {'uid': fit})
    arms = gate.thaw(path, pin, early, late)
    assert set(arms) == set(ARM_IDS)
    with pytest.raises(ValueError):
        gate.thaw(path, pin, late, early)
    row = gate.read_record(path)
    row['decisions']['arms']['LATE']['graph'] = 'tampered'
    gate.write_record(path, row)
    with pytest.raises(ValueError, match='changed'):
        gate.thaw(path, pin, early, late)


def test_blind_assessment_has_no_access_to_v2_and_controls_only_see_prefix(tmp_path, monkeypatch):
    _, calendar, p, q = gate_inputs('H2', 'b' * 64)
    early, late = pool(p, tmp_path), pool(q, tmp_path)
    t = calendar.validation[0]
    x = np.arange(700.)
    seen = []

    def spy(prefix, _):
        assert prefix.base is None
        seen.append(len(prefix))
        return {'predictions': {'naive': [prefix[-1]] * 48}}

    monkeypatch.setattr(gate, 'controls', spy)
    arms = {name: dict(graph='uid', weights={'s': 1.}, failure=None) for name in ARM_IDS}
    with pytest.raises(ValueError):
        gate.validate_window(None, x, t, early, late, arms, None, 'v1')
    y = gate.validate_window(None, x[:t + 48].copy(), t, early, late, arms, None, 'v1')
    assert seen == [t] and len(y['arms']) == 37
    assert 'scores' not in y
    assert max(y['arms']['LATE']) == t - 1


def test_invalid_gate_id_cannot_start_a_worker_or_read_an_asset(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, 'runtime_revision', lambda: 'a' * 64)
    monkeypatch.setattr(gate, 'load_train', lambda *_: pytest.fail('must refuse before loading'))
    with pytest.raises(ValueError, match='admission'):
        gate.run(tmp_path, 'H408', tmp_path / 'bad', None)
    assert not (tmp_path / 'bad').exists()
