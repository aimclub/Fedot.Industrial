"""An interrupted score is not permission to read the evaluation data twice."""
import pytest

from benchmark.industrial.experiments.paper_series.locks import freeze, locked, reserve


@pytest.mark.parametrize('changed', [False, True])
def test_reservation_survives_missing_score_and_changed_token(tmp_path, changed):
    token = freeze(tmp_path, 'run', 'tsc', 'Crop', {'winner': 'g'})
    assert locked(tmp_path, token, 'run', 'tsc', 'Crop') == {'winner': 'g'}
    reserve(tmp_path, token)
    original = (tmp_path / 'score-start.json').read_bytes()
    with pytest.raises(FileExistsError):
        reserve(tmp_path, 'other' if changed else token)
    assert (tmp_path / 'score-start.json').read_bytes() == original
    assert not (tmp_path / 'score.json').exists()
