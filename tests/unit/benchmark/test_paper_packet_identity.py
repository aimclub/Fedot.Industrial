"""Predicate checks must precede any time comparison, even on tied predictions."""
import pytest

from benchmark.industrial.experiments.server_admission.comparison import check_rows


@pytest.mark.parametrize('modified', [
    {'keys': [20, 10]}, {'classes': ['b', 'a']}, {'id': 'wrong'},
    {'values': [[.5, .5]]}, {'metrics': {'accuracy': float('nan')}},
])
def test_constant_probability_vectors_still_require_the_same_rows_and_class_order(modified):
    expected = [dict(id=str(i), keys=[10, 20], classes=['a', 'b'], values=[[.5, .5], [.5, .5]],
                     metrics={'accuracy': .5}) for i in range(3)]
    changed = [*expected[:-1], {**expected[-1], **modified}]
    with pytest.raises(ValueError):
        check_rows(expected, changed)
