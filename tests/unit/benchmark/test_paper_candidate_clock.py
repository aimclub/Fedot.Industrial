"""Queue exemptions are opt-in. The total batch deadline remains independent."""
import pytest

from fedot_ind.core.optimizer.evaluation.dask_config import DaskEvaluationPlan


@pytest.mark.parametrize('value', [1, 0, 'false', 'true', None])
def test_truthy_and_falsey_values_are_not_explicit_queue_approval(value):
    with pytest.raises(ValueError, match='exclude_accelerator_queue'):
        DaskEvaluationPlan((), exclude_accelerator_queue=value)


def test_paper_clock_is_never_an_implicit_global_override():
    assert DaskEvaluationPlan(()).exclude_accelerator_queue is False
    plan = DaskEvaluationPlan((), candidate_timeout_seconds=7, total_timeout_seconds=8,
                              exclude_accelerator_queue=True)
    assert (plan.candidate_timeout_seconds, plan.total_timeout_seconds) == (7, 8)
