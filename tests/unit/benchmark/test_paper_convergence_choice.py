"""A three-fold mean, not the best single fold, determines both locked recipes."""
from dataclasses import asdict

from benchmark.industrial.experiments.paper_series import tser_convergence as experiment


def test_equal_means_with_different_spreads_use_the_predeclared_tie_break():
    family = 'tser_resnet'
    trials = [trial for grid in experiment.GRIDS for trial in experiment.cases(family, grid)]
    # Reverse worker completion order. Constant errors have a lower spread but no better mean.
    rows = {}
    for trial in reversed(trials):
        errors = (0., 3., 6.) if trial.learning_rate == .001 else (3.,) * 3
        error = errors[experiment.FOLDS.index(trial.split)]
        rows[trial.key] = dict(trial=asdict(trial), rmse=error)
    result = experiment.select(family, rows)
    for name, size in [('small', 8), ('large', 64)]:
        row = result[name]
        assert (row['mean_rmse'], row['learning_rate'], row['batch_size']) == (3., .001, size)
        assert row['sd_rmse'] > 0
