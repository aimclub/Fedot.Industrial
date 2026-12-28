"""Build the sealed M4 timing cohort and select one recipe map per TRAIN series."""

import csv
from dataclasses import asdict
from hashlib import sha1, sha256

import numpy as np

from benchmark.industrial.evaluation.forecasting_protocols import M4_GROUPS
from benchmark.industrial.experiments import paper_forecast_recipe_run as runner
from benchmark.industrial.experiments.supervised_pilot.execution import read_record, write_record
from benchmark.industrial.protocols.assets import LocalAsset
from benchmark.industrial.protocols.paper import identity
from benchmark.industrial.protocols.paper_forecast_recipes import ARCHITECTURES, CONTROL, Plan, Recipe, Trial, choose
from benchmark.industrial.protocols.paper_m4 import GROUPS, PANEL_SHA256, REVISION, check_metadata, frozen_panel
from benchmark.industrial.protocols.paper_m4_access import TRAIN_VERSION


CONTEXT = 24
EXTERNAL = 'Y15064'


def origins(length, horizon):
    # One early window for selecting epochs, two for LR/batch and one for assessment.
    if length < max(48, CONTEXT + horizon) + 4 * horizon:
        return None
    return (length - 3 * horizon, length - 2 * horizon), (length - horizon,)


def select(group, ids, lengths):
    horizon, _ = M4_GROUPS[group]
    match = next((name for name in ids if origins(lengths[name], horizon)), None)
    if match is None and group == 'Yearly' and origins(lengths[EXTERNAL], horizon):
        return EXTERNAL
    if match is None:
        raise ValueError(f'No eligible TRAIN series: {group}')
    return match


def _prefixes(source, group, ids):
    path = source / f'{group}-train.csv'
    entry = GROUPS[group]
    if path.stat().st_size != entry.train_size or sha1(
            f'blob {entry.train_size}\0'.encode() + path.read_bytes()).hexdigest() != entry.train_git_blob:
        raise ValueError(f'M4 TRAIN release mismatch: {group}')
    wanted = set(ids)
    if group == 'Yearly':
        wanted.add(EXTERNAL)
    with path.open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.reader(handle):
            if not row or row[0] not in wanted:
                continue
            name = row[0]
            wanted.remove(name)
            while row[-1] == '':
                row.pop()
            values = np.asarray(row[1:], dtype=float)
            if not values.size or not np.isfinite(values).all():
                raise ValueError(f'Invalid TRAIN sequence: {name}')
            yield name, values
    if wanted:
        raise ValueError(f'Missing M4 inputs: {sorted(wanted)}')


def prepare(source, output):
    check_metadata((source / 'M4-info.csv').read_bytes())
    output.mkdir()
    entries, plans = {}, {}
    stamp = runner._runtime()
    for group, ids in frozen_panel().items():
        lengths, assets = {}, {}
        for name, array in _prefixes(source, group, ids):
            path = output / name / 'forecast-train.npy'
            path.parent.mkdir()
            np.save(path, array, allow_pickle=False)
            lengths[name] = len(array)
            assets[name] = sha256(path.read_bytes()).hexdigest()
            if name in ids:
                entries[name] = dict(length=len(array), sha256=assets[name],
                                     train_git_blob=GROUPS[group].train_git_blob)
        horizon, season = M4_GROUPS[group]
        name = select(group, ids, lengths)
        screening, assessment = origins(lengths[name], horizon)
        plan = Plan(name, assets[name], stamp, lengths[name], horizon, season, CONTEXT, 42,
                    'cuda:0', screening, assessment, 900)
        plans[name] = dict(group=group, external=name not in ids, plan=asdict(plan), pin=plan.key,
                           eligible=sum(origins(lengths[key], horizon) is not None for key in ids))
    seal = dict(version=TRAIN_VERSION, revision=REVISION, panel_sha256=PANEL_SHA256, role='train', prefixes=entries)
    write_record(output / 'seal.json', seal)
    index = dict(seal=identity(seal), tasks=plans)
    write_record(output / 'cohort.json', index)
    return identity(index)


def task(root, cohort_pin, name):
    cohort = read_record(root / 'cohort.json')
    if identity(cohort) != cohort_pin:
        raise ValueError('Different M4 cohort')
    entry = cohort['tasks'][name]
    fields = entry['plan']
    plan = Plan(**{**fields, 'screening': tuple(fields['screening']), 'assessment': tuple(fields['assessment'])})
    if plan.task != name or plan.key != entry['pin'] or plan.runtime_sha256 != runner._runtime():
        raise ValueError('Different M4 plan or runtime')
    return plan


def validate_fit(row):
    trace = row.get('training', {})
    if (row['status'] != 'scored' or trace.get('device') != 'cuda:0' or trace['full_end'] != row['origin']
            or trace['selection_optimizer_steps'] <= 0 or trace['refit_optimizer_steps'] <= 0):
        raise ValueError(f"Unverified CUDA training: {row.get('reason', row['status'])}")


def verify_screen(plan, report):
    if report['plan_sha256'] != plan.key or len(report['screening']) != 36 or not report['complete']:
        raise ValueError('Missing M4 recipe or evaluation')
    for row in report['screening'] + report['screened'] + report['fixed']:
        validate_fit(row)
    if report['role'] != 'train_only' or report['task'] != plan.task:
        raise ValueError('Different M4 task or data role')
    trials = [Trial(r['family'], Recipe(**r['recipe']), r['origin'], r['seconds'], r['rmse'])
              for r in report['screening']]
    frozen, missing = choose(plan, trials)
    if missing or frozen.config(plan) != report['recipe']:
        raise ValueError('M4 selection differs from the complete grid')
    for mode in ('fixed', 'screened'):
        selected = dict(frozen.choices)
        expected = [(family, origin, CONTROL if mode == 'fixed' else selected[family])
                    for origin in plan.assessment for family in ARCHITECTURES]
        if [(r['family'], r['origin'], Recipe(**r['recipe'])) for r in report[mode]] != expected:
            raise ValueError(f'Unexpected {mode} assessment recipe or origin')
    return identity(report)


def screen(root, pin, name, output):
    plan = task(root, pin, name)
    asset = LocalAsset(f'{name}/forecast-train.npy', plan.train_sha256)
    report = runner.run_on_train(root, asset, plan, plan.key)
    write_record(output, report)
    return verify_screen(plan, report)


def assessment(root, cohort_pin, name, report_path, report_pin):
    """Time fresh fits with the very same recipe in every mode; no second screening."""
    plan = task(root, cohort_pin, name)
    report = read_record(report_path)
    if verify_screen(plan, report) != report_pin:
        raise ValueError('Unverified frozen M4 recipe')
    path = root / name / 'forecast-train.npy'
    if sha256(path.read_bytes()).hexdigest() != plan.train_sha256:
        raise ValueError('M4 training data changed')
    values = np.load(path, allow_pickle=False)
    result = []
    for family in ARCHITECTURES:
        cfg = report['recipe'][family]
        recipe = Recipe(round(cfg['learning_rate'] * 1_000_000), cfg['batch_size'])
        origin, = plan.assessment
        row = dict(family=family, origin=origin, **runner._job(values, plan, family, recipe, origin))
        validate_fit(row)
        result.append(row)
    return result
