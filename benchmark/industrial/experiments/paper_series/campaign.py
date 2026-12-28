"""Static paper queues. Preparation cannot enter the official evaluation path."""
from dataclasses import asdict
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys

from .locks import freeze, locked, read, reserve, save
from .worker_cache import isolate_child

if __name__ == '__mp_main__':
    isolate_child()

MODULE = 'benchmark.industrial.experiments.paper_series.campaign'


def checked_plan(config):
    from ..supervised_pilot.search_journal import runtime_revision
    from ..supervised_pilot.tsc_v3_campaign import campaign_plan
    from .budget import series_budget, tser_budget
    from ...protocols.paper_tser_catalog import DATASETS
    from ...protocols.paper_m4_series import series_plan, local_coverage
    from ...protocols.paper_m4 import frozen_panel
    from ...protocols.paper_forecast_recipes import ORDERED_REPLAY, ORDERED_WINDOWS
    from .supervised import WORKER_MEMORY
    from .gpu_profile import TscExecution
    from .tser_scaling import TserExecution

    ucr = read(config['ucr'] + '/seal.json', config['ucr_sha256'])
    pins = read('inputs/tser-v2/train-pins.json', config['tser_sha256'])
    temporal = read('inputs/tser/seal.json', config['temporal_sha256'])
    seal = read(config['panel'] + '/seal.json', config['m4_sha256'])
    ucr_campaign = campaign_plan(ucr)
    rows = series_plan(seal, config['m4_sha256'])
    coverage = [local_coverage(k, r['length']) for k, r in rows.items()]
    if (len(ucr_campaign['jobs']) != 248 or set(pins) != DATASETS or len(pins) != 63
            or sum(r.hybrid_exclusion is not None for r in coverage) != 26
            or sum(r.ridge_window < 12 for r in coverage) != 14):
        raise ValueError('Different coverage or release')
    tsc = TscExecution(**config.get('tsc_execution', {}))
    return dict(version='industrial-paper-three-queues@1', mode='static', runtime=runtime_revision(),
                environment={key: os.environ.get(key) for key in ('NUMPY_MADVISE_HUGEPAGE', 'OMP_NUM_THREADS',
                             'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS', 'NUMEXPR_NUM_THREADS')},
                inputs=config, ucr=ucr, tsc=ucr_campaign, tser=pins, chronology=temporal, m4=rows,
                groups=frozen_panel(), seal=seal, official_test_used=False, seed=42,
                profile=dict(supervised=ORDERED_WINDOWS, forecast=ORDERED_REPLAY,
                             tsc=asdict(tsc.admission()), tsc_execution=asdict(tsc), worker_memory=WORKER_MEMORY,
                             tser_execution=asdict(TserExecution(**config.get('tser_execution', {}))),
                             tser_calibration=asdict(tser_budget(calibration=True)), m4_grid_seconds=None,
                             tser_search=asdict(tser_budget()), m4=asdict(series_budget())))


def prepare(directory, config_path):
    import json
    from ..supervised_pilot.data import read_development
    from ...protocols.assets import LocalAsset
    from ..paper_forecast_recipe_run import load_train_vector
    from .supervised import regression_panel, regression_roles
    from ..supervised_pilot.data import canonical_bytes

    config = json.loads(config_path.read_bytes())
    plan = checked_plan(config)
    directory.mkdir()
    for lane in ('tsc', 'tser', 'm4'):
        (directory / lane).mkdir()
    for row in plan['ucr']['datasets']:
        name = row['dataset']
        panel, meta = read_development(Path(config['ucr']) / name / 'development', row['development'])
        if panel.dataset != name or len(panel.rows) != row['source_rows'] or meta['train_sha256'] != row['train_sha256']:
            raise ValueError('UCR TRAIN seal mismatch: ' + name)
    print('UCR TRAIN 128', flush=True)
    plan['splits'] = {}
    for name, pin in plan['tser'].items():
        panel = regression_panel(Path.cwd(), name, pin)
        fields, val = regression_roles(Path.cwd(), panel, pin, plan['chronology'])
        if set(fields['development']).intersection(val):
            raise ValueError('TSER row overlap')
        plan['splits'][name] = fields['split_sha256']
        print('TSER TRAIN', name, panel.features.shape, flush=True)
    for name, row in plan['m4'].items():
        asset = LocalAsset(f'{name}/forecast-train.npy', row['train_sha256'])
        load_train_vector(Path(config['panel']), asset, row['length'])
    print('M4 TRAIN 600', flush=True)
    pin = save(directory / 'plan.json', plan)
    if sha256(canonical_bytes(plan)).hexdigest() != pin:
        raise ValueError('Non-canonical manifest')
    print('PLAN', pin, flush=True)


def task_command(directory, pin, *args):
    return sys.executable, '-u', '-m', MODULE, str(directory), pin, *args


def regression_order(catalog):
    """Admission fixtures (notably Tecator) must not extend the official release."""
    first = [key for key in ('FloodModeling2', 'BoronConcentration', 'AppliancesEnergy') if key in catalog]
    return first + sorted(set(catalog) - set(first))


def jobs(directory, pin, plan):
    from ..server_admission.dispatch import Job

    def job(lane, name, operation='item'):
        return Job(f'{operation}-{lane}-{name}', task_command(directory, pin, operation, lane, name))

    queues = dict(tsc=[job('tsc', row['dataset']) for row in plan['ucr']['datasets']], tser=[], m4=[])
    queues['tser'] = [job('tser', name) for name in regression_order(plan['tser'])]
    for group in ('Quarterly', 'Yearly', 'Monthly', 'Weekly', 'Daily', 'Hourly'):
        ordered = sorted(plan['groups'][group], key=lambda k: (plan['m4'][k]['window'] is not None, k))
        queues['m4'].extend(job('m4', name) for name in ordered)
        queues['m4'].append(job('m4', group, 'group'))
    return queues


def launch(directory, pin, plan):
    from ..server_admission.dispatch import run_block
    from ..server_admission.monitor_context import monitor_context
    from ..supervised_pilot.search_journal import runtime_revision

    if (plan['mode'] != 'static' or plan['runtime'] != runtime_revision()
            or any(os.environ.get(k) != v for k, v in plan['environment'].items())
            or plan['official_test_used'] is not False):
        raise ValueError('Changed runtime or campaign')
    queues = jobs(directory, pin, plan)
    print('Queues', {key: len(rows) for key, rows in queues.items()}, pin, flush=True)
    with monitor_context():
        run_block(directory / 'dispatch', 'static', queues, isolate_failures=True, continue_on_job_failure=True)


def bind(directory, pin, lane, name, decision):
    output = directory / lane / name
    token = freeze(output, pin, lane, name, decision)
    save(output / 'terminal.json', dict(pin=token, status='incomplete' if decision is None else 'fixed'))
    return token


def tser_search(directory, pin, name, output, plan):
    from .supervised import prepare_tser, freeze_tser
    roles = prepare_tser(Path.cwd(), name, plan['tser'][name], plan['chronology'], output)
    if roles['split'] != plan['splits'][name]:
        raise ValueError('Changed TSER development split')
    role_pin = save(output / 'roles.json', roles)
    for action in ('calibrate', 'search'):
        cmd = task_command(directory, pin, action, 'tser', name, role_pin)
        profile = 'tser_calibration' if action == 'calibrate' else 'tser_search'
        subprocess.run(cmd, check=True, timeout=plan['profile'][profile]['process_seconds'])
    return freeze_tser(name, output, roles)


def tsc_profile(plan):
    from .gpu_profile import TscExecution
    profile = TscExecution(**plan['profile'].get('tsc_execution', {}))
    if asdict(profile.admission()) != plan['profile']['tsc']:
        raise ValueError('TSC reservation differs from campaign')
    return profile


def item(directory, pin, plan, lane, name):
    from ..supervised_pilot.search_journal import runtime_revision
    if runtime_revision() != plan['runtime']:
        raise ValueError('Search runtime differs from frozen plan')
    output = directory / lane / name
    output.mkdir()
    if lane == 'tsc':
        from .supervised import freeze_tsc, tsc_search
        profile = tsc_profile(plan)
        ucr = Path(plan['inputs']['ucr'])
        entry, = [r for r in plan['ucr']['datasets'] if r['dataset'] == name]
        for task in plan['tsc']['jobs']:
            if task['dataset'] == name:
                print('UCR', name, task['seed'], flush=True)
                tsc_search(ucr, entry, output, task['seed'], profile=profile)
        choice = freeze_tsc(plan['ucr'], name, output, plan['runtime'], profile=profile, directory=ucr)
    elif lane == 'tser':
        try:
            choice = tser_search(directory, pin, name, output, plan)
        except subprocess.TimeoutExpired as error:
            save(output / 'timeout.json', dict(stage=error.cmd[-4], seconds=error.timeout))
            choice = None
    elif lane == 'm4':
        return forecast_item(directory, pin, plan, name, output)
    else:
        raise ValueError(lane)
    token = bind(directory, pin, lane, name, choice)
    if choice is not None:
        subprocess.run(task_command(directory, pin, 'score', lane, name, token), check=True)


def forecast_item(directory, pin, plan, name, output):
    import signal

    from .forecast import run_series

    def expired(signum, frame):
        raise TimeoutError('M4 process deadline')

    config = plan['inputs']
    if plan['profile']['m4_grid_seconds'] is not None:
        raise ValueError('M4 training grid must have no aggregate deadline')

    def start_deadline():
        signal.alarm(plan['profile']['m4']['process_seconds'])

    previous = signal.signal(signal.SIGALRM, expired)
    try:
        choice = run_series(Path(config['panel']), plan['seal'], config['m4_sha256'], name,
                            plan['m4'][name], plan['runtime'], output,
                            resume=plan.get('m4_resume', {}).get(name), start_deadline=start_deadline)
    except TimeoutError as error:
        save(output / 'timeout.json', dict(stage='forecast', reason=str(error)))
        choice = None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    bind(directory, pin, 'm4', name, choice)


def score(directory, pin, plan, lane, name, token):
    from ..supervised_pilot.search_journal import runtime_revision
    from .supervised import score_tsc, score_tser, freeze_tsc, freeze_tser
    output = directory / lane / name
    choice = locked(output, token, pin, lane, name)
    if choice is None or runtime_revision() != plan['runtime']:
        raise ValueError('No confirmed graph under this runtime')
    cfg = plan['inputs']
    if lane == 'tsc':
        check = freeze_tsc(plan['ucr'], name, output, plan['runtime'],
                           profile=tsc_profile(plan), directory=Path(cfg['ucr']))
    elif lane == 'tser':
        check = freeze_tser(name, output, choice['role'])
    else:
        raise ValueError(lane)
    if choice != check:
        raise ValueError('Search evidence differs from the frozen decision')
    reserve(output, token)
    if lane == 'tsc':
        report = score_tsc(Path(cfg['ucr']), Path(cfg['ucr_archive']), choice, plan['ucr']['archive_sha256'])
    else:
        report = score_tser(Path.cwd(), name, plan['tser'][name], choice)
    save(output / 'score.json', {**report, 'official_test_used': True, 'freeze_sha256': token, 'dataset': name})


def main(args):
    os.umask(0o077)
    directory, pin, operation, *tail = args
    directory = Path(directory).resolve()
    if operation == 'prepare':
        return prepare(directory, Path(pin))
    plan = read(directory / 'plan.json', pin)
    if operation == 'launch':
        return launch(directory, pin, plan)
    lane, name, *tokens = tail
    if operation == 'group':
        import json
        from .m4_score import score_group
        receipts = {key: json.loads((directory / 'm4' / key / 'terminal.json').read_bytes())['pin']
                    for key in plan['groups'][name]}
        return score_group(Path(plan['inputs']['panel']), directory / 'm4', name, plan['m4'], pin, receipts)
    if operation == 'item':
        return item(directory, pin, plan, lane, name)
    if operation == 'score':
        return score(directory, pin, plan, lane, name, *tokens)
    if operation in ('calibrate', 'search'):
        from .supervised import tser_stage
        from .tser_scaling import TserExecution
        output = directory / 'tser' / name
        from .budget import tser_budget
        from ..supervised_pilot.data import canonical_bytes
        from ..supervised_pilot.search_journal import runtime_revision
        if (runtime_revision() != plan['runtime']
                or canonical_bytes(plan['profile']['tser_calibration']) != canonical_bytes(
                    asdict(tser_budget(calibration=True)))
                or canonical_bytes(plan['profile']['tser_search']) != canonical_bytes(asdict(tser_budget()))):
            raise ValueError('Unexpected TSER runtime or search budget')
        key = 'calibration_resume' if operation == 'calibrate' else 'search_resume'
        prior = plan.get(key, {}).get(name)
        profile = TserExecution(**plan['profile'].get('tser_execution', {}))
        return tser_stage(output, read(output / 'roles.json', tokens[0]), operation, prior=prior, profile=profile)
    raise ValueError(operation)


if __name__ == '__main__':
    main(sys.argv[1:])
