"""Run one predeclared cold block. Only this process may issue reservations."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
from time import monotonic, sleep, time

from filelock import FileLock
import psutil

from ...protocols.json_io import read_protocol_json
from .resources import GIB, LANES, RAM_GIB, cpu_masks, next_lane, observe


@dataclass(frozen=True)
class Job:
    name: str
    command: tuple[str, ...]

    def __post_init__(self):
        if (not self.name or self.name in ('.', '..') or Path(self.name).name != self.name
                or not self.command or any(not isinstance(arg, str) for arg in self.command)):
            raise ValueError('Expected a task name and a command without a shell')


def dump(path, result):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, sort_keys=True, allow_nan=False)


def _read_leases(journal):
    previous = read_protocol_json(journal) if journal.exists() else {}
    if not isinstance(previous, dict):
        raise ValueError('Expected a process group journal')
    for pid, name in previous.items():
        if (not pid.isascii() or not pid.isdecimal() or pid.startswith('0')
                or len(pid) > 10 or int(pid) > 2**31 - 1 or not isinstance(name, str) or not name):
            raise ValueError('Invalid process group reservation')
    return previous


def _members(group):
    # Nannies and their children may outlive their coordinator. Do not rely on a TTL.
    for proc in psutil.process_iter(['pid', 'status', 'memory_info']):
        try:
            if proc.info['status'] != psutil.STATUS_ZOMBIE and os.getpgid(proc.pid) == group:
                yield proc.info
        except ProcessLookupError:
            continue


def _launch(job, mask, path):
    path.mkdir()
    temp = path / 'scratch'
    temp.mkdir()
    env = dict(os.environ, DASK_TEMPORARY_DIRECTORY=str(temp), TMPDIR=str(temp))
    args = ('taskset', '-c', ','.join(map(str, sorted(mask))), *job.command)
    with (path / 'run.log').open('xb') as log:
        return subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)


@dataclass(frozen=True)
class InheritedJob:
    """A running task whose original dispatcher has relinquished the host lock."""
    lane: str
    job: Job
    pid: int
    created: float
    mask: frozenset[int]
    receipt: Callable[[], bool]

    def poll(self):
        if any(_members(self.pid)):
            return None
        # A non-parent cannot waitpid. Never infer success from a vanished PID.
        return 0 if self.receipt() else 1


def verify_handoff(previous, inherited, masks):
    if (not inherited or previous != {str(p.pid): p.job.name for p in inherited}
            or len(inherited) != len(previous)
            or len({p.mask for p in inherited}) != len(inherited)
            or len({p.lane for p in inherited}) != len(inherited)):
        raise ValueError('Transferred jobs differ from the live reservations')
    for item in inherited:
        process = psutil.Process(item.pid)
        if (item.lane not in LANES or item.mask not in masks or process.create_time() != item.created
                or os.getpgid(item.pid) != item.pid or frozenset(process.cpu_affinity()) != item.mask
                or tuple(process.cmdline()) != item.job.command or not callable(item.receipt)):
            raise ValueError('Unverified inherited job identity or CPU allocation')


def run_block(directory, mode, jobs, *, clock=monotonic, observer=None, isolate_failures=False,
              inherited=(), prior_seconds=None, continue_on_job_failure=False):
    """Allow independent jobs to drain after a task error, but never ignore host failures."""
    if continue_on_job_failure and not isolate_failures:
        raise ValueError('Job continuation requires failure isolation')
    directory = Path(directory).resolve()
    measure = observe if observer is None else observer
    directory.mkdir()
    if not jobs or not set(jobs) <= set(LANES) or not any(jobs.values()):
        raise ValueError('Expected at least one named queue')
    lock = Path.home() / '.industrial-server-admission.lock'
    with FileLock(str(lock), timeout=0):
        journal = lock.with_suffix('.leases')
        previous = _read_leases(journal)
        if inherited:
            if mode != 'static':
                raise ValueError('Only static queues support live handoff')
            verify_handoff(previous, inherited, cpu_masks())
        elif any(any(_members(int(pid))) for pid in previous):
            raise RuntimeError('A previous coordinator still owns live processes')
        queues = {k: list(jobs.get(k, ())) for k in LANES}
        names = [job.name for queue in queues.values() for job in queue]
        names.extend(p.job.name for p in inherited)
        if len(set(names)) != len(names):
            raise ValueError('Duplicate task')
        masks = cpu_masks()
        free = list(masks)
        active, completed, failure = {}, [], None
        lane_failures = {}
        started = clock()
        last_sample, healthy_since, paused = None, None, False
        missed_probe, telemetry_timeouts = False, 0
        with (directory / 'events.jsonl').open('x') as stream:
            def event(kind, **fields):
                data = dict(kind=kind, wall=time(), elapsed=clock() - started, **fields)
                print(json.dumps(data, sort_keys=True, allow_nan=False), file=stream, flush=True)

            def persist():
                temp = journal.with_suffix('.pending')
                temp.write_text(json.dumps({proc.pid: job.name for proc, (_, job, _, _) in active.items()}))
                temp.replace(journal)

            def fail_job(lane, job, message, *, launched=False):
                nonlocal failure
                if not isolate_failures:
                    failure = failure or message
                    return
                keep_queue = launched and continue_on_job_failure
                skipped = [] if keep_queue else [pending.name for pending in queues[lane]]
                if not keep_queue:
                    queues[lane].clear()
                incident = dict(job=job.name, message=message, skipped=skipped)
                lane_failures.setdefault(lane, []).append(incident)
                event('job_failure' if keep_queue else 'lane_failure', lane=lane, **incident)

            for item in inherited:
                free.remove(item.mask)
                active[item] = item.lane, item.job, item.mask, started
                event('adopt', lane=item.lane, job=item.job.name, pid=item.pid, cpu=sorted(item.mask))

            while active or any(queues.values()):
                now = clock()
                for proc, (lane, job, mask, since) in list(active.items()):
                    code = proc.poll()
                    if code is None or any(_members(proc.pid)):
                        continue
                    elapsed = now - since
                    row = dict(lane=lane, job=job.name, started=since - started, seconds=elapsed,
                               finished=now - started, exit_code=code)
                    completed.append(row)
                    event('release', **row)
                    del active[proc]
                    persist()
                    free.append(mask)
                    if code:
                        fail_job(lane, job, f'{job.name} exited with {code}', launched=True)
                if failure:
                    if not active:
                        break
                    sleep(.5)
                    continue
                if not active and not any(queues.values()):
                    break
                try:
                    snapshot = measure(directory)
                    # In a container NVML may only expose host PIDs. Never credit unverified GPU memory.
                    running = [(0, sum(m['memory_info'].rss for m in _members(p.pid)) / GIB) for p in active]
                except subprocess.TimeoutExpired as error:
                    telemetry_timeouts += 1
                    event('telemetry_timeout', seconds=error.timeout)
                    if missed_probe:
                        failure = 'Cannot verify capacity: repeated telemetry timeout during recovery'
                    else:
                        event('pause', reason='missing telemetry')
                        paused, missed_probe, healthy_since = True, True, None
                        sleep(1)
                    continue
                except (OSError, ValueError, StopIteration, subprocess.SubprocessError) as error:
                    failure = f'Cannot verify capacity: {error}'
                    continue
                now = clock()
                if any(rss > RAM_GIB for _, rss in running):
                    failure = 'Worker group exceeded its RAM allocation'
                    continue
                if last_sample is None or now - last_sample >= 5:
                    event('sample', **asdict(snapshot), rss_gib=[round(r, 3) for _, r in running])
                    last_sample = now
                if snapshot.ram_gib < 32 or snapshot.free_mib < 8192 or snapshot.disk_gib < 40:
                    if not paused:
                        event('pause')
                    paused, healthy_since = True, None
                if paused:
                    if snapshot.ram_gib >= 40 and snapshot.free_mib >= 10240 and snapshot.disk_gib >= 45:
                        if healthy_since is None:
                            healthy_since = now
                        if now - healthy_since >= 300:
                            event('resume', healthy_seconds=now - healthy_since)
                            paused, missed_probe = False, False
                    else:
                        healthy_since = None
                if paused and (active or healthy_since is not None):
                    sleep(1)
                    continue
                capacity = 0 if paused else snapshot.available(running)
                launch_failed = False
                for _ in range(capacity):
                    charged = {k: (prior_seconds or {}).get(k, 0.) +
                               sum(row['seconds'] for row in completed if row['lane'] == k) for k in LANES}
                    for lane, _, _, since in active.values():
                        charged[lane] += max(0., now - since)
                    lane = next_lane(mode, queues, [item[0] for item in active.values()], charged)
                    if lane is None:
                        break
                    job = queues[lane].pop(0)
                    preferred = masks[LANES.index(lane)]
                    mask = preferred if preferred in free else free[0]
                    free.remove(mask)
                    since = clock()
                    try:
                        proc = _launch(job, mask, directory / job.name)
                    except OSError as error:
                        launch_failed = True
                        free.append(mask)
                        fail_job(lane, job, f'{job.name}: {error}')
                        break
                    active[proc] = lane, job, mask, since
                    persist()
                    event('grant', job=job.name, lane=lane, pid=proc.pid, cpu=sorted(mask))
                if not active:
                    if any(queues.values()) and not failure:
                        if launch_failed:
                            continue
                        failure = 'Insufficient idle capacity before dispatch'
                    break
                sleep(1)
        if lane_failures and not failure:
            failure = '; '.join(item['message'] for errors in lane_failures.values() for item in errors)
        result = dict(mode=mode, seconds=clock() - started, completed=completed, failure=failure,
                      lane_failures=lane_failures,
                      telemetry_timeouts=telemetry_timeouts)
        dump(directory / 'block.json', result)
        if failure:
            raise RuntimeError(failure)
        return result
