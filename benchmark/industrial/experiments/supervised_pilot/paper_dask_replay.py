"""Frozen design and equivalence gate for matched Dask packet replays."""

from dataclasses import asdict, dataclass
from math import isfinite
import re

import numpy as np

from .data import canonical_bytes, digest


@dataclass(frozen=True)
class Arm:
    nodes: bool = False
    cache: bool = False
    pack_cpu: bool = False


ARMS = {'baseline': Arm(), 'nodes': Arm(nodes=True), 'cache': Arm(cache=True), 'cpu_packing': Arm(pack_cpu=True)}
TEMPERATURES = ('cold', 'warm')
METRICS = ('accuracy', 'balanced_accuracy', 'f1_macro', 'log_loss')


@dataclass(frozen=True)
class Plan:
    dataset: str
    packets: tuple[tuple[str, ...], ...]
    train_sha256: str
    development_sha256: str
    split_sha256: str
    runtime_sha256: str
    settings_sha256: str
    recipes_sha256: str
    hints_sha256: str
    hardware: str
    seed: int
    device: str
    workers: int
    repeats: int
    packet_seconds: float
    throughput_seconds: float
    probability_atol: float = 0.
    metric_atol: float = 0.

    def __post_init__(self):
        hashes = (self.train_sha256, self.development_sha256, self.split_sha256, self.runtime_sha256,
                  self.settings_sha256, self.recipes_sha256, self.hints_sha256)
        if (not all(isinstance(value, str) and value.strip() for value in (self.dataset, self.hardware))
                or not all(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) for value in hashes)
                or self.device not in ('cpu', 'cuda:0') or type(self.seed) is not int or not 0 <= self.seed < 2**32
                or type(self.workers) is not int or self.workers < 1
                or type(self.repeats) is not int or self.repeats < len(ARMS) or self.repeats % len(ARMS)):
            raise ValueError('Expected frozen TRAIN, hardware, runtime, and complete four-arm repeat blocks')
        if (type(self.packets) is not tuple or len(self.packets) < 2
                or any(type(packet) is not tuple or not packet or not all(
                    isinstance(key, str) and re.fullmatch('[0-9a-f]{64}', key) for key in packet)
                    or len(set(packet)) != len(packet) for packet in self.packets)):
            raise ValueError('Expected at least two ordered packets of unique frozen graph IDs')
        if any(type(n) not in (int, float) or not isfinite(n) or n <= 0
               for n in (self.packet_seconds, self.throughput_seconds)):
            raise ValueError('Expected positive finite packet and comparison budgets')
        if any(type(n) not in (int, float) or not isfinite(n) or n < 0
               for n in (self.probability_atol, self.metric_atol)):
            raise ValueError('Tolerance must be finite and nonnegative')

    @property
    def key(self):
        return digest(canonical_bytes(dict(version='paper-dask-replay@1', **asdict(self),
                                           arms={name: asdict(arm) for name, arm in ARMS.items()},
                                           temperatures=TEMPERATURES)))

    def order(self, repetition):
        if type(repetition) is not int or not 0 <= repetition < self.repeats:
            raise ValueError('Unknown frozen repetition')
        names = tuple(ARMS)
        offset = repetition % len(names)
        return names[offset:] + names[:offset]


def _check_trial(plan, pin, trial):
    if (trial['plan_sha256'] != pin or trial['hardware'] != plan.hardware
            or trial['arm'] not in ARMS or trial['temperature'] not in TEMPERATURES
            or trial['order_index'] != plan.order(trial['repetition']).index(trial['arm'])):
        raise ValueError('The receipt does not match the frozen replay design')
    packets = tuple(trial['packets'])
    if (len(packets) != len(plan.packets)
            or any(tuple(row['candidate_id'] for row in packet['results']) != expected
                   for expected, packet in zip(plan.packets, packets, strict=True))):
        raise ValueError('The receipt does not preserve the admitted packet and candidate order')
    if any(type(packet['seconds']) not in (int, float) or not isfinite(packet['seconds'])
           or packet['seconds'] < 0 for packet in packets):
        raise ValueError('Invalid packet wall time')
    return packets


def _close(left, right, atol, shape=None):
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    return (a.shape == b.shape and (shape is None or a.shape == shape)
            and np.isfinite(a).all() and np.isfinite(b).all()
            and np.allclose(a, b, atol=atol, rtol=0))


def _difference(left, right, plan, classes):
    if left['status'] != right['status']:
        return 'terminal_status_differs'
    if left['status'] != 'succeeded':
        return 'unsuccessful_candidate'
    a, b = left['value'], right['value']
    if not _close(a['loss'], b['loss'], plan.metric_atol, ()):
        return 'loss_differs'
    if not a['folds'] or len(a['folds']) != len(b['folds']):
        return 'folds_differ'
    for first, second in zip(a['folds'], b['folds'], strict=True):
        keys, labels = tuple(first['keys']), tuple(first['labels'])
        if keys != tuple(second['keys']) or labels != tuple(second['labels']):
            return 'object_order_or_labels_differ'
        if not keys or len(set(keys)) != len(keys) or len(keys) != len(labels) or set(labels) - set(classes):
            return 'invalid_score_manifest'
        shape = (len(keys), len(classes))
        if not _close(first['probabilities'], second['probabilities'], plan.probability_atol, shape):
            return 'probabilities_differ'
        for record in (first, second):
            p = np.asarray(record['probabilities'], dtype=float)
            if np.any(p < 0) or np.any(p > 1) or not np.allclose(p.sum(axis=1), 1, atol=1e-6, rtol=0):
                return 'invalid_probabilities'
        if any(not _close(first[name], second[name], plan.metric_atol, ()) for name in METRICS):
            return 'metrics_differ'
    return None


def _prefix(packets, limit):
    covered, seconds = 0, 0.
    for packet in packets:
        seconds += packet['seconds']
        if seconds > limit:
            break
        covered += len(packet['results'])
    return covered


def compare_pair(plan, pin, baseline, arm):
    """Only equivalent, completed work can contribute elapsed-time comparisons."""
    if plan.key != pin or baseline['arm'] != 'baseline' or arm['arm'] == 'baseline':
        raise ValueError('Expected one baseline and one intervention for the pinned plan')
    first, second = (_check_trial(plan, pin, item) for item in (baseline, arm))
    if any(baseline[field] != arm[field] for field in ('repetition', 'temperature')):
        raise ValueError('Paired trials must have the same repetition and temperature')
    differences = []
    classes = tuple(baseline['classes'])
    if classes != tuple(arm['classes']) or len(set(classes)) != len(classes) or len(classes) < 2:
        differences.append(dict(reason='class_order_differs'))
    for index, (control, variant) in enumerate(zip(first, second, strict=True)):
        for a, b in zip(control['results'], variant['results'], strict=True):
            reason = _difference(a, b, plan, classes)
            if reason:
                differences.append(dict(packet=index, candidate_id=a['candidate_id'], reason=reason,
                                        baseline_error=a['error'], arm_error=b['error']))
    for trial in (baseline, arm):
        if trial['cleanup_confirmed'] is not True:
            differences.append(dict(arm=trial['arm'], reason='cleanup_unconfirmed'))
        if trial['priming_succeeded'] is not True:
            differences.append(dict(arm=trial['arm'], reason='priming_incomplete'))
    compatible = not differences
    first_seconds, second_seconds = (sum(packet['seconds'] for packet in item) for item in (first, second))
    totals = dict(baseline=first_seconds, arm=second_seconds)
    evidence = (
        sum(packet['dag_visits'] for packet in first) - sum(packet['dag_visits'] for packet in second)
        if arm['arm'] == 'nodes' else
        sum(packet['reuse']['reused'] for packet in second) if arm['arm'] == 'cache' else
        sum(packet['dispatch']['short_batches'] for packet in second)
    )
    return dict(question='Q-REUSE', plan_sha256=pin, hardware=plan.hardware, throughput_seconds=plan.throughput_seconds,
                arm=arm['arm'], temperature=arm['temperature'], repetition=arm['repetition'],
                compatible=compatible, differences=differences, intervention_observed=evidence > 0,
                measured_seconds=totals, baseline_minus_arm_seconds=first_seconds - second_seconds
                if compatible and evidence > 0 else None,
                candidates_by_time_budget={name: _prefix(packets, plan.throughput_seconds)
                                           for name, packets in (('baseline', first), ('arm', second))}
                if compatible else None)
