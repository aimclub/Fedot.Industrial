"""Verify the complete scalar TSC trajectory and filter it at a fixed wall budget."""

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from fedot_ind.core.optimizer.evaluation.contracts import ExecutionStatus

from .json_io import read_protocol_json
from .paper import _digest, _number, identity
from .paper_c50 import C50Profile, C50Receipt, _ns
from .schema import ProtocolError, array, fields, integer, mapping


CLOCK_VERSION = 'scalar-packet-wall-ns@1'
SCALAR_OBJECTIVE = 'balanced_accuracy_loss'


def _loss(value):
    if not 0 <= _number(value, SCALAR_OBJECTIVE) <= 1:
        raise ProtocolError(f'{SCALAR_OBJECTIVE} must be in [0, 1]')
    return value


@dataclass(frozen=True)
class ScalarOutcome:
    generation: int
    available_ns: int
    graph_sha256: str
    status: ExecutionStatus
    loss: float | None


@dataclass(frozen=True)
class ScalarHistory:
    key: str
    development_sha256: str
    train_sha256: str
    wall_ns: int
    status: str
    outcomes: tuple[ScalarOutcome, ...]


def _read_packet(directory, packet, step):
    index = step['index']
    raw = read_protocol_json(directory / f'generation-{index:02d}.json')
    if identity(raw) != packet['generation_sha256']:
        raise ProtocolError(f'Generation {index} differs from the terminal receipt')
    outcomes = []
    for row in array(raw, 'generation'):
        row = mapping(row, 'candidate')
        graph, status = row.get('candidate_id'), row.get('status')
        _digest(graph, 'candidate_id')
        if identity(mapping(row.get('graph'), 'graph')) != graph:
            raise ProtocolError('Graph does not match the saved candidate identity')
        try:
            status = ExecutionStatus(status)
        except ValueError as exc:
            raise ProtocolError('Unknown scalar evaluation status') from exc
        loss = _loss(mapping(row.get('value'), 'result').get('loss')) if status is ExecutionStatus.SUCCEEDED else None
        outcomes.append(ScalarOutcome(index, packet['available_ns'], graph, status, loss))
    count = sum(row.status is ExecutionStatus.SUCCEEDED for row in outcomes)
    if (len(outcomes) != integer(step['candidates'], 'candidates')
            or count != integer(step['evaluated'], 'evaluated', minimum=0)
            or (count == len(outcomes)) != (step['status'] == 'complete')):
        raise ProtocolError('The generation outcomes do not cover the recorded packet')
    return outcomes


def read_scalar_history(directory, expected_sha256):
    """Read only sealed metadata, including nonelites and outcomes of the last incomplete packet."""
    directory = Path(directory)
    _digest(expected_sha256, 'scalar history')
    summary = mapping(read_protocol_json(directory / 'search.json'), 'scalar history')
    if identity(summary) != expected_sha256:
        raise ProtocolError('Scalar history differs from the independently pinned receipt')
    if summary.get('official_test_used') is not False or 'scalar_clock' not in summary:
        raise ProtocolError('Expected TRAIN-only history with a recorded scalar wall clock')
    for key in ('development_sha256', 'train_sha256', 'runtime_sha256'):
        _digest(summary.get(key), key)
    clock = fields(summary['scalar_clock'], ('version', 'objective', 'wall_ns', 'packets'), 'scalar clock')
    if (clock['version'], clock['objective']) != (CLOCK_VERSION, SCALAR_OBJECTIVE):
        raise ProtocolError('Unknown scalar wall-clock basis or objective')
    wall = _ns(clock['wall_ns'])
    steps = array(summary.get('steps'), 'steps')
    packets = array(clock['packets'], 'packets')
    planned = integer(summary.get('generations'), 'planned generations') + 1
    if not 1 <= len(steps) <= planned:
        raise ProtocolError('Missing or surplus steps in the scalar history')
    outcomes, filenames, last = [], set(), 0
    for index, step in enumerate(steps):
        step = mapping(step, 'step')
        state = step.get('status')
        if (type(step.get('index')) is not int or step['index'] != index
                or state not in ('complete', 'incomplete', 'insufficient_unique_proposals')
                or (state != 'complete' and index != len(steps) - 1)):
            raise ProtocolError('Scalar steps must be ordered with at most one final incomplete step')
        if state == 'insufficient_unique_proposals':
            break
        if index >= len(packets):
            raise ProtocolError('Missing packet clock')
        packet = fields(packets[index], ('index', 'available_ns', 'generation_sha256'), 'packet clock')
        now = _ns(packet['available_ns'])
        if type(packet['index']) is not int or packet['index'] != index or not last <= now <= wall:
            raise ProtocolError('Packet clocks must be ordered within the attempt')
        last = now
        filenames.add(f'generation-{index:02d}.json')
        outcomes.extend(_read_packet(directory, packet, step))
    status = 'complete' if len(steps) == planned and steps[-1]['status'] == 'complete' else 'incomplete'
    if (summary.get('status') != status or len(filenames) != len(packets)
            or filenames != {path.name for path in directory.glob('generation-*.json')}
            or len({row.graph_sha256 for row in outcomes}) != len(outcomes)):
        raise ProtocolError('Scalar history contains unaccounted packets or repeated graph identities')
    return ScalarHistory(expected_sha256, summary['development_sha256'], summary['train_sha256'], wall,
                         status, tuple(outcomes))


@dataclass(frozen=True)
class ReferencePolicy:
    horizon_ns: int
    max_loss: float
    max_c50_ns: int
    profile: C50Profile

    def __post_init__(self):
        _ns(self.horizon_ns, positive=True)
        _ns(self.max_c50_ns, positive=True)
        _loss(self.max_loss)
        if not isinstance(self.profile, C50Profile):
            raise ProtocolError('Expected a frozen C50 profile')

    @property
    def key(self):
        return identity(dict(version='paper-scalar-c50-reference@1', objective=SCALAR_OBJECTIVE, **asdict(self)))


@dataclass(frozen=True)
class ReferencePoint:
    graph_sha256: str
    loss: float
    c50_ns: float
    charged_available_ns: int


@dataclass(frozen=True)
class ScalarReference:
    history_sha256: str
    policy_sha256: str
    standalone_wall_ns: int
    search_status: str
    counts_by_status: tuple[tuple[str, int], ...]
    archive_scores_in_budget: int
    standalone_scores_in_budget: int
    standalone_winner: ScalarOutcome | None
    charged_points: tuple[ReferencePoint, ...]
    missing_c50_for: str | None
    front: tuple[ReferencePoint, ...] | None
    winner: ReferencePoint | None


def _receipts_by_graph(history, profile, receipts):
    successes = {row.graph_sha256 for row in history.outcomes if row.status is ExecutionStatus.SUCCEEDED}
    by_graph = {}
    for receipt in receipts:
        if (not isinstance(receipt, C50Receipt) or receipt.history_sha256 != history.key
                or receipt.profile_sha256 != profile.key or receipt.graph_sha256 not in successes
                or len(receipt.samples_ns) != profile.repetitions or receipt.graph_sha256 in by_graph):
            raise ProtocolError('Expected one matching C50 receipt per measured successful graph')
        by_graph[receipt.graph_sha256] = receipt
    return by_graph


def _frontier(points):
    best_loss, last_cost, front = float('inf'), None, []
    for point in sorted(points, key=lambda row: (row.c50_ns, row.loss, row.graph_sha256)):
        if point.loss < best_loss or (point.loss == best_loss and point.c50_ns == last_cost):
            best_loss, last_cost = point.loss, point.c50_ns
            front.append(point)
    return tuple(front)


def scalar_reference(history, policy, expected_policy_sha256, receipts):
    """Charge probes serially; never confuse missing timing with an empty feasible set."""
    if policy.key != expected_policy_sha256:
        raise ProtocolError('Reference policy differs from its independent pin')
    by_graph = _receipts_by_graph(history, policy.profile, receipts)
    eligible = tuple(row for row in history.outcomes if row.loss is not None and row.available_ns <= policy.horizon_ns)
    incomplete = {row.generation for row in history.outcomes if row.status is not ExecutionStatus.SUCCEEDED}
    ranked = tuple(row for row in eligible if row.generation not in incomplete)
    standalone = min(ranked, key=lambda row: (row.loss, row.graph_sha256), default=None)
    charged, elapsed, missing = [], 0, None
    for row in eligible:
        if row.available_ns + elapsed >= policy.horizon_ns:
            break
        receipt = by_graph.get(row.graph_sha256)
        if receipt is None:
            missing = row.graph_sha256
            break
        elapsed += receipt.charge_ns
        available = row.available_ns + elapsed
        if available > policy.horizon_ns:
            break
        charged.append(ReferencePoint(row.graph_sha256, row.loss, receipt.c50_ns, available))
    front = None if missing else _frontier(row for row in charged if row.loss <= policy.max_loss
                                           and row.c50_ns <= policy.max_c50_ns)
    winner = min(front or (), key=lambda row: (row.loss, row.c50_ns, row.graph_sha256), default=None)
    counts = tuple(sorted(Counter(row.status.value for row in history.outcomes).items()))
    return ScalarReference(history.key, policy.key, history.wall_ns, history.status, counts, len(eligible),
                           len(ranked), standalone, tuple(charged), missing, front, winner)
