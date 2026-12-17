"""Opt-in matched TSC search; neither the production optimizer nor TEST is involved."""

from dataclasses import asdict, dataclass
from random import Random
from time import perf_counter_ns

from fedot_ind.core.optimizer.evaluation import ExecutionStatus

from ...protocols.paper import _digest, identity
from ...protocols.paper_c50 import C50Profile, C50Receipt, _ns
from ...protocols.paper_pareto import FeasibleFront, Limits, Point, Quality, feasible_front, nsga2_survivors
from ...protocols.schema import ProtocolError, integer, string
from .tsc_space_v3 import ELITES, POPULATION, TscGraph, TscMutation, TscSpace, parse_tsc_graph, propose


VERSION = 'paper-tsc-pareto@1'
ARMS = ('scalar', 'random_dag', 'nsga2')


@dataclass(frozen=True)
class Budget:
    mode: str
    limit: int

    def __post_init__(self):
        if self.mode not in ('evaluations', 'elapsed_ns'):
            raise ProtocolError('Pin the budget by evaluation admissions or by elapsed nanoseconds')
        integer(self.limit, 'budget')


@dataclass(frozen=True)
class Plan:
    dataset: str
    space: TscSpace
    seed: int
    train_sha256: str
    development_sha256: str
    split_sha256: str
    evaluator_sha256: str
    train_reference_sha256: str
    profile: C50Profile
    limits: Limits
    budget: Budget
    metric: str = 'accuracy'
    population: int = POPULATION
    parents: int = ELITES

    def __post_init__(self):
        string(self.dataset, 'dataset')
        if (not isinstance(self.space, TscSpace) or not isinstance(self.profile, C50Profile)
                or not isinstance(self.limits, Limits) or not isinstance(self.budget, Budget)):
            raise ProtocolError('Expected a typed DAG space, C50 profile, constraints and budget')
        integer(self.seed, 'seed', minimum=0)
        integer(self.population, 'population', minimum=2)
        integer(self.parents, 'parents')
        if (self.seed >= 2**32 or not self.parents < self.population <= len(self.space.initial())
                or self.metric not in ('accuracy', 'balanced_accuracy')
                or (self.budget.mode == 'evaluations' and self.budget.limit < self.population)):
            raise ProtocolError('Invalid common population, seed, metric or evaluation budget')
        for field in ('train_sha256', 'development_sha256', 'split_sha256', 'evaluator_sha256',
                      'train_reference_sha256'):
            _digest(getattr(self, field), field)

    @property
    def key(self):
        return identity(dict(version=VERSION, role='train_inner', arms=ARMS,
                             initial=[graph.key for graph in self.space.initial()[:self.population]], **asdict(self)))


@dataclass(frozen=True)
class PacketRequest:
    plan_sha256: str
    arm: str
    index: int
    graphs: tuple[TscGraph, ...]
    remaining_ns: int | None

    @property
    def key(self):
        return identity(dict(plan=self.plan_sha256, arm=self.arm, packet=self.index,
                             graphs=[graph.key for graph in self.graphs], remaining_ns=self.remaining_ns))


@dataclass(frozen=True)
class Outcome:
    graph_sha256: str
    status: ExecutionStatus
    quality: Quality | None = None
    latency: C50Receipt | None = None
    reason: str | None = None

    def __post_init__(self):
        _digest(self.graph_sha256, 'graph')
        if not isinstance(self.status, ExecutionStatus):
            raise ProtocolError('Unknown evaluation status')
        if self.status is ExecutionStatus.SUCCEEDED:
            if not isinstance(self.quality, Quality) or not isinstance(self.latency, C50Receipt) or self.reason is not None:
                raise ProtocolError('A successful graph requires both TRAIN quality and C50')
        else:
            string(self.reason, 'evaluation failure')
            if self.quality is not None or self.latency is not None:
                raise ProtocolError('An unsuccessful graph cannot carry objectives')

    @property
    def point(self):
        if self.status is ExecutionStatus.SUCCEEDED:
            return Point(self.graph_sha256, self.quality, self.latency.c50_ns)
        return None


@dataclass(frozen=True)
class Packet:
    request: PacketRequest
    proposals: tuple[TscMutation, ...]
    outcomes: tuple[Outcome, ...]
    submitted_ns: int
    available_ns: int
    accepted: bool
    survivors: tuple[str, ...]


@dataclass(frozen=True)
class Run:
    plan_sha256: str
    arm: str
    packets: tuple[Packet, ...]
    wall_ns: int
    stop: str

    @property
    def admitted(self):
        return sum(len(packet.proposals) for packet in self.packets)

    def to_record(self):
        """A complete archive, including nonselected, failed and late outcomes."""
        packets = [
            dict(index=p.request.index, request_sha256=p.request.key, remaining_ns=p.request.remaining_ns,
                 submitted_ns=p.submitted_ns, available_ns=p.available_ns, accepted=p.accepted, survivors=p.survivors,
                 proposals=[dict(family=item.family, parent=item.parent, graph=item.graph.record())
                            for item in p.proposals],
                 outcomes=[asdict(row) for row in p.outcomes])
            for p in self.packets
        ]
        return dict(version=VERSION, role='train_inner', plan_sha256=self.plan_sha256, arm=self.arm,
                    packets=packets, wall_ns=self.wall_ns, stop=self.stop)


def _validate_packet(plan, request, outcomes):
    if (any(not isinstance(row, Outcome) for row in outcomes)
            or tuple(row.graph_sha256 for row in outcomes) != tuple(graph.key for graph in request.graphs)):
        raise ProtocolError('Return one ordered outcome for each admitted graph')
    for row in outcomes:
        if row.latency is not None and (row.latency.graph_sha256 != row.graph_sha256
                                        or row.latency.profile_sha256 != plan.profile.key
                                        or row.latency.history_sha256 != request.key
                                        or len(row.latency.samples_ns) != plan.profile.repetitions):
            raise ProtocolError('C50 was not recorded for this graph, packet and profile')


def _select(plan, arm, pool, index):
    if arm == 'scalar':
        return tuple(sorted(pool, key=lambda p: (p.loss, p.graph_sha256))[:plan.parents])
    if arm == 'random_dag':
        rng = Random((plan.seed << 32) + index)
        ordered = sorted(pool, key=lambda p: p.graph_sha256)
        return tuple(rng.sample(ordered, min(plan.parents, len(ordered))))
    return nsga2_survivors(pool, plan.limits, plan.parents)


def _check_plan(plan, expected_sha256):
    if plan.key != expected_sha256:
        raise ProtocolError('Pareto plan differs from its independent pin')


def run_arm(plan, expected_sha256, arm, evaluate_packet, *, clock=perf_counter_ns):
    """Evaluate the same-sized packets; outcomes affect only the next proposal round."""
    _check_plan(plan, expected_sha256)
    if arm not in ARMS:
        raise ProtocolError('Unknown Pareto search arm')
    started = last = _ns(clock())

    def elapsed():
        nonlocal last
        now = _ns(clock())
        if now < last:
            raise ProtocolError('Search clock went backwards')
        last = now
        return now - started

    timed = plan.budget.mode == 'elapsed_ns'
    limit = plan.budget.limit
    packets, graphs, survivors = [], {}, ()
    while True:
        elapsed_before = elapsed()
        remaining_count = None if timed else limit - len(graphs)
        if (timed and elapsed_before >= limit) or remaining_count == 0:
            stop = 'budget'
            break
        index = len(packets)
        if index == 0:
            proposals = tuple(TscMutation('initial', graph, None)
                              for graph in plan.space.initial()[:plan.population])
        elif not survivors:
            stop = 'no_measured_parents'
            break
        else:
            size = plan.population - plan.parents
            proposals = propose(plan.space, tuple(graphs[p.graph_sha256] for p in survivors), graphs.keys(),
                                seed=(plan.seed << 16) ^ index,
                                count=size if timed else min(size, remaining_count))
            if not proposals:
                stop = 'space_exhausted'
                break
        submitted = elapsed()
        if timed and submitted >= limit:
            stop = 'budget'
            break
        request = PacketRequest(expected_sha256, arm, index, tuple(item.graph for item in proposals),
                                limit - submitted if timed else None)
        outcomes = tuple(evaluate_packet(request))
        _validate_packet(plan, request, outcomes)
        available = elapsed()
        within_budget = not timed or available <= limit
        graphs.update((graph.key, graph) for graph in request.graphs)
        if within_budget:
            fresh = tuple(point for row in outcomes if (point := row.point) is not None)
            survivors = _select(plan, arm, (*survivors, *fresh), index)
        packets.append(Packet(request, proposals, outcomes, submitted, available, within_budget,
                              tuple(point.graph_sha256 for point in survivors)))
    return Run(expected_sha256, arm, tuple(packets), elapsed(), stop)


def _read_outcome(row):
    latency = row['latency']
    if latency is not None:
        latency = C50Receipt(**dict(latency, samples_ns=tuple(latency['samples_ns'])))
    quality = None if row['quality'] is None else Quality(**row['quality'])
    return Outcome(row['graph_sha256'], ExecutionStatus(row['status']), quality, latency, row['reason'])


def read_run(plan, expected_sha256, record, record_sha256):
    """Reconstruct a pinned archive and verify the outcomes, budget and parent transitions."""
    _check_plan(plan, expected_sha256)
    if (identity(record) != record_sha256 or record.get('version') != VERSION or record.get('role') != 'train_inner'
            or record.get('plan_sha256') != expected_sha256 or record.get('arm') not in ARMS
            or record.get('stop') not in ('budget', 'no_measured_parents', 'space_exhausted')):
        raise ProtocolError('Run receipt differs from the frozen TRAIN plan or evidence pin')
    arm, wall, stop = record['arm'], _ns(record['wall_ns']), record['stop']
    timed = plan.budget.mode == 'elapsed_ns'
    limit = plan.budget.limit
    packets, seen, last, survivors = [], set(), 0, ()
    for index, row in enumerate(record['packets']):
        proposals = tuple(TscMutation(item['family'], parse_tsc_graph(item['graph']), item['parent'])
                          for item in row['proposals'])
        outcomes = tuple(map(_read_outcome, row['outcomes']))
        submitted, available = _ns(row['submitted_ns']), _ns(row['available_ns'])
        remaining_ns = limit - submitted if timed else None
        request = PacketRequest(expected_sha256, arm, index, tuple(item.graph for item in proposals), remaining_ns)
        accepted = not timed or available <= limit
        if (row['index'] != index or request.key != row['request_sha256'] or row['remaining_ns'] != remaining_ns
                or not last <= submitted <= available <= wall or row['accepted'] is not accepted
                or (timed and submitted >= limit)):
            raise ProtocolError('Run packet is inconsistent with its frozen budget')
        keys = {item.graph.key for item in proposals}
        parent_keys = {point.graph_sha256 for point in survivors}
        limit_count = plan.population if index == 0 else plan.population - plan.parents
        if (not 0 < len(proposals) <= limit_count or len(keys) != len(proposals) or keys & seen
                or any(item.parent is not None and item.parent not in parent_keys for item in proposals)):
            raise ProtocolError('Packet contains repeated graphs, foreign parents or too many proposals')
        if index == 0 and tuple(graph.key for graph in request.graphs) != tuple(
                graph.key for graph in plan.space.initial()[:plan.population]):
            raise ProtocolError('Initial population differs from the frozen plan')
        _validate_packet(plan, request, outcomes)
        if accepted:
            fresh = tuple(point for outcome in outcomes if (point := outcome.point) is not None)
            survivors = _select(plan, arm, (*survivors, *fresh), index)
        survivor_keys = tuple(point.graph_sha256 for point in survivors)
        if survivor_keys != tuple(row['survivors']):
            raise ProtocolError('Saved survivors disagree with the selection policy')
        seen.update(keys)
        packets.append(Packet(request, proposals, outcomes, submitted, available, accepted, survivor_keys))
        last = available
    if ((not timed and (len(seen) > limit or (stop == 'budget') != (len(seen) == limit)))
            or (timed and stop == 'budget' and wall < limit)):
        raise ProtocolError('Run stop contradicts the recorded budget')
    return Run(expected_sha256, arm, tuple(packets), wall, stop)


@dataclass(frozen=True)
class ArmSummary:
    admitted: int
    in_budget: int
    failed_in_budget: int
    late: int
    wall_ns: int
    stop: str
    front: FeasibleFront


@dataclass(frozen=True)
class Comparison:
    scalar: ArmSummary
    random_dag: ArmSummary
    nsga2: ArmSummary
    scalar_winner: Point | None
    comparable_budget: bool
    delta_loss_at_cap: float | None
    ratio_c50_within_tolerance: float | None


def _summarize(run, plan):
    accepted = tuple(row for packet in run.packets if packet.accepted for row in packet.outcomes)
    points = tuple(point for row in accepted if (point := row.point) is not None)
    front = feasible_front(points, plan.limits)
    return ArmSummary(run.admitted, len(accepted), len(accepted) - len(points), run.admitted - len(accepted),
                      run.wall_ns, run.stop, front), points


def compare(plan, expected_sha256, runs):
    """Derive both scalar controls from the same run and keep incomplete arms visible."""
    _check_plan(plan, expected_sha256)
    runs = tuple(runs)
    by_arm = {run.arm: run for run in runs}
    if len(runs) != len(ARMS) or set(by_arm) != set(ARMS) or any(run.plan_sha256 != expected_sha256 for run in runs):
        raise ProtocolError('Expected exactly one run per arm with an identical frozen budget and plan')
    scalar, scalar_points = _summarize(by_arm['scalar'], plan)
    random, _ = _summarize(by_arm['random_dag'], plan)
    nsga, _ = _summarize(by_arm['nsga2'], plan)
    scalar_winner = min(scalar_points, key=lambda p: (p.loss, p.graph_sha256), default=None)
    if plan.budget.mode == 'evaluations':
        matched = all(run.admitted == plan.budget.limit for run in runs)
    else:
        matched = all(run.stop == 'budget' and run.wall_ns >= plan.budget.limit for run in runs)
    left, right = nsga.front, scalar.front
    delta = left.least_loss.loss - right.least_loss.loss if matched and left.least_loss and right.least_loss else None
    ratio = left.fastest.c50_ns / right.fastest.c50_ns if matched and left.fastest and right.fastest else None
    return Comparison(scalar, random, nsga, scalar_winner, matched, delta, ratio)


def run_matched(plan, expected_sha256, evaluate_packet, *, clock=perf_counter_ns):
    """Run exactly three searches with the same evaluator and derive the fourth arm."""
    runs = tuple(run_arm(plan, expected_sha256, arm, evaluate_packet, clock=clock) for arm in ARMS)
    return runs, compare(plan, expected_sha256, runs)
