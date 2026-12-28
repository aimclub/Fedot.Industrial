"""One-way, per-task TRAIN decision handoff. No selection happens on score data."""
from hashlib import sha256
import json
from pathlib import Path


def save(path, value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    with Path(path).open('xb') as handle:
        handle.write(data)
    return sha256(data).hexdigest()


def read(path, expected):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f'Changed campaign artifact: {path}')
    return json.loads(data)


def freeze(directory, plan_pin, lane, name, decision):
    record = dict(plan=plan_pin, lane=lane, dataset=name, official_test_used=False,
                  status='incomplete' if decision is None else 'fixed', decision=decision)
    return save(directory / 'freeze.json', record)


def locked(directory, expected, plan_pin, lane, name):
    record = read(directory / 'freeze.json', expected)
    if (record['plan'] != plan_pin or record['lane'] != lane or record['dataset'] != name
            or record['official_test_used'] is not False
            or record['status'] != ('incomplete' if record['decision'] is None else 'fixed')):
        raise ValueError('Mismatched TRAIN decision')
    return record['decision']


def reserve(directory, expected):
    # A crash during official scoring must go to review, not automatic retry.
    save(directory / 'score-start.json', dict(freeze_sha256=expected))
