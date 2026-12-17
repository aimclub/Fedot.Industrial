"""Run the full TRAIN recipe screen once, outside the timed mode comparison."""

import argparse
import json
from pathlib import Path
import sys

from .dispatch import Job, dump, run_block


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', type=Path)
    parser.add_argument('pin')
    parser.add_argument('output', type=Path)
    parser.add_argument('--series')
    args = parser.parse_args()
    panel, output = args.panel.resolve(), args.output.resolve()
    if args.series:
        from .forecast import screen

        pin = screen(panel, args.pin, args.series, output / args.series / 'screen.json')
        dump(output / args.series / 'pin.json', pin)
        return
    from benchmark.industrial.protocols.paper import identity
    from benchmark.industrial.protocols.paper_m4 import GROUPS

    data = json.loads((panel / 'cohort.json').read_text())
    tasks = data['tasks']
    if (identity(data) != args.pin or len(tasks) != 6
            or {v['group'] for v in tasks.values()} != GROUPS.keys()):
        raise ValueError('Expected the frozen six-group cohort')
    jobs = [Job(name, (sys.executable, '-m', __spec__.name, str(panel), args.pin, str(output), '--series', name))
            for name in sorted(tasks, key=lambda x: tasks[x]['plan']['train_length'])]
    run_block(output, 'adaptive', {'m4': jobs})
    pins = {name: json.loads((output / name / 'pin.json').read_text()) for name in tasks}
    manifest = dict(cohort=args.pin, reports=pins)
    dump(output / 'selection.json', manifest)
    print('selection', identity(manifest), flush=True)


if __name__ == '__main__':
    main()
