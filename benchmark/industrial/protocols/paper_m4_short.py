"""Route the original M4 panel by TRAIN geometry only. Not a model selector."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from .json_io import read_protocol_json
from .paper_forecast_recipes import admission_origins
from .paper_m4 import M4_GROUPS, series_group
from .paper_m4_access import verified_panel_prefixes
from .schema import ProtocolError, integer


FULL = 'paper-08-grid'
SHORT = 'proposed-seasonal-hankel-ridge@1'


@dataclass(frozen=True)
class Route:
    method: str
    length: int
    horizon: int
    season: int
    assessment_origin: int
    window: int | None


def route(series_id, length):
    """Lock the same window for the earlier assessment and the final fresh fit."""
    horizon, season = M4_GROUPS[series_group(series_id)]
    origin = integer(length, 'TRAIN length') - horizon
    if admission_origins(length, horizon) is not None:
        return Route(FULL, length, horizon, season, origin, None)
    # Each window needs a complete target, even on the earlier prefix.
    window = min(12, (origin - horizon + 1) // 2)
    if window < 2 or origin < season:
        raise ProtocolError(f'{series_id}: insufficient TRAIN for the short-history proposal')
    return Route(SHORT, length, horizon, season, origin, window)


def routes(seal, seal_sha256):
    prefixes = verified_panel_prefixes(seal, seal_sha256)
    return {name: dict(**asdict(route(name, row['length'])), train_sha256=row['sha256'])
            for name, row in sorted(prefixes.items())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seal', type=Path, required=True)
    parser.add_argument('--seal-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    rows = routes(read_protocol_json(args.seal), args.seal_sha256)
    manifest = dict(version='industrial_m4_routes@1', seal_sha256=args.seal_sha256, routes=rows)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, sort_keys=True, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
