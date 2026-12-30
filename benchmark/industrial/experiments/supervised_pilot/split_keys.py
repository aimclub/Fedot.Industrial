"""Structural validation shared by ordered fit and score roles."""

from collections.abc import Mapping, Set
from numbers import Integral

from ...protocols.schema import ProtocolError


def object_keys(values, *, allow_empty=False):
    """Keep the original order and reject coercion from non-integer keys."""
    if isinstance(values, (str, bytes, bytearray, Mapping, Set)):
        raise ProtocolError('Expected an ordered sequence of integer object keys')
    try:
        keys = tuple(values)
    except TypeError as exc:
        raise ProtocolError('Expected a sequence of integer object keys') from exc
    if any(not isinstance(key, Integral) or isinstance(key, bool) for key in keys):
        raise ProtocolError('Expected integer object keys')
    if not keys and not allow_empty:
        raise ProtocolError('Object keys must be nonempty')
    if len(set(keys)) != len(keys):
        raise ProtocolError('Object keys must be unique')
    return tuple(map(int, keys))


def disjoint_keys(fit, score):
    fit, score = object_keys(fit), object_keys(score)
    if not set(fit).isdisjoint(score):
        raise ProtocolError('Expected disjoint fit and score object keys')
    return fit, score
