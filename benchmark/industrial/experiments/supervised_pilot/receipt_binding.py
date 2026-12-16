"""Verify an existing receipt against fields selected by its version adapter."""

from .data import canonical_bytes
from ...protocols.schema import ProtocolError


def require_binding(row, expected, message):
    if not isinstance(row, dict) or not expected.keys() <= row.keys():
        raise ProtocolError(message)
    actual = {key: row[key] for key in expected}
    try:
        matches = canonical_bytes(actual) == canonical_bytes(expected)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ProtocolError(message) from exc
    if not matches:
        raise ProtocolError(message)


def search_receipt_status(row, message):
    """Read the status, without declaring an incomplete result reusable."""
    status = row.get('status') if isinstance(row, dict) else None
    if status not in ('complete', 'incomplete'):
        raise ProtocolError(message)
    return status
