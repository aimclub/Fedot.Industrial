"""Summarize aligned class images without changing the model or the data grid."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256

import numpy as np


@dataclass(frozen=True)
class ClassImageSummary:
    label: str
    available: int
    rows: tuple[int, ...]
    representative_row: int
    median: np.ndarray
    iqr: np.ndarray
    representative: np.ndarray


def select_class_rows(labels: Mapping[int, str], *, limit: int = 32, seed: int = 42):
    """Choose object keys deterministically, independently of the input order."""
    if type(limit) is not int or limit < 1 or type(seed) is not int or not labels:
        raise ValueError('Expected labels and a positive per-class sample limit')
    groups = {}
    for row, label in labels.items():
        if type(row) is not int or type(label) is not str or not label:
            raise ValueError('Expected integer object keys and nonempty class labels')
        groups.setdefault(label, []).append(row)
    return tuple((label, len(rows), tuple(sorted(sorted(rows, key=lambda row: (
        sha256(f'{seed}:{row}'.encode('ascii')).digest(), row))[:limit])))
        for label, rows in sorted(groups.items()))


def summarize_class_images(images, rows, labels: Mapping[int, str], *, limit=32, seed=42):
    """Summarize (objects, planes, height, width) on a known per-class sample."""
    array = np.asarray(images)
    keys = tuple(rows)
    selection = select_class_rows(labels, limit=limit, seed=seed)
    if (array.ndim != 4 or array.shape[0] != len(keys) or not all(array.shape)
            or array.dtype.kind not in 'fiu' or not np.isfinite(array).all()
            or len(keys) != len(set(keys)) or {k for _, _, group in selection for k in group} != set(keys)):
        raise ValueError('Expected finite aligned class images for exactly the selected TRAIN keys')
    index = {key: i for i, key in enumerate(keys)}
    summaries = []
    for label, available, selected in selection:
        values = array[[index[key] for key in selected]]
        q1, median, q3 = np.quantile(values, (.25, .5, .75), axis=0)
        distance = np.mean(np.square(values - median), axis=(1, 2, 3))
        closest = int(distance.argmin())
        summaries.append(ClassImageSummary(label, available, selected, selected[closest],
                                           median, q3 - q1, values[closest].copy()))
    return tuple(summaries)
