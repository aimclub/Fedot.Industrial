"""Fit the frozen PR-01B controls on an explicit TRAIN partition."""

from contextlib import nullcontext
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import subprocess

import numpy as np

from ...protocols.json_io import read_protocol_json
from ...protocols.paper_tsc_controls import LOCAL_MANTIS, MANTIS_REVISION, local_controls
from ...protocols.schema import ProtocolError


def _check_version(package, expected):
    if version(package) != expected:
        raise ProtocolError(f'Expected {package}=={expected}')


def _mantis(weights, config, device):
    import torch
    from mantis.architecture import version2
    from safetensors.torch import load

    checkout = Path(version2.__file__).resolve().parents[3]
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=checkout, text=True).strip()
    if revision != MANTIS_REVISION or subprocess.check_output(
            ['git', 'status', '--porcelain', '--', 'src/mantis'], cwd=checkout):
        raise ProtocolError('Expected the clean pinned Mantis source checkout')
    raw = weights.read_bytes()
    if sha256(raw).hexdigest() != config['weights_sha256']:
        raise ProtocolError('Mantis checkpoint does not match the pinned recipe')
    encoder = version2.MantisV2(device=device, pre_training=False, output_token=config['output_token'],
                                return_transf_layer=config['return_transf_layer'])
    encoder.load_state_dict(load(raw), strict=True)
    encoder.eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(values):
        x = torch.as_tensor(values, device=device, dtype=torch.float32)
        if x.ndim != 3 or x.shape[1] != 1:
            raise ProtocolError('Admission requires univariate inputs')
        x = torch.nn.functional.interpolate(x, size=config['input_length'], mode=config['interpolation'],
                                            align_corners=config['align_corners'])
        return encoder(x).cpu().numpy()

    return encode


def _legacy(config):
    from fedot_ind.core.kernel_learning import KernelEnsembleClassifier

    path = Path(__file__).resolve().parents[4] / config['preset_file']
    presets = read_protocol_json(path)['models']['ucr']
    preset, = (row for row in presets if row['display_name'] == config['preset'])
    return KernelEnsembleClassifier(**preset['params'])


def _generator_fallbacks(model):
    fallbacks = {}
    for generator in model.generators_:
        if getattr(generator, 'fallback_generator_', None) is None:
            continue
        budget = generator.budget_diagnostics_
        if budget.get('skip_reason') != 'budget_exceeded' or not budget.get('blocked_reasons'):
            raise ProtocolError(f"Unexpected MKL fallback for {generator.name}: {budget.get('skip_reason')}")
        fallbacks[generator.name] = dict(replacement=budget['fallback_generator'],
                                         reasons=list(budget['blocked_reasons']))
    return fallbacks


def control_predictions(method, fit, score_features, classes, seed, *, weights=None, device='cuda:0', trace=None):
    """Do not give a control the score labels, nor choose it by its score."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    recipe = local_controls()[method]['config']
    scope = nullcontext()
    _check_version('scikit-learn', recipe.get('sklearn', '1.3.2'))
    x, y = fit.features, fit.target
    if method == LOCAL_MANTIS:
        encode = _mantis(weights, recipe, device)
        x, score_features = encode(x), encode(score_features)
        model = RandomForestClassifier(n_estimators=recipe['n_estimators'], max_depth=recipe['max_depth'],
                                       n_jobs=recipe['n_jobs'], random_state=seed)
    elif method == 'minirocket_logreg':
        from .runtime import PilotMiniRocket

        transform = PilotMiniRocket(dict(seed=seed)).fit(x)
        x, score_features = transform.transform(x), transform.transform(score_features)
        model = LogisticRegression(C=recipe['C'], max_iter=recipe['max_iter'], random_state=seed)
    elif method == 'hivecote2':
        _check_version('aeon', recipe['aeon'])
        from aeon.classification.hybrid import HIVECOTEV2

        model = HIVECOTEV2(n_jobs=recipe['n_jobs'], time_limit_in_minutes=recipe['time_limit_in_minutes'],
                           random_state=seed)
    elif method == 'legacy_industrial':
        from fedot_ind.integration.fedot.extensions import industrial_extension_scope

        scope = industrial_extension_scope()
        model = _legacy(recipe)
    else:
        raise ProtocolError('Control not admitted on the technical panel')
    with scope:
        model.fit(x, y)
        if tuple(model.classes_) != tuple(classes):
            raise ProtocolError('Classifier column order differs from TRAIN')
        if method == 'legacy_industrial':
            fallbacks = _generator_fallbacks(model)
            if trace is not None:
                trace['budget_fallbacks'] = fallbacks
        return model.predict_proba(score_features)
