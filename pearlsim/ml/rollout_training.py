"""Differentiable multi-step rollouts, for stage-2 training (k several steps ahead under a planned control sequence).

Both model kinds roll out the same way: the predicted next observables are fed back with the next step's planned
controls, and the k of every step is read on the way (horizon h = the k of step t0-1+h, horizon 0 being the last
known row, as ``forecaster.rollout`` and ``windows`` define it). Gradients flow through the fed-back predictions, so
training on these losses teaches a model to stay on track over its own predictions (stage 1 trains one step ahead
from true inputs only).

* ``transformer_unroll``: the causal forecaster (``forecaster.build_model``); tokens [D_i, u_i]; the observable head
  predicts the change D_{i+1} - D_i (``TokenScaler`` delta mode) or D_{i+1}.
* ``window_unroll``: a v1-style window model (``models.SequenceRegressor``, horizon 0); rows [u_i, D_i] (controls
  first), targets [step targets..., next observables...] standardised by ``train.Scalers``; the window slides on.

``derive`` (``kinf.KinfDerive``), when given, recomputes control-side inputs that depend on the observables (the
k-infinity feature, from the predicted mean discharge burnup) for every fed-back step, differentiably.
"""

import numpy as np


def _t(a, device):
    import torch

    return torch.as_tensor(np.asarray(a, dtype=np.float32), device=device)


def transformer_unroll(model, scaler, context, future_controls, n_obs, derive=None, baseline=None):
    """Roll the causal forecaster out from ``context`` (B, L, n_obs + n_ctrl), unscaled tokens, under
    ``future_controls`` (B, H, n_ctrl), unscaled. Returns (step_mean, step_log_var), each (B, H+1, n_step) in the
    scaler's step units; ``model.max_len`` must be >= L + H. With ``baseline`` (``physics_baseline``) also k_phys
    (B, H+1) of each step's token, to add to the first step quantity."""
    import torch

    device = context.device
    mean, std = _t(scaler.mean, device), _t(scaler.std, device)
    y_mean, y_std = _t(scaler.y_mean, device), _t(scaler.y_std, device)
    tokens = context
    means, log_vars, kphys = [], [], []
    for h in range(future_controls.shape[1] + 1):
        out = model((tokens - mean) / std)
        if baseline is not None:
            kphys.append(baseline.torch(tokens[:, -1, n_obs:]))
        means.append(out["step_mean"][:, -1])
        log_vars.append(out["step_log_var"][:, -1])
        if h < future_controls.shape[1]:
            last = tokens[:, -1, :n_obs]
            change = out["obs_mean"][:, -1] * y_std + y_mean
            nxt = (last + change) if scaler.delta else change
            controls = future_controls[:, h] if derive is None else derive.torch(nxt, future_controls[:, h])
            tokens = torch.cat([tokens, torch.cat([nxt, controls], dim=1)[:, None]], dim=1)
    if baseline is not None:
        return torch.stack(means, dim=1), torch.stack(log_vars, dim=1), torch.stack(kphys, dim=1)
    return torch.stack(means, dim=1), torch.stack(log_vars, dim=1)


def window_unroll(net, scalers, past, future_controls, n_step, derive=None, baseline=None):
    """Roll a window model out from ``past`` (B, W, n_ctrl + n_obs), unscaled rows with the controls first, under
    ``future_controls`` (B, H, n_ctrl), unscaled. Returns the standardised predictions (B, H+1, n_targets): at horizon
    h the step targets of step t0-1+h and the observables of step t0+h. With ``baseline`` also k_phys (B, H+1) of
    each step's row."""
    import torch

    device = past.device
    p_mean, p_std = _t(scalers.past.mean, device), _t(scalers.past.std, device)
    t_mean, t_std = _t(scalers.target_mean, device), _t(scalers.target_std, device)
    empty = torch.zeros(past.shape[0], 0, 0, device=device)
    outputs, kphys = [], []
    n_ctrl = future_controls.shape[-1]
    for h in range(future_controls.shape[1] + 1):
        if baseline is not None:
            kphys.append(baseline.torch(past[:, -1, :n_ctrl]))
        out = net((past - p_mean) / p_std, empty)[:, 0]
        outputs.append(out)
        if h < future_controls.shape[1]:
            observed = out[:, n_step:] * t_std[n_step:] + t_mean[n_step:]
            controls = future_controls[:, h] if derive is None else derive.torch(observed, future_controls[:, h])
            row = torch.cat([controls, observed], dim=1)
            past = torch.cat([past[:, 1:], row[:, None]], dim=1)
    if baseline is not None:
        return torch.stack(outputs, dim=1), torch.stack(kphys, dim=1)
    return torch.stack(outputs, dim=1)


def rollout_starts(sequences, horizon, stride=1, first=8, context=None):
    """(sequence index, t0) pairs whose rollout reaches at least one own step: t0 >= first (and >= context when
    given), t0 - 1 + horizon < len, t0 - 1 + horizon >= first_own_row."""
    starts = []
    for b, seq in enumerate(sequences):
        low = max(first, context or 0, 1)
        for t0 in range(low, len(seq.frame) - horizon, stride):
            if t0 - 1 + horizon >= seq.first_own_row:
                starts.append((b, t0))
    return starts
