"""Steering planner for phase 2 (docs/phase2_steering_plan.md): choose the next step's controls by forecasting a grid
of constant-rate plans with the forecaster.

Each plan changes power (fraction of nominal), fuel insertion fraction and rod position by a constant amount per step
for ``horizon`` steps (clipped to their ranges; the discharge threshold and step length stay as they are). Every
plan's future control rows, the derived ones included (power per fuel pebble, rod worth, fuel share), are computed
with the same feature functions as the training data, on the history followed by the plan; the k-infinity feature is
recomputed inside the rollout from the predicted burnup (``kinf.KinfDerive``).

Selection: plans whose forecast k plus ``sigmas`` x its predicted standard deviation reaches 1 + beta_eff at any step
are dropped (prompt critical); of the rest, the lowest
    J = mean over h of rho_h^2 (pcm^2, rho = (k - 1) / k)  +  lam x [(1 - power fraction) + (1 - fuel insertion)] at the end
wins. If every plan is dropped, the one with the lowest worst-case upper bound is taken.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

NOMINAL_POWER = 280e6
ROD_OUT, ROD_IN = 369.47, 60.0


@dataclass
class PlanGrid:
    # directions (user, 2026-12-08): fuel insertion never decreases, power only increases, rods move both ways
    power_rates: tuple = tuple(np.round(np.arange(0.0, 0.01501, 0.0025), 4))     # fraction of nominal per step
    fuel_rates: tuple = tuple(np.round(np.arange(0.0, 0.01501, 0.0025), 4))      # fuel insertion fraction per step
    rod_rates: tuple = tuple(np.round(np.arange(-10.0, 10.01, 2.5), 2))          # cm per step (+ = withdraw)
    horizon: int = 10

    def plans(self):
        """(n_plans, 3) array of (power, fuel, rod) rates."""
        return np.array([(p, f, r) for p in self.power_rates for f in self.fuel_rates for r in self.rod_rates])


def add_derived_frame(frame):
    """The derived control columns of the training data, on one frame (train_forecaster.add_derived_controls and
    kinf.add_kinf_inputs use the same functions)."""
    from pearlsim.ml import features, kinf

    frame["power_per_fuel_pebble_est"] = features.v1_power_per_fuel_pebble(frame)
    frame["rod_worth_dk"] = features.rod_worth_feature(frame)
    frame[kinf.FUEL_SHARE] = kinf.fuel_share_estimate(frame)
    return frame


def future_controls(history, plans, horizon, add_derived, control_columns):
    """Control rows of every plan, (n_plans, horizon, n_controls), in ``control_columns`` order.

    history: the sequence frame up to the decision (its last row is the last known step); add_derived: the function
    that adds the derived control columns to a frame (as the training data got them). The k-infinity column, if any,
    is filled with the last known value and recomputed in the rollout."""
    last = history.iloc[-1]
    steps = np.arange(1, horizon + 1)
    out = np.empty((len(plans), horizon, len(control_columns)), np.float32)
    for n, (dp, df, dz) in enumerate(plans):
        rows = pd.DataFrame({
            "power": np.clip(last["power"] / NOMINAL_POWER + dp * steps, 0.0, 1.0) * NOMINAL_POWER,
            "graphite_insertion_fraction": 1 - np.clip((1 - last["graphite_insertion_fraction"]) + df * steps, 0.0, 1.0),
            "control_rod_position": np.clip(last["control_rod_position"] + dz * steps, ROD_IN, ROD_OUT),
            "burnup_step": last["burnup_step"], "fima_discharge_threshold": last["fima_discharge_threshold"]})
        frame = add_derived(pd.concat([history[rows.columns], rows], ignore_index=True))
        for column in control_columns:
            if column not in frame:
                frame[column] = last[column]  # filled in the rollout (k-infinity)
        out[n] = frame[control_columns].to_numpy(np.float32)[-horizon:]
    return out


def forecast(model, scaler, context_tokens, controls, n_obs, derive=None, batch=512, baseline=None):
    """k mean and standard deviation (n_plans, horizon) of the planned steps for every plan, from one context
    (L, n_tokens) ending at the last known step (the rollout's horizon 0, that known step, is dropped)."""
    import torch

    from pearlsim.ml.rollout_training import transformer_unroll

    means, sds = [], []
    with torch.no_grad():
        for start in range(0, len(controls), batch):
            fut = torch.as_tensor(controls[start:start + batch])
            ctx = torch.as_tensor(np.repeat(context_tokens[None], len(fut), 0))
            out = transformer_unroll(model, scaler, ctx, fut, n_obs, derive, baseline)
            mean, log_var = out[0], out[1]
            k = scaler.unscale_z(mean.numpy())[..., 0]
            if baseline is not None:  # the model predicts k - k_phys
                k = k + out[2].numpy()
            means.append(k)
            sds.append(np.exp(0.5 * log_var[..., 0].numpy()) * scaler.z_std[0])
    return np.concatenate(means)[:, 1:], np.concatenate(sds)[:, 1:]


def choose(k_mean, k_sd, plans, end_power, end_fuel, beta_eff, lam, sigmas=2.0):
    """Index of the chosen plan and per-plan diagnostics (see the module docstring)."""
    rho_pcm = 1e5 * (k_mean - 1) / k_mean
    mse = (rho_pcm ** 2).mean(axis=1)
    gap = (1 - end_power) + (1 - end_fuel)
    upper = (k_mean + sigmas * k_sd).max(axis=1)
    safe = upper < 1 + beta_eff
    score = mse + lam * gap
    if safe.any():
        index = int(np.argmin(np.where(safe, score, np.inf)))
    else:
        index = int(np.argmin(upper))
    return index, {"mse_pcm2": mse, "gap": gap, "upper_k": upper, "safe": safe, "score": score}
