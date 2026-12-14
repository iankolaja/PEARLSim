"""Does a trained forecaster respond to each control with the right sign and size? Two checks, no Serpent runs.

    python scripts/ml/sign_check.py MODEL_DIR [MODEL_DIR ...] [--states R04_medium_ramp:30,100]
        [--forks test|all|none] [--out table.csv]

1. Perturbations from recorded states (SEQUENCE:STEP): forecast k over 10 steps for the actual next controls held
   at their last values, and for one change made at once and then held: power +0.15 of nominal (-0.15 at full power),
   rods 60 cm out (60 cm in when fully out) and fuel insertion +0.05. Prints the change in k against holding, at
   horizons 1, 5 and 10. Expected signs: power up lowers k, rods out and fuel up raise it.
2. Single-control forks (runs/v2_round1/design_decorr.py): from the state at the fork, forecast k for the fork's
   controls and for the parent's controls over the same steps; the difference against what Serpent measured
   (fork k minus parent k). Prints, per horizon, the sign agreement and the slope and correlation of predicted on
   measured; with --out, one row per fork and horizon.

Several MODEL_DIRs (seeds) are averaged: the forecasts are the seeds' mean.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
sys.path.insert(0, HERE)

from finetune_rollout import load_stage1  # noqa: E402
from train_forecaster import prepare  # noqa: E402

from pearlsim.ml import planner  # noqa: E402

H = 10
HORIZONS = (1, 5, 10)


def load_models(paths):
    models = []
    for path in paths:
        results, saved, model, scaler, _ = load_stage1(path, "transformer", "cpu")
        model.eval()
        models.append((results, saved, model, scaler))
    return models


def forecast_mean(models, data, history, controls):
    """Seed-mean forecast k (n_plans, n_steps) from the history frame for control arrays (n_plans, n_steps, n_ctrl)."""
    out = []
    for results, saved, model, scaler in models:
        obs, ctrl = saved["obs"], saved["ctrl"]
        context = results["args"]["chunk"] - H
        tokens = np.concatenate([history[obs].to_numpy(np.float32), history[ctrl].to_numpy(np.float32)], axis=1)
        k, _ = planner.forecast(model, scaler, tokens[-context:], controls, len(obs), data["derive"],
                                baseline=data["baseline"])
        out.append(k)
    return np.mean(out, axis=0)


def held_controls(history, changes, ctrl):
    """Control rows for H steps: the last row's controls with ``changes`` ({column: new value}) applied, held."""
    last = history.iloc[-1]
    rows = pd.DataFrame({c: [last[c]] * H for c in
                         ("power", "graphite_insertion_fraction", "control_rod_position", "burnup_step",
                          "fima_discharge_threshold")})
    for column, value in changes.items():
        rows[column] = value
    frame = planner.add_derived_frame(pd.concat([history[rows.columns], rows], ignore_index=True))
    for column in ctrl:
        if column not in frame:
            frame[column] = last[column]
    return frame[ctrl].to_numpy(np.float32)[-H:]


def perturbations(models, data, sequences, states):
    ctrl = models[0][1]["ctrl"]
    print("== perturbations from recorded states: change in forecast k (pcm) against holding the controls")
    for spec in states:
        name, steps = spec.split(":")
        frame = sequences[name].frame
        for step in map(int, steps.split(",")):
            i = int(np.flatnonzero(frame["step"].to_numpy() == step)[0])
            history = frame.iloc[: i + 1]
            last = history.iloc[-1]
            p = last["power"] / planner.NOMINAL_POWER
            z = last["control_rod_position"]
            fuel = 1 - last["graphite_insertion_fraction"]
            dp = 0.15 if p <= 0.85 else -0.15
            dz = 60.0 if z <= planner.ROD_OUT - 60 else -60.0
            cases = {"hold": {},
                     f"power {dp:+.2f}": {"power": (p + dp) * planner.NOMINAL_POWER},
                     f"rods {dz:+.0f} cm": {"control_rod_position": z + dz},
                     "fuel +0.05": {"graphite_insertion_fraction": 1 - min(1.0, fuel + 0.05)}}
            controls = np.stack([held_controls(history, c, ctrl) for c in cases.values()])
            k = forecast_mean(models, data, history, controls)
            print(f"{name} after step {step} (P {p:.2f}, rod {z:.0f} cm, fuel {fuel:.2f}, k {last['keff_eos']:.4f}):")
            for n, label in enumerate(cases):
                if label == "hold":
                    continue
                d = 1e5 * (k[n] - k[0])
                expect = {"power": -np.sign(dp), "rods": np.sign(dz), "fuel": 1.0}[label.split()[0]]
                ok = "ok" if np.sign(d[H - 1]) == expect else "WRONG SIGN"
                print(f"   {label:14s} h1 {d[0]:+7.0f}  h5 {d[4]:+7.0f}  h10 {d[9]:+7.0f} pcm   {ok}")


def fork_check(models, data, sequences, which, out_path):
    import json

    design = json.load(open(os.path.join(HERE, "..", "..", "..", "runs", "v2_round1", "design_decorr.json")))
    branches = design["branches"]
    ctrl = models[0][1]["ctrl"]
    rows = []
    for name, b in branches.items():
        if which == "test" and b["split"] != "test":
            continue
        if name not in sequences or b["parent"] not in sequences:
            continue
        seq, par = sequences[name], sequences[b["parent"]].frame
        fork, n = b["fork"], min(H, b["steps"])
        history = seq.frame.iloc[: seq.first_own_row]
        own = seq.frame.iloc[seq.first_own_row: seq.first_own_row + n]
        prow = par[par["step"].isin(own["step"])]
        if len(prow) < n or history["step"].iloc[-1] != fork:
            continue
        controls = np.stack([own[ctrl].to_numpy(np.float32), prow[ctrl].to_numpy(np.float32)])
        if n < H:  # pad to the forecast length with the last row (unused)
            controls = np.concatenate([controls, np.repeat(controls[:, -1:], H - n, 1)], 1)
        k = forecast_mean(models, data, history, controls)
        for h in HORIZONS:
            if h > n:
                continue
            rows.append({"fork": name, "split": b["split"], "move": name.split("_", 3)[-1], "h": h,
                         "predicted_pcm": 1e5 * (k[0, h - 1] - k[1, h - 1]),
                         "measured_pcm": 1e5 * (own["keff_eos"].iloc[h - 1] - prow["keff_eos"].iloc[h - 1])})
    table = pd.DataFrame(rows)
    print(f"\n== forks ({which}): forecast against measured fork-minus-parent k, {table.fork.nunique()} forks")
    for h, g in table.groupby("h"):
        big = g[g.measured_pcm.abs() > 200]
        agree = (np.sign(big.predicted_pcm) == np.sign(big.measured_pcm)).mean()
        slope = np.polyfit(g.measured_pcm, g.predicted_pcm, 1)[0]
        corr = np.corrcoef(g.measured_pcm, g.predicted_pcm)[0, 1]
        mae = (g.predicted_pcm - g.measured_pcm).abs().mean()
        print(f"   h{h:<2d}: sign agrees {agree:.0%} of {len(big)} with |measured| > 200 pcm; slope {slope:.2f}, "
              f"correlation {corr:.2f}, MAE {mae:.0f} pcm")
    if out_path:
        table.to_csv(out_path, index=False)
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("models", nargs="+")
    parser.add_argument("--states", nargs="*", default=["R04_medium_ramp:30,100"])
    parser.add_argument("--forks", choices=["test", "all", "none"], default="test")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    models = load_models(args.models)
    data = prepare(models[0][0]["config"])
    sequences = {s.name: s for split in data["by_split"].values() for s in split}
    if args.states:
        perturbations(models, data, sequences, args.states)
    if args.forks != "none":
        fork_check(models, data, sequences, args.forks, args.out)


if __name__ == "__main__":
    main()
