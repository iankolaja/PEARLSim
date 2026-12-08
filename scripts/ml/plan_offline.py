"""Offline check of the phase-2 planner (pearlsim.ml.planner) on recorded round-1 states, no Serpent runs.

    python scripts/ml/plan_offline.py MODEL_DIR --states R04_medium_ramp:30,100,125,150 X_test_trunk:100
        [--lams 0 1e4 1e5 1e6] [--sigmas 2]

For each state (sequence, last known step t) and each lambda: the plan the planner chooses (power, fuel and rod rates
per step), its forecast reactivity MSE and end-of-horizon gap to full power and fuel, and how many plans passed the
prompt-critical filter (beta_eff from the step's Serpent output, mean of the replicas). For comparison: what the
sequence actually did over the next 10 steps (its rates), the forecast for those actual controls, and the k that
Serpent then measured. MODEL_DIR is a train_forecaster/finetune_rollout output (transformer).
"""

import argparse
import glob
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
sys.path.insert(0, HERE)

from finetune_rollout import load_stage1  # noqa: E402
from train_forecaster import prepare  # noqa: E402

from pearlsim.ml import planner  # noqa: E402

RUNS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "runs", "v2_round1")


def beta_eff(sequence, step):
    values = []
    for path in glob.glob(os.path.join(RUNS, sequence, f"gFHR_equilibrium_{step}_r*.serpent_res.m")):
        m = re.search(r"^ADJ_NAUCHI_BETA_EFF\s+\(idx, \[1:\s*\d+\]\)\s*=\s*\[\s*(\S+)", open(path).read(), re.M)
        if m:
            values.append(float(m.group(1)))
    return float(np.mean(values)) if values else 0.006


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model")
    parser.add_argument("--states", nargs="+", required=True, help="SEQUENCE:STEP,STEP,...")
    parser.add_argument("--lams", type=float, nargs="+", default=[0.0, 1e4, 1e5, 1e6])
    parser.add_argument("--sigmas", type=float, default=2.0)
    args = parser.parse_args(argv)
    results, saved, model, scaler, _ = load_stage1(args.model, "transformer", "cpu")
    model.eval()
    data = prepare(results["config"])
    sequences = {s.name: s for split in data["by_split"].values() for s in split}
    obs, ctrl, derive, baseline = saved["obs"], saved["ctrl"], data["derive"], data["baseline"]
    grid = planner.PlanGrid()
    plans = grid.plans()
    H, context = grid.horizon, results["args"]["chunk"] - grid.horizon
    i_power, i_fuel = ctrl.index("power"), ctrl.index("graphite_insertion_fraction")
    for spec in args.states:
        name, steps = spec.split(":")
        seq = sequences[name]
        frame = seq.frame
        for step in map(int, steps.split(",")):
            i = int(np.flatnonzero(frame["step"].to_numpy() == step)[0])
            history = frame.iloc[: i + 1]
            tokens = np.concatenate([history[obs].to_numpy(np.float32), history[ctrl].to_numpy(np.float32)], axis=1)
            start = time.time()
            controls = planner.future_controls(history, plans, H, planner.add_derived_frame, ctrl)
            k_mean, k_sd = planner.forecast(model, scaler, tokens[-context:], controls, len(obs), derive,
                                            baseline=baseline)
            seconds = time.time() - start
            end_power = controls[:, -1, i_power] / planner.NOMINAL_POWER
            end_fuel = 1 - controls[:, -1, i_fuel]
            beta = beta_eff(name, step)
            actual_rows = frame.iloc[i + 1: i + 1 + H]
            actual = np.array([[np.diff(np.r_[history["power"].iloc[-1], actual_rows["power"]]).mean() / planner.NOMINAL_POWER,
                                np.diff(np.r_[1 - history["graphite_insertion_fraction"].iloc[-1],
                                              1 - actual_rows["graphite_insertion_fraction"]]).mean(),
                                np.diff(np.r_[history["control_rod_position"].iloc[-1],
                                              actual_rows["control_rod_position"]]).mean()]])
            a_ctrl = actual_rows[ctrl].to_numpy(np.float32)[None]
            a_mean, _ = planner.forecast(model, scaler, tokens[-context:], a_ctrl, len(obs), derive, baseline=baseline)
            measured = actual_rows["keff_eos"].to_numpy()
            rho = lambda k: 1e5 * (k - 1) / k  # noqa: E731
            print(f"\n== {name} after step {step}: P {history['power'].iloc[-1] / planner.NOMINAL_POWER:.3f}, "
                  f"fuel {1 - history['graphite_insertion_fraction'].iloc[-1]:.3f}, rod "
                  f"{history['control_rod_position'].iloc[-1]:.0f} cm, k {history['keff_eos'].iloc[-1]:.4f}, "
                  f"beta_eff {1e5 * beta:.0f} pcm; {len(plans)} plans forecast in {seconds:.1f} s")
            print(f"   actual next {H}: rates P {actual[0, 0]:+.4f} fuel {actual[0, 1]:+.4f} rod {actual[0, 2]:+.1f} cm/step; "
                  f"forecast rho RMS {np.sqrt((rho(a_mean) ** 2).mean()):.0f} pcm, measured rho RMS "
                  f"{np.sqrt((rho(measured) ** 2).mean()):.0f} pcm (measured k {measured.min():.3f}-{measured.max():.3f})")
            for lam in args.lams:
                n, d = planner.choose(k_mean, k_sd, plans, end_power, end_fuel, beta, lam, args.sigmas)
                p = plans[n]
                print(f"   lambda {lam:8.0e}: rates P {p[0]:+.4f} fuel {p[1]:+.4f} rod {p[2]:+.1f} | forecast rho RMS "
                      f"{np.sqrt(d['mse_pcm2'][n]):5.0f} pcm, k {k_mean[n].min():.3f}-{k_mean[n].max():.3f}, end gap "
                      f"{d['gap'][n]:.3f} | safe plans {d['safe'].sum()}/{len(plans)}")


if __name__ == "__main__":
    main()
