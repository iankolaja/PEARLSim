"""Per-sequence rollout k errors of trained forecasters (train_forecaster.py outputs), with reference baselines.

    python scripts/ml/evaluate_forecaster.py RUN_DIR [RUN_DIR ...] [--split test] [--horizons 0 5 10] [--out FILE]

Rebuilds the data exactly as the run did (its saved config, derived controls and mesh PCAs) and rolls the model
out from every ``stride``-th step as in training (``train_forecaster.rollout_k_errors``), keeping the errors per
sequence. Baselines over the same (sequence, start, horizon) samples:

* ``k=1``: k = 1 throughout (a critical-core guess);
* ``train_mean``: the training families' mean k;
* ``oracle_last_k``: the true k of the step before the forecast's first step (t0-2), carried forward. k is not
  measured in operation, so this uses information the model does not have: a reference, not a competitor.

Prints a table per run and writes JSON (``--out``, default RUN_DIR/evaluation_<split>.json).
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
sys.path.insert(0, HERE)

from pearlsim.ml.forecaster import TokenScaler, build_model, rollout  # noqa: E402
from train_forecaster import prepare  # noqa: E402


def load_run(run_dir):
    import torch

    results = json.load(open(os.path.join(run_dir, "results.json")))
    saved = torch.load(os.path.join(run_dir, "model.pt"), map_location="cpu", weights_only=False)
    c = saved["config"]
    scaler = TokenScaler(**saved["scaler"])
    model = build_model(len(saved["obs"]) + len(saved["ctrl"]), len(saved["obs"]), len(saved["step"]), c["d_model"],
                        c["heads"], c["layers"], max(c["chunk"], 8), c["dropout"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    pcas = pickle.load(open(os.path.join(run_dir, "pca.pkl"), "rb"))
    return results, saved, scaler, model, pcas


def sequences_of(results, pcas, split):
    """(split sequences, fit sequences, derive) exactly as the run prepared them (train_forecaster.prepare, whose
    refitted mesh PCAs must equal the run's)."""
    data = prepare(results["config"])
    for prefix, pca in pcas.items():
        if not np.allclose(pca.pca.components_, data["pcas"][prefix].pca.components_, atol=1e-8):
            raise SystemExit(f"the {prefix} PCA refitted on the data differs from the run's: different data")
    return data["by_split"][split], data["by_split"]["fit"], data["derive"], data["baseline"]


def errors_by_sequence(model, scaler, seqs, obs, ctrl, horizon, stride, context, train_mean, first=8, derive=None,
                       baseline=None):
    """{sequence: {method: [list of |error| pcm per horizon]}} over the samples rollout_k_errors scores."""
    out = {}
    for seq in seqs:
        d, u = seq.frame[obs].to_numpy(np.float32), seq.frame[ctrl].to_numpy(np.float32)
        k = seq.frame["keff_eos"].to_numpy()
        e = {m: [[] for _ in range(horizon + 1)] for m in ("model", "k=1", "train_mean", "oracle_last_k")}
        for t0 in range(max(first, 1), len(d) - horizon, stride):
            if t0 - 1 + horizon < seq.first_own_row:
                continue
            lo = max(0, t0 - context)
            _, steps = rollout(model, scaler, d[lo:t0], u[lo:t0], u[t0:t0 + horizon], with_steps=True,
                               derive=derive, baseline=baseline)
            for h in range(horizon + 1):
                r = t0 - 1 + h
                if r < seq.first_own_row:
                    continue
                e["model"][h].append(1e5 * abs(steps[h, 0] - k[r]))
                e["k=1"][h].append(1e5 * abs(1.0 - k[r]))
                e["train_mean"][h].append(1e5 * abs(train_mean - k[r]))
                e["oracle_last_k"][h].append(1e5 * abs(k[t0 - 2] - k[r]) if t0 >= 2 else np.nan)
        out[seq.name] = e
    return out


def summarise(errors, horizons):
    rows = {}
    for name, e in errors.items():
        rows[name] = {m: [float(np.nanmean(v[h])) if v[h] else None for h in horizons] for m, v in e.items()}
        rows[name]["n_starts"] = len(e["model"][horizons[-1]])
    pooled = {m: [float(np.nanmean(np.concatenate([e[m][h] for e in errors.values() if e[m][h]])))
                  for h in horizons] for m in ("model", "k=1", "train_mean", "oracle_last_k")}
    return rows, pooled


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--split", default="test", choices=["test", "validation"])
    parser.add_argument("--horizons", type=int, nargs="+", default=[0, 5, 10])
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    cache = {}
    for run_dir in args.runs:
        results, saved, scaler, model, pcas = load_run(run_dir)
        a = results["args"]
        key = json.dumps(results["config"], sort_keys=True, default=str)
        if key not in cache:  # the PCA differs per run only through the fit data, which the config fixes
            cache[key] = sequences_of(results, pcas, args.split)
        seqs, fit, derive, baseline = cache[key]
        train_mean = float(np.mean(np.concatenate([s.own_frame()["keff_eos"].to_numpy() for s in fit])))
        horizon = max(args.horizons)
        errors = errors_by_sequence(model, scaler, seqs, saved["obs"], saved["ctrl"], horizon, a["stride"],
                                    a["chunk"], train_mean, derive=derive, baseline=baseline)
        rows, pooled = summarise(errors, args.horizons)
        print(f"\n== {run_dir} ({args.split}; mean |k error| pcm at horizons {args.horizons})")
        print(f"{'sequence':30s} {'starts':>6s}  {'model':>20s}  {'oracle last k':>20s}  {'k=1':>20s}")
        fmt = lambda v: " ".join(f"{x:6.0f}" if x is not None else "     -" for x in v)  # noqa: E731
        for name, r in rows.items():
            print(f"{name:30s} {r['n_starts']:6d}  {fmt(r['model']):>20s}  {fmt(r['oracle_last_k']):>20s}  "
                  f"{fmt(r['k=1']):>20s}")
        print(f"{'ALL (pooled)':30s} {'':6s}  {fmt(pooled['model']):>20s}  {fmt(pooled['oracle_last_k']):>20s}  "
              f"{fmt(pooled['k=1']):>20s}   train-mean k ({train_mean:.4f}): {fmt(pooled['train_mean'])}")
        out = args.out or os.path.join(run_dir, f"evaluation_{args.split}.json")
        with open(out, "w") as f:
            json.dump({"split": args.split, "horizons": args.horizons, "per_sequence": rows, "pooled": pooled,
                       "train_mean_k": train_mean}, f, indent=1)


if __name__ == "__main__":
    main()
