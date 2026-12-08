"""v1-style window model on the same data, inputs and targets as train_forecaster.py, scored with the same rollouts.

    python scripts/ml/train_window_model.py OUT_DIR --config experiments/v2_round1.yaml [--epochs 500]

v1's recipe with the corrected alignment (review #3): a window of the last 8 steps, each row the step's controls,
derived controls and discharge observables, predicts that step's k and power/flux PCA scores and the next step's
observables. LSTM (256, 128) with a 64-unit head, MSE on standardised targets, inputs perturbed with the paper's
measurement noise every epoch, early stopping on the validation loss (patience 25). Data, columns and PCAs come from
``train_forecaster.prepare``, so both model kinds see the same thing.

Rollout (``rollout_training.window_unroll``): the predicted next observables are appended with the next step's
planned controls and the window slides on, as the transformer feeds its predictions back. Scored like
``evaluate_forecaster``: rollouts from every ``--stride``-th step, horizons 0..``--horizon``, own steps only, with the
same baselines. Training restarts from scratch if the job is preempted (it takes minutes).

Writes OUT_DIR/results.json, model.pt (weights, scalers, columns) and evaluation_{validation,test}.json.
"""

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
sys.path.insert(0, HERE)

from evaluate_forecaster import summarise  # noqa: E402
from train_forecaster import prepare  # noqa: E402

from pearlsim.ml import experiment, features, train  # noqa: E402
from pearlsim.ml.rollout_training import window_unroll  # noqa: E402
from pearlsim.ml.windows import TargetSpec, make_windows  # noqa: E402

WINDOW = 8


def windows_of(sequences, ctrl, obs, step):
    targets = [TargetSpec(c) for c in step] + [TargetSpec(c, "next") for c in obs]
    return make_windows(sequences, ctrl + obs, targets, window=WINDOW, horizon=0, control_columns=[])


def build(n_features, n_targets, dropout=0.1):
    from pearlsim.ml.models import SequenceRegressor

    return SequenceRegressor(n_features, 0, n_targets, horizon=0, encoder="lstm", head_hidden=(64,), window=WINDOW,
                             sizes=(256, 128), dropout=dropout)


def rollout_errors(net, scalers, sequences, ctrl, obs, n_step, horizon, stride, train_mean, first=WINDOW,
                   derive=None, baseline=None):
    """{sequence: {method: [|error| pcm list per horizon]}} as evaluate_forecaster.errors_by_sequence."""
    import torch

    device = next(net.parameters()).device
    net.eval()
    out = {}
    for seq in sequences:
        rows = seq.frame[ctrl + obs].to_numpy(np.float32)
        u = seq.frame[ctrl].to_numpy(np.float32)
        k = seq.frame["keff_eos"].to_numpy()
        starts = [t0 for t0 in range(max(first, 1), len(rows) - horizon, stride) if t0 - 1 + horizon >= seq.first_own_row]
        e = {m: [[] for _ in range(horizon + 1)] for m in ("model", "k=1", "train_mean", "oracle_last_k")}
        if starts:
            past = torch.as_tensor(np.stack([rows[t0 - WINDOW:t0] for t0 in starts]), device=device)
            fut = torch.as_tensor(np.stack([u[t0:t0 + horizon] for t0 in starts]), device=device)
            with torch.no_grad():
                out = window_unroll(net, scalers, past, fut, n_step, derive, baseline)
            pred = (out[0] if baseline is not None else out).cpu().numpy()
            k_pred = pred[:, :, 0] * scalers.target_std[0] + scalers.target_mean[0]
            if baseline is not None:  # the first target is k - k_phys
                k_pred = k_pred + out[1].cpu().numpy()
            for i, t0 in enumerate(starts):
                for h in range(horizon + 1):
                    r = t0 - 1 + h
                    if r < seq.first_own_row:
                        continue
                    e["model"][h].append(1e5 * abs(k_pred[i, h] - k[r]))
                    e["k=1"][h].append(1e5 * abs(1.0 - k[r]))
                    e["train_mean"][h].append(1e5 * abs(train_mean - k[r]))
                    e["oracle_last_k"][h].append(1e5 * abs(k[t0 - 2] - k[r]) if t0 >= 2 else np.nan)
        out[seq.name] = e
    return out


def report(errors, horizons, train_mean, split, path):
    rows, pooled = summarise(errors, horizons)
    keep = {n: v for n, v in rows.items() if n != "X_fuel_surge"}
    weight = sum(v["n_starts"] for v in keep.values()) or 1
    without = [sum(v["model"][i] * v["n_starts"] for v in keep.values()) / weight for i in range(len(horizons))]
    print(f"\n{split}: mean |k error| pcm at horizons {horizons}")
    for name, r in rows.items():
        print(f"  {name:30s} {r['n_starts']:4d}  model {[round(x) for x in r['model']]}")
    print(f"  pooled model {[round(x) for x in pooled['model']]}; without X_fuel_surge {[round(x) for x in without]}")
    with open(path, "w") as f:
        json.dump({"split": split, "horizons": horizons, "per_sequence": rows, "pooled": pooled,
                   "train_mean_k": train_mean}, f, indent=1)
    return pooled


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out")
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--horizons", type=int, nargs="+", default=[0, 5, 10])
    parser.add_argument("--max-sequences", type=int, default=None)
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    start = time.time()
    import torch

    cfg = experiment.load_config(args.config)
    data = prepare(cfg, args.max_sequences)
    obs, ctrl, step = data["obs"], data["ctrl"], data["step"]
    fit_s, val_s, test_s = (data["by_split"][k] for k in ("fit", "validation", "test"))
    fit_w, val_w, test_w = (windows_of(s, ctrl, obs, step) for s in (fit_s, val_s, test_s))
    print(f"windows: fit {len(fit_w)}, validation {len(val_w)}, test {len(test_w)}", flush=True)
    net = build(len(ctrl) + len(obs), len(step) + len(obs))
    tcfg = train.TrainConfig(learning_rate=0.01, batch_size=1024, max_epochs=args.epochs, patience=25,
                             weight_decay=1e-5, seed=args.seed, device=args.device)
    net, scalers, history = train.fit(net, fit_w, val_w, tcfg, noise=features.NoiseModel(),
                                      log=lambda m: print(m, flush=True))
    torch.save({"state_dict": net.state_dict(), "obs": obs, "ctrl": ctrl, "step": step, "window": WINDOW},
               os.path.join(args.out, "model.pt"))
    with open(os.path.join(args.out, "scalers.pkl"), "wb") as f:
        pickle.dump(scalers, f)
    with open(os.path.join(args.out, "pca.pkl"), "wb") as f:
        pickle.dump(data["pcas"], f)
    train_mean = float(np.mean(np.concatenate([s.own_frame()["keff_eos"].to_numpy() for s in fit_s])))
    one_step = train.predict(net, scalers, test_w)[:, 0, 0]
    available = test_w.mask[:, 0, 0]
    err = 1e5 * np.abs(one_step - test_w.targets[:, 0, 0])[available]
    keep = (test_w.sequence != "X_fuel_surge")[available]
    pooled = {}
    for split, seqs in (("validation", val_s), ("test", test_s)):
        errors = rollout_errors(net, scalers, seqs, ctrl, obs, len(step), max(args.horizons), args.stride, train_mean,
                                derive=data["derive"], baseline=data["baseline"])
        pooled[split] = report(errors, args.horizons, train_mean, split,
                               os.path.join(args.out, f"evaluation_{split}.json"))
    results = {"args": vars(args), "config": cfg, "columns": {"inputs": ctrl + obs, "step": step, "next": obs},
               "split": {"fit": data["fit_fams"], "validation": data["val_fams"], "test": data["test_fams"]},
               "history": history, "seconds": time.time() - start,
               "test_one_step_k_mae_pcm": {"all": float(err.mean()), "without_X_fuel_surge": float(err[keep].mean())},
               "rollout_pooled": pooled}
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=1, default=str)
    print(f"test one-step k MAE: all {err.mean():.0f}, without X_fuel_surge {err[keep].mean():.0f} pcm", flush=True)


if __name__ == "__main__":
    main()
