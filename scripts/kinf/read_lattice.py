"""Table of the k-infinity lattice runs (scripts/kinf/build_lattice.py): one row per run and depletion step.

    python scripts/kinf/read_lattice.py RUN_DIR [RUN_DIR ...] --out kinf_table.csv

Per step: k-infinity (ANA_KEFF, with periodic boundaries k_eff = k-infinity) and its absolute 1-sigma, the burnup
(MWd/kgU, Serpent's BURNUP) and FIMA in percent, computed as the core's records compute it
(``get_fima.get_fima``): 100 x (initial - current heavy-metal atom density) / initial, with the heavy metal summed
over the actinides (Z >= 89) of the fuel material in the depletion output (``set inventory all``). Run parameters
(fuel share, power per fuel pebble, temperatures) come from each run's lattice.json.
"""

import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

FIRST_ACTINIDE_Z = 89  # as pearlsim.get_fima


def res_values(text, name):
    """Every occurrence of a _res.m entry (one per transport, in order), as arrays."""
    pattern = re.compile(rf"^{name}\s+\(idx, \[1:\s*\d+\]\)\s*=\s*\[([^\]]*)\]", re.M)
    return [np.array(m.group(1).split(), dtype=float) for m in pattern.finditer(text)]


def dep_matrix(text, name):
    """A _dep.m matrix (rows = nuclides, columns = steps) or vector."""
    m = re.search(rf"^{name}\s*=\s*\[(.*?)\];", text, re.M | re.S)
    if m is None:
        raise KeyError(name)
    rows = [line.split("%")[0].split() for line in m.group(1).strip().split("\n")]  # rows end in a % comment
    rows = [r for r in rows if r]
    return np.array(rows, dtype=float)


def read_run(run_dir, material="fuel20_lattice"):
    params = json.load(open(os.path.join(run_dir, "lattice.json")))
    res = open(os.path.join(run_dir, "lattice.serpent_res.m")).read()
    keff = res_values(res, "ANA_KEFF")
    burnup = res_values(res, "BURNUP")
    dep = open(os.path.join(run_dir, "lattice.serpent_dep.m")).read()
    zai = dep_matrix(dep, "ZAI").ravel().astype(int)
    adens = dep_matrix(dep, f"MAT_{material}_ADENS")
    actinide = (zai // 10000) >= FIRST_ACTINIDE_Z
    if not actinide.any():
        raise SystemExit(f"{run_dir}: no actinides in the depletion output (needs set inventory all)")
    hm = adens[actinide].sum(axis=0)
    fima = 100 * (hm[0] - hm) / hm[0]
    steps = min(len(keff), len(fima))
    rows = []
    for i in range(steps):
        rows.append({"run": os.path.basename(os.path.normpath(run_dir)), "step": i,
                     "fuel_share": params["fuel_share"], "power_per_pebble_W": params["power_per_pebble_W"],
                     "q": params["q"], "T_kernel": params["conditions"]["kernel"],
                     "T_salt": params["conditions"]["salt"], "burnup_MWd_kgU": burnup[i][0] if i < len(burnup) else np.nan,
                     "fima_percent": fima[i], "kinf": keff[i][0], "kinf_sigma": keff[i][0] * keff[i][1]})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    rows, missing = [], []
    for run_dir in args.runs:
        if not os.path.isfile(os.path.join(run_dir, "done")):
            missing.append(run_dir)
            continue
        rows += read_run(run_dir)
    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    print(f"{len(table)} rows from {len(args.runs) - len(missing)} runs; not finished: {len(missing)}", file=sys.stderr)


if __name__ == "__main__":
    main()
