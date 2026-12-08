"""Infinite-lattice depletion deck for the k-infinity feature (plan "k-infinity lattice feature", 2026-12-02).

    python scripts/kinf/build_lattice.py OUT_DIR --fuel-share 0.55 --power-per-pebble 1100 [--cells 7]
        [--assign-seed 1] [--pop 20000 200 20] [--transport-only]

Geometry: a fixed face-centred cubic (FCC) lattice of pebbles at the core packing fraction (0.599: 250,131 pebbles
of radius 2 cm in the bed cylinder of radius 120 cm and height 309.47 cm), ``4 cells^3`` pebbles (7 cells: 1,372)
in a cube with periodic boundaries (``set bc 3``, docs/serpent/geometry.md section 7). Every position is listed
individually in the ``pbed`` file (cards_reference.md ``pbed``); no lattice at this packing fits whole pebbles in a
cube, so a pebble crossing a face is listed again shifted by the cube side, and the clipped parts tile the infinite
lattice. (A gFHR study with HxF also used an FCC pebble lattice at 59.88%, arXiv 2510.08835.) A random subset of the
positions holds solid graphite pebbles, the rest copies of one fuel pebble definition: one burnable material, so
all fuel has the same burnup. The assignment is nested: a fixed seeded permutation, of which the first
round((1 - fuel share) N) positions are graphite; copies take their original's type.

Materials come from PEARLSim's own deck code in the frozen version (``nuclear_data.render_template``,
``material.Material.write_input``, ``thermal.core_conditions``), so library, temperatures, S(a,b) cards, Li-6
content and pebble-core density are those of the v2 core decks. Temperatures are those of a core with the same
fuel share f and power per fuel pebble P: q = P / (280 MW / 250,131), core power fraction x = q f. Power: one
constant total for the cell, P x fuel pebbles (Serpent shares it among the fuel by flux, so P is the cell-average
power per fuel pebble, as the time series' power_per_fuel_pebble). Depletion: ``dep butot`` (MWd/kgU, cumulative)
to past 25% FIMA, with every nuclide in the depletion output (``set inventory all``, as the core decks), so FIMA
is computed afterwards from the heavy-metal atom density at each step, as the core's records compute it.

Validation option: ``--arrangement sc`` builds a simple cubic lattice; one pebble centred in its cube (no copies)
and a shifted block whose pebbles all straddle faces must give the same k (checks the periodic copies).

Writes OUT_DIR/lattice.serpent (acelib to be set by the job), lattice_pebbles.csv, trisos/triso1, lattice.json.
"""

import argparse
import json
import math
import os
import shutil
import sys

import numpy as np

WORKSPACE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PEBBLE_RADIUS = 2.0
CORE_PACKING = 250_131 * (4 / 3 * math.pi * PEBBLE_RADIUS ** 3) / (math.pi * 120.0 ** 2 * 309.47)
KERNEL_VOLUME_PER_PEBBLE = 0.36263376  # cm3, core.Core.get_volumes
MODEL_PEBBLES = 250_131                 # the model's pebble count, as simulation.update_conditions passes it
BURNUPS = [0.1, 0.5, 1, 2, 3, 4, 6, 8, 10, 12.5, 15, 20, 25, 30] + list(range(40, 250, 10))  # MWd/kgU, cumulative
KEEP_TEMPLATE_MATERIALS = ("pebgraph", "pebshell", "FLiBe", "FLiBeInC")
FUEL_UNIVERSE, GRAPHITE_UNIVERSE = "ufuel20_lattice", "ugraphpeb"


def lattice_positions(cells, packing, arrangement="fcc", offset=0.0):
    """Pebble centres of ``cells``^3 unit cells in a cube centred at the origin, and the cube side. The unit cell
    edge a follows from the packing fraction (4 pebbles per FCC cell, 1 per simple cubic cell); ``offset`` shifts
    the basis by that fraction of a."""
    basis = (np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]) if arrangement == "fcc"
             else np.zeros((1, 3))) + offset
    a = (len(basis) * (4 / 3 * math.pi * PEBBLE_RADIUS ** 3) / packing) ** (1 / 3)
    nearest = a * (2 ** -0.5 if arrangement == "fcc" else 1.0)
    if nearest < 2 * PEBBLE_RADIUS:
        raise SystemExit(f"packing {packing} is too dense for {arrangement}: pebbles would overlap")
    grid = np.array([[i, j, k] for i in range(cells) for j in range(cells) for k in range(cells)])
    side = cells * a
    return ((grid[:, None, :] + basis[None]).reshape(-1, 3)) * a - side / 2, side


def with_copies(centres, universes, side):
    """Each pebble, plus a copy shifted by the cube side in every direction where it crosses a face."""
    half = side / 2
    rows = []
    for c, u in zip(centres, universes, strict=True):
        shifts = [[0.0] if abs(x) + PEBBLE_RADIUS <= half else [0.0, -side if x > 0 else side] for x in c]
        rows += [(c[0] + dx, c[1] + dy, c[2] + dz, u) for dx in shifts[0] for dy in shifts[1] for dz in shifts[2]]
    return rows


def assign(n, fuel_share, seed):
    """Universe per position: the first round((1 - fuel_share) n) of a seeded permutation are graphite (nested)."""
    order = np.random.default_rng(seed).permutation(n)
    universes = np.full(n, FUEL_UNIVERSE, dtype=object)
    universes[order[: int(round((1 - fuel_share) * n))]] = GRAPHITE_UNIVERSE
    return universes


def template_materials(text):
    """The core template's pebble and salt materials and its therm line (render_template replaces the latter)."""
    head = text.split("%%%%%%%%%%% Static Geometry")[0]
    out, keep = [], False
    for line in head.split("\n"):
        if line.startswith("mat "):
            keep = line.split()[1] in KEEP_TEMPLATE_MATERIALS
        elif line.startswith("therm "):
            out.append(line)
            keep = False
            continue
        elif not line.strip() or line.startswith("%"):
            keep = False
        if keep:
            out.append(line)
    return "\n".join(out) + "\n"


def conditions_for(fuel_share, power_per_pebble, thermal):
    """Component temperatures of a core with this fuel share and power per fuel pebble."""
    q = power_per_pebble / (thermal.NOMINAL_POWER / MODEL_PEBBLES)
    x = q * fuel_share
    return thermal.core_conditions(x * thermal.NOMINAL_POWER, fuel_share * MODEL_PEBBLES,
                                   nominal_pebbles=MODEL_PEBBLES), q, x


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out")
    parser.add_argument("--cells", type=int, default=7, help="unit cells per cube side (FCC: 4 cells^3 pebbles)")
    parser.add_argument("--packing", type=float, default=CORE_PACKING)
    parser.add_argument("--arrangement", default="fcc", choices=["fcc", "sc"], help="sc: validation only")
    parser.add_argument("--offset", type=float, default=0.0, help="basis shift, fraction of a unit cell")
    parser.add_argument("--fuel-share", type=float, required=True, help="fraction of pebbles that are fuel")
    parser.add_argument("--power-per-pebble", type=float, required=True, help="W per fuel pebble")
    parser.add_argument("--assign-seed", type=int, default=1)
    parser.add_argument("--pop", type=int, nargs=3, default=[20000, 200, 20])
    parser.add_argument("--serpent-seed", type=int, default=12345)
    parser.add_argument("--transport-only", action="store_true", help="fresh fuel, no depletion (pilot)")
    parser.add_argument("--code", default=os.path.join(WORKSPACE, "frozen", "v2-data"))
    args = parser.parse_args(argv)
    if not 0 < args.fuel_share <= 1 or args.power_per_pebble <= 0:
        raise SystemExit("need 0 < fuel share <= 1 and power per pebble > 0")
    sys.path.insert(0, args.code)
    from pearlsim import thermal
    from pearlsim.material import Material, shared_component_materials
    from pearlsim.nuclear_data import ENDF8_LIB80X, ThermRegistry, render_template

    os.makedirs(os.path.join(args.out, "trisos"), exist_ok=True)
    centres, side = lattice_positions(args.cells, args.packing, args.arrangement, args.offset)
    universes = assign(len(centres), args.fuel_share, args.assign_seed)
    n_fuel = int((universes == FUEL_UNIVERSE).sum())
    rows = with_copies(centres, universes, side)
    with open(os.path.join(args.out, "lattice_pebbles.csv"), "w") as f:
        for x, y, z, u in rows:
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {PEBBLE_RADIUS} {u}\n")

    conditions, q, x = conditions_for(args.fuel_share, args.power_per_pebble, thermal)
    registry = ThermRegistry(ENDF8_LIB80X, conditions)
    marker = "%%PEARLSIM_THERM_CARDS%%"
    deck = render_template(template_materials(open(os.path.join(args.code, "gFHR_template.serpent")).read()),
                           ENDF8_LIB80X, conditions, registry, marker)
    mats = os.path.join(args.code, "materials")
    static = {name: Material(name, os.path.join(mats, f"{name}_gFHR.dat")) for name in ("SiC", "PyC", "buffer", "matrix")}
    deck += "\n%%%%%%%% Fuel and graphite pebbles (PEARLSim material.write_input)\n"
    deck += shared_component_materials(static, ENDF8_LIB80X, conditions, registry)
    fuel = Material(FUEL_UNIVERSE[1:], os.path.join(mats, "fuel20.dat"), rgb=(220, 60, 60))
    deck += fuel.write_input(1, static, 0, volume=n_fuel * KERNEL_VOLUME_PER_PEBBLE, profile=ENDF8_LIB80X,
                             conditions=conditions, registry=registry, never_burn=args.transport_only)
    if n_fuel < len(centres):
        graphite = Material(GRAPHITE_UNIVERSE[1:], os.path.join(mats, "graphpeb.dat"), rgb=(120, 120, 120))
        deck += graphite.write_input(2, static, 0, profile=ENDF8_LIB80X, conditions=conditions, registry=registry)
    deck = deck.replace(marker, registry.cards())
    power = n_fuel * args.power_per_pebble
    depletion = "" if args.transport_only else f"set power {power:.6e}\ndep butot {' '.join(map(str, BURNUPS))}\n"
    deck += f"""
%%%%%%%% Periodic cube (set bc, cube: docs/serpent/geometry.md 7 and surface table; pbed: cards_reference.md)
set bc 3
surf infinite inf
surf pebble_core_outer sph 0 0 0 1.38
surf matrix_outer sph 0 0 0 1.80
surf pebble_outer sph 0 0 0 2.0
surf lattice_box cube 0.0 0.0 0.0 {side / 2:.6f}
cell c_lattice 0 fill u_lattice -lattice_box
cell c_outside 0 outside lattice_box
cell c_flibe u_flibe FLiBeInC -infinite
pbed u_lattice u_flibe "lattice_pebbles.csv"

%%%%%%%% Run settings (as the v2 core decks; depletion: cards_reference.md dep)
{depletion}set pop {args.pop[0]} {args.pop[1]} {args.pop[2]}
set acelib "ACELIB_SET_BY_JOB"
set declib "/global/home/groups/co_nuclear/serpent/xsdata/endf8/endf8.dec"
set nfylib "/global/home/groups/co_nuclear/serpent/xsdata/endf8/endf8.nfy"
set opti 2
set gcu -1
set repro 0
set shbuf 0 0
set ures 1
set inventory all
set seed {args.serpent_seed}
"""
    with open(os.path.join(args.out, "lattice.serpent"), "w") as f:
        f.write(deck)
    shutil.copy(os.path.join(WORKSPACE, "runs", "v2_round1", "R04_medium_ramp", "trisos", "triso1"),
                os.path.join(args.out, "trisos", "triso1"))
    volume = side ** 3
    params = {"arrangement": args.arrangement, "cells": args.cells, "offset": args.offset,
              "pebbles": len(centres), "pbed_rows_with_copies": len(rows), "fuel_pebbles": n_fuel,
              "fuel_share_requested": args.fuel_share, "fuel_share": n_fuel / len(centres),
              "packing_fraction": len(centres) * 4 / 3 * math.pi * PEBBLE_RADIUS ** 3 / volume,
              "power_per_pebble_W": args.power_per_pebble, "q": q, "core_power_fraction": x, "power_W": power,
              "cube_side_cm": side, "assign_seed": args.assign_seed, "pop": args.pop,
              "transport_only": args.transport_only, "burnups_MWd_kgU": None if args.transport_only else BURNUPS,
              "conditions": {k: getattr(conditions, k) for k in ("kernel", "coating", "matrix", "dummy", "salt",
                                                                 "salt_density")},
              "code": args.code}
    with open(os.path.join(args.out, "lattice.json"), "w") as f:
        json.dump(params, f, indent=1)
    print(json.dumps({k: params[k] for k in ("pebbles", "fuel_pebbles", "fuel_share", "packing_fraction",
                                             "power_W", "q")}))


if __name__ == "__main__":
    main()
