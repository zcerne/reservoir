#!/usr/bin/env python
"""Reservoir runner — thin wrapper over the SimpleSim library, same shape as
focusProject's run.py: plain simplesim.Simulation, no reservoir-specific
extensions wired in.

    python run.py data/test2D                     # relax + FDTD + plots
    python run.py data/test2D --backend meep      # override the design's
                                                   # "solver" (default: the
                                                   # JSON's "solver", then
                                                   # RESERVOIR_SOLVER, as
                                                   # data_gen/_gen_common)
    python run.py data/test2D --relax-only        # LC relaxation only
    python run.py data/test2D --plot              # figures from saved npz
    python run.py data/test2D --suffix v30         # tag every saved/found
                                                   # OUTPUT file (sensor
                                                   # npz + figures) so a
                                                   # design folder can hold
                                                   # multiple runs side by
                                                   # side
    python run.py data/test2D --design-suffix v30   # save/load a distinct
                                                   # LC-relax DESIGN
                                                   # VARIANT (e.g. a
                                                   # different applied
                                                   # voltage) — separate
                                                   # from --suffix above;
                                                   # combine both to relax
                                                   # + simulate + save
                                                   # each variant fully
                                                   # independently:
                                                   #   --design-suffix v0  --suffix v0
                                                   #   --design-suffix v30 --suffix v30
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _ensure_simplesim():
    if "simplesim" in sys.modules:
        return
    cands = [os.environ.get("SIMPLESIM_PATH")]
    d = os.path.dirname(os.path.abspath(__file__))
    while d not in ("/", ""):
        cands += [os.path.join(d, "SimpleSim", "gitcode"),
                  os.path.join(d, "SimpleSim")]
        d = os.path.dirname(d)
    cands.append(os.path.expanduser("~/Nextcloud/Doktorski/Projects/SimpleSim/gitcode"))
    for p in cands:
        if p and os.path.isdir(os.path.join(p, "simplesim")):
            if p not in sys.path:
                sys.path.insert(0, p)
            return
    raise ModuleNotFoundError(
        "SimpleSim not found — set SIMPLESIM_PATH to its gitcode dir")


def _design_backend(design: str) -> str:
    """The engine the design names. Reservoir JSONs use "solver" (SimpleSim
    reads only "backend" and would default to MEEP); same resolution as
    data_gen/_gen_common.open_reservoir, so run.py and the dataset generators
    run a design on the same engine."""
    with open(os.path.join(design, "simulation_data.json")) as f:
        cfg = json.load(f)
    b = str(cfg.get("solver", cfg.get("backend", "meep"))).lower()
    b = os.environ.get("RESERVOIR_SOLVER", b).lower()
    return "gpumeep" if b in ("gpumeep", "gpu", "gpumma") else "meep"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("design", help="design folder with simulation_data.json")
    ap.add_argument("--backend", choices=["meep", "gpumeep"], default=None)
    ap.add_argument("--precision", choices=["fp32", "fp64"], default="fp64")
    ap.add_argument("--relax-only", action="store_true")
    ap.add_argument("--force-relax", action="store_true")
    ap.add_argument("--empty", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--suffix", default="",
                    help="tag appended to every saved/searched output filename "
                         "(sensor npz + figures) as _<suffix>, so a design "
                         "folder can hold multiple parameter variants side by "
                         "side. No suffix -> plain <sensor>.npz")
    ap.add_argument("--design-suffix", default="",
                    help="selects/saves a distinct LC-relax design variant "
                         "(lc_fields_<key>_<design-suffix>.npz) — separate "
                         "from --suffix, which only tags output filenames")
    ap.add_argument("--signal-amp", type=float, default=None,
                    help="override source_1's amplitude in memory (scalar) "
                         "for drive sweeps without touching the design JSON — "
                         "same overrides mechanism as LogicGates' run.py")
    ap.add_argument("--tone-amp", type=float, default=None,
                    help="two-tone drives: PER-TONE amplitude, applied to "
                         "source_1 AND source_2 together. The crystal sees the "
                         "beat, so the peak field is 2x this — pass half the "
                         "ceiling you mean (40 -> beat peak 80). Mutually "
                         "exclusive with --signal-amp, which moves source_1 alone "
                         "and would leave the two tones unbalanced")
    a = ap.parse_args()

    _ensure_simplesim()
    from simplesim import Simulation
    from symbols_source import register as _register_symbols
    _register_symbols()

    if a.signal_amp is not None and a.tone_amp is not None:
        raise SystemExit("pass --signal-amp OR --tone-amp, not both")
    if a.tone_amp is not None:
        ov = {"source_1": {"amplitude": a.tone_amp},
              "source_2": {"amplitude": a.tone_amp}}
    elif a.signal_amp is not None:
        ov = {"source_1": {"amplitude": a.signal_amp}}
    else:
        ov = None
    backend = a.backend or _design_backend(a.design)
    print(f"[run.py] backend: {backend}"
          + ("" if a.backend else " (from the design JSON / RESERVOIR_SOLVER)"),
          flush=True)
    sim = Simulation(a.design, backend=backend, precision=a.precision,
                     suffix=a.suffix, design_suffix=a.design_suffix,
                     overrides=ov)
    if a.plot:
        sim.plot()
        return
    sim.relax(force=a.force_relax)
    if a.relax_only:
        return
    sim.run(empty=a.empty)
    sim.plot()


if __name__ == "__main__":
    main()
