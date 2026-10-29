# LEGACY: the engine this needs is gone from this branch; kept for the record, not ported.
raise ImportError("diagnostics/debug_eps3.py: legacy script; needs ladder.ladder (moved to GPUmeep in 1bf5189) and class_simulation / class_simulation_gpu / class_reservoir, "
                  "removed in commit 4d17990")
import os, sys, numpy as np
sys.path.insert(0, "/home/cernez/resevoir")
from ladder.ladder import build_json
p = build_json(2)
# use the EXISTING cached field (no relax)
from class_simulation import Simulation
for label, val in [("ON (default)", None), ("OFF", "1")]:
    if val: os.environ["MEEP_NO_SUBPIXEL"] = val
    elif "MEEP_NO_SUBPIXEL" in os.environ: del os.environ["MEEP_NO_SUBPIXEL"]
    s = Simulation(p)
    s.run_simulation()
    m = np.abs(np.load(p + "/simulation/monitor_2.npz")["Ey"]).flatten()
    print("eps_averaging %s: MEEP |Ey| max=%.2f" % (label, m.max()))
