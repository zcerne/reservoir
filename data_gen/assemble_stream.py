"""Low-memory streaming assembler for IPC parts (same output format as
generate_ipc_data.py --assemble: inputs, outputs, scale, offset, readout, encode,
components, out_sensor + extras with shared keys stored once, per-sample stacked).

Parts do not record the generator's --components/--offset/--encode/--out_sensor,
so pass the values the parts were made with (readout is always "field": nothing
is squared here). The 2026-09-15 comb set (ipc_wl.npz):

    python data_gen/assemble_stream.py <out>.npz.parts <out>.npz 35 pop_ --components Ex,Ey,Ez
"""
import argparse, glob, os, numpy as np
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("parts_dir"); ap.add_argument("out_local"); ap.add_argument("scale", type=float)
ap.add_argument("skip", nargs="?", default="",
                help="comma-separated key prefixes left out, e.g. pop_ (per-sample diagnostics too big to stack)")
ap.add_argument("--components", required=True, help="as given to generate_ipc_data.py, e.g. Ey or Ex,Ey,Ez")
ap.add_argument("--offset", type=float, default=0.0)
ap.add_argument("--encode", default="amplitude", choices=["amplitude", "intensity", "phase"])
ap.add_argument("--out_sensor", default="monitor_2")
a = ap.parse_args()
parts_dir, out_local, scale = a.parts_dir, a.out_local, a.scale
SKIP_PREFIX = tuple(x for x in a.skip.split(",") if x)
files = sorted(glob.glob(os.path.join(parts_dir, "part_*.npz")))
n = len(files); print("parts", n, flush=True)
first = dict(np.load(files[0]))
keys = [k for k in first if k not in ("idx", "output", "inp") and not k.startswith(SKIP_PREFIX)]
inputs = np.empty((n,) + first["inp"].shape, first["inp"].dtype)
outputs = np.empty((n,) + first["output"].shape, first["output"].dtype)
stack = {k: np.empty((n,) + first[k].shape, first[k].dtype) for k in keys}
same = {k: True for k in keys}
idxs = np.empty(n, int)
for i, f in enumerate(files):
    p = np.load(f)
    idxs[i] = int(p["idx"]); inputs[i] = p["inp"]; outputs[i] = p["output"]
    for k in keys:
        v = p[k]; stack[k][i] = v
        if same[k] and not (v.shape == first[k].shape and np.array_equal(v, first[k])): same[k] = False
    if i % 100 == 0: print("loaded", i, flush=True)
order = np.argsort(idxs); assert (idxs[order] == np.arange(n)).all(), "parts incomplete"
extra = {k: (first[k] if same[k] else stack[k][order]) for k in keys}
del stack
np.savez(out_local, inputs=inputs[order], outputs=outputs[order], scale=scale, offset=a.offset,
         readout=np.asarray("field"), encode=np.asarray(a.encode),
         components=np.asarray([c.strip() for c in a.components.split(",") if c.strip()]),
         out_sensor=np.asarray(a.out_sensor), **extra)
print("saved", out_local, {k: ("shared" if same[k] else extra[k].shape) for k in keys}, flush=True)
