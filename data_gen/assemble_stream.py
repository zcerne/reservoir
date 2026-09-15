"""Low-memory streaming assembler for IPC parts (same output format as
generate_ipc_data.py --assemble: inputs, outputs, scale, offset, readout, encode,
components, out_sensor + extras with shared keys stored once, per-sample stacked)."""
import glob, os, sys, numpy as np
parts_dir, out_local, scale = sys.argv[1], sys.argv[2], float(sys.argv[3])
SKIP_PREFIX = tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else ()   # e.g. "pop_" — per-sample diagnostics too big to stack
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
np.savez(out_local, inputs=inputs[order], outputs=outputs[order], scale=scale, offset=0.0,
         readout=np.asarray("field"), encode=np.asarray("amplitude"),
         components=np.asarray(["Ex", "Ey", "Ez"]), out_sensor=np.asarray("monitor_2"), **extra)
print("saved", out_local, {k: ("shared" if same[k] else extra[k].shape) for k in keys}, flush=True)
