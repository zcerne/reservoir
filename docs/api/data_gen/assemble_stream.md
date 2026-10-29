# `data_gen/assemble_stream.py`

Low-memory streaming assembler for **IPC** part directories. `generate_ipc_data.py --assemble` holds every part as a dict in memory and then stacks them; for 1000 parts carrying large per-sample extras that doubles the memory. This script preallocates the output arrays from the first part and fills them one part at a time. It can also skip key prefixes (e.g. `pop_`, the per-sample population traces).

Written for the wavelength-comb IPC set (2026-09-15): 1000 parts, 18 GB because the parts still carried `pop_t`/`pop_N`; assembled with `pop_` skipped into `datasets/ipc_wl.npz` (890 MB) (RC Project history, 2026-09-15).

## Usage

```bash
python data_gen/assemble_stream.py <parts_dir> <out.npz> <scale> [<skip_prefixes>] --components <list> [--offset X] [--encode E] [--out_sensor S]
python data_gen/assemble_stream.py data/.../datasets/ipc_wl.npz.parts /tmp/ipc_wl.npz 35 pop_ --components Ex,Ey,Ez
```

| argument | meaning |
|---|---|
| 1 `parts_dir` | the `<out>.npz.parts` directory |
| 2 `out_local` | output npz path |
| 3 `scale` | float written as `scale` (the IPC `--scale` used to make the parts) |
| 4 `skip` | optional comma-separated key prefixes to leave out |
| `--components` | required: the generator's `--components` (e.g. `Ey`, `Ex,Ey,Ez`) |
| `--offset` | default `0.0`: the generator's `--offset` |
| `--encode` | default `amplitude` (`amplitude`, `intensity`, `phase`) |
| `--out_sensor` | default `monitor_2` |

Parts do not record these generator arguments, so they have to be passed again; until commit `7b2a62f` they were constants (`Ex,Ey,Ez`, offset 0, amplitude, monitor_2).

## Output

| key | value |
|---|---|
| `inputs` | stacked `inp`, sorted by `idx` |
| `outputs` | stacked `output`, sorted by `idx` |
| `scale` | argument 3 |
| `offset` | `--offset` |
| `readout` | `"field"` (always: nothing is squared here) |
| `encode` | `--encode` |
| `components` | `--components`, split on commas |
| `out_sensor` | `--out_sensor` |
| every other part key not skipped | one copy if identical in all parts, else stacked `(n, ...)` |

It asserts that the indices are exactly `0..n-1` after sorting (`"parts incomplete"`) and prints progress every 100 parts.

It loads every array of the first part in memory once, and every part fully as it streams; peak memory is roughly the output size plus one part.
